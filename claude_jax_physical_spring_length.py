"""
A variation on `claude_jax_physical.py` in which geometry matters.

There, springs respond to the difference between two nodes' displacements
from rest, so node positions and spring lengths cancel out of the physics.
Here, each spring pulls along the line between its two nodes, with a force
proportional to how far it's stretched past its own unstretched length:

    stiffness * (length - rest_length) * direction

Three things follow:

  - Where the nodes are affects the sound, since a spring's direction
    determines which motion it resists, and couples the axes together.

  - Springs whose rest length is shorter than the distance they span are
    under tension, and that tension (not just stiffness) sets the pitch of
    transverse motion, as in a real string.

  - The springs are nonlinear: louder motion stretches them further, raising
    the tension, so loud notes start sharp and glide down as they decay.

Forces are applied, and audio is recorded, along the *last* axis, rather than
the first: strings lie along the first axis, and plates in the plane of the
first two, so (with 3 dimensions) both are struck and heard transversely.

Otherwise, the experiment is the same: an "infinite dataset" of audio from
random networks (strings, plates, or random graphs), and a network that hears
only the audio, guesses a configuration, re-renders it through the same
differentiable physics, and is trained on a perceptual loss between the two.
"""
import argparse
import functools
import itertools
from typing import NamedTuple, Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from conjure import SqliteCollection, loggers, serve_conjure
from conjure.logger import encode_audio

from claude_jax_physical import (
    WALLS, ConvBlock, Geometry, build_mel_filterbank, clip_cotangent, damping_from_unit_interval, hard_wall,
    load_musicnet_segment, log_uniform_interval, make_loss_fn, make_mel_fn, make_spiking_fn, max_norm,
    plate_geometry, random_geometry, sample_node_damping, sample_stiffness, soft_wall, string_geometry)
from jax_scale_attention import (
    AttentionConfig, AttentionEncoder, add_attention_arguments, attention_config_from_args, make_attention_encoder,
    pooled_log_level)


# ---------------------------------------------------------------------------
# physics

class PhysicalParams(NamedTuple):
    positions: jnp.ndarray    # (N, D) where the nodes sit when at rest
    stiffness: jnp.ndarray    # (N, N) symmetric, zero diagonal
    rest_ratio: jnp.ndarray   # (N, N) symmetric, in (0, 1]: each spring's
                              # unstretched length, as a fraction of its
                              # length when the nodes are at `positions`. 1
                              # is slack, lower is tauter.
    mass: jnp.ndarray         # (N,)
    anchor_k: jnp.ndarray     # (N,)
    damping: jnp.ndarray      # (N,) in (0, 1), what velocity is scaled by each step
    radius: jnp.ndarray       # (N,) each node is confined to a sphere of this
                              # radius around its position
    forces: jnp.ndarray       # (T, N) external force, along the last axis


# Two nodes can pass through one another, where a spring's direction is
# undefined, and flips abruptly nearby. So, length is measured as
# sqrt(distance ** 2 + core ** 2), with a core this large, relative to the
# distance the spring spans at rest. The force is still the gradient of an
# energy, (stiffness / 2) * (length - rest_length) ** 2.
SPRING_CORE = 0.1


def make_spring_force(params: PhysicalParams):
    """
    Returns a function: (N, D) displacements from `params.positions` -> (N, D)
    net spring force on each node, *minus* the net force when at rest.

    That makes `params.positions` an equilibrium, however taut the springs
    are, as if each node's anchor had been pre-loaded to hold it in place.
    Otherwise, the network would lurch into a different shape at the first
    sample, and sound without ever being struck.
    """
    resting = params.positions[:, None, :] - params.positions[None, :, :]
    # the constant keeps the gradient finite on the diagonal
    core_sq = SPRING_CORE ** 2 * jnp.sum(resting ** 2, axis=-1, keepdims=True) + 1e-6

    def length(d):
        return jnp.sqrt(jnp.sum(d ** 2, axis=-1, keepdims=True) + core_sq)

    initial_length = length(resting)
    rest_length = params.rest_ratio[..., None] * initial_length

    def spring_force(disp):
        # Each spring pulls with stiffness * (1 - rest_length / length) * d,
        # where d = resting + moved. Rather than subtracting the same thing
        # evaluated at rest, which leaves audible float32 round-off when
        # motion is quiet, this is the difference between the two, rearranged
        # so that every term is proportional to `moved`.
        moved = disp[:, None, :] - disp[None, :, :]
        current_length = length(resting + moved)
        length_sq_change = jnp.sum(moved * (2 * resting + moved), axis=-1, keepdims=True)
        inverse_length_change = length_sq_change / (
            current_length * initial_length * (current_length + initial_length))
        pull = (1 - rest_length / current_length) * moved + rest_length * inverse_length_change * resting
        return -jnp.sum(params.stiffness[..., None] * pull, axis=1)

    return spring_force


def simulate(
        params: PhysicalParams,
        fixed_mask: Optional[jnp.ndarray] = None,
        restitution: float = 0.5,
        wall: str = 'soft',
        knee: float = 8.0,
        grad_clip: float = 0.01) -> jnp.ndarray:
    """
    `claude_jax_physical.simulate` (see it for the wall options), but with
    springs that have a length and a direction.

    grad_clip: applies to both walls here, since the springs' nonlinearity
        can also make the motion chaotic. <= 0 disables it
    """
    if wall not in WALLS:
        raise ValueError(f'unknown wall {wall}')

    n_nodes, dim = params.positions.shape
    mass = params.mass[:, None]
    damping = params.damping[:, None]
    radius = params.radius[:, None]
    if fixed_mask is None:
        fixed_mask = jnp.zeros((n_nodes,), dtype=bool)
    free = (~fixed_mask)[:, None]

    spring_force = make_spring_force(params)

    def step(carry, force_t):
        if grad_clip > 0:
            carry = clip_cotangent(carry, grad_clip)
        disp, v = carry  # (N, D) each, displacement from `positions`
        force = spring_force(disp) - params.anchor_k[:, None] * disp
        force = force.at[:, -1].add(force_t)
        v = (v + force / mass) * damping * free
        disp = disp + v

        # confine each node to a sphere around its position (the eps keeps
        # the gradient finite for fixed nodes, which never move)
        dist = jnp.sqrt(jnp.sum(disp ** 2, axis=-1, keepdims=True) + 1e-12)
        normal = disp / dist
        if wall == 'soft':
            disp, v = soft_wall(disp, v, dist, normal, radius, knee)
        else:
            disp, v = hard_wall(disp, v, dist, normal, radius, restitution)

        # mix all nodes, rather than reading a single "pickup", which could
        # be one that's fixed
        return (disp, v), jnp.mean(v[:, -1])

    init = (jnp.zeros((n_nodes, dim)), jnp.zeros((n_nodes, dim)))
    _, audio = jax.lax.scan(step, init, params.forces)
    return audio


# ---------------------------------------------------------------------------
# sampling random physical parameters ("the true dataset")

class PhysicsConfig(NamedTuple):
    n_nodes: int
    dim: int
    n_samples: int
    sparsity: float
    # nodes are laid out in [-extent, extent]. Displacements under the ranges
    # below are typically around 1, so this determines how much springs
    # stretch, relative to their length, i.e. how nonlinear they are.
    extent: float = 10.0
    rest_ratio_range: Tuple[float, float] = (0.3, 0.98)
    # the rest are as in `claude_jax_physical.PhysicsConfig`, and the same
    # stability limit applies: a spring that's stretched past its rest length
    # is at most as stiff, in any direction, as its linear equivalent. (A
    # compressed one pushes sideways, which the anchors and walls contain.)
    stiffness_range: Tuple[float, float] = (0.001, 0.15)
    mass_range: Tuple[float, float] = (1.0, 5.0)
    anchor_range: Tuple[float, float] = (0.0, 0.05)
    damping_range: Tuple[float, float] = (0.95, 0.9999)
    damping_spread: float = 0.1
    min_impulses: int = 1
    max_impulses: int = 4
    force_scale: float = 1.0
    radius_range: Tuple[float, float] = (0.02, 5.0)


def sample_true_example(
        key: jnp.ndarray,
        cfg: PhysicsConfig,
        string_geom: Geometry,
        plate_geom: Geometry,
        flavor_names: Tuple[str, ...],
):
    (k_flavor, k_geo, k_stiff, k_ratio, k_mass, k_anchor, k_damp, k_radius,
     k_fcount, k_fidx, k_fmag) = jax.random.split(key, 11)
    n = cfg.n_nodes

    # every candidate geometry is computed unconditionally (cheap relative to
    # the physics rollout), then one is picked at random, so each item in a
    # batch can land on a different flavor.
    templates = {'string': string_geom, 'plate': plate_geom,
                 'random': random_geometry(k_geo, n, cfg.dim, cfg.sparsity)}
    candidates = [templates[name] for name in flavor_names]
    flavor_id = jax.random.randint(k_flavor, (), 0, len(candidates))
    geometry = jax.tree.map(lambda *xs: jnp.stack(xs)[flavor_id], *candidates)

    stiffness = sample_stiffness(k_stiff, geometry.adjacency, cfg)

    # one tautness per instrument, rather than per spring: averaged over many
    # springs, independent ones would all sound about equally taut
    lo, hi = cfg.rest_ratio_range
    rest_ratio = jnp.full((n, n), jax.random.uniform(k_ratio, (), minval=lo, maxval=hi))

    lo, hi = cfg.mass_range
    mass = jax.random.uniform(k_mass, (n,), minval=lo, maxval=hi)

    lo, hi = cfg.anchor_range
    anchor_k = jax.random.uniform(k_anchor, (n,), minval=lo, maxval=hi)

    damping = sample_node_damping(k_damp, cfg)

    radius = log_uniform_interval(jax.random.uniform(k_radius, (n,)), cfg.radius_range)

    # a random `n_impulses` in [min_impulses, max_impulses], placed at random
    # (time, node) locations; `max_impulses` stays a static shape and unused
    # slots are masked out, so this remains vmap/jit friendly.
    n_impulses = jax.random.randint(k_fcount, (), cfg.min_impulses, cfg.max_impulses + 1)
    flat_size = cfg.n_samples * n
    flat_idx = jax.random.randint(k_fidx, (cfg.max_impulses,), 0, flat_size)
    active = jnp.arange(cfg.max_impulses) < n_impulses
    magnitudes = jax.random.uniform(
        k_fmag, (cfg.max_impulses,), minval=-cfg.force_scale, maxval=cfg.force_scale) * active
    forces = jnp.zeros((flat_size,)).at[flat_idx].add(magnitudes).reshape(cfg.n_samples, n)

    params = PhysicalParams(
        positions=geometry.positions * cfg.extent,
        stiffness=stiffness,
        rest_ratio=rest_ratio,
        mass=mass,
        anchor_k=anchor_k,
        damping=damping,
        radius=radius,
        forces=forces,
    )
    return params, geometry.fixed


def make_true_batch(
        key: jnp.ndarray,
        batch_size: int,
        cfg: PhysicsConfig,
        string_geom: Geometry,
        plate_geom: Geometry,
        flavor_names: Tuple[str, ...],
        simulate_fn=simulate,
):
    keys = jax.random.split(key, batch_size)

    def one(k):
        params, fixed = sample_true_example(k, cfg, string_geom, plate_geom, flavor_names)
        return simulate_fn(params, fixed_mask=fixed)

    return jax.vmap(one)(keys)


# ---------------------------------------------------------------------------
# an unconstrained vector -> PhysicalParams, shared by both modes

def n_global_params(n_nodes: int, dim: int) -> int:
    """positions, pairwise stiffness, pairwise rest ratio, mass, anchor_k,
    radius, damping"""
    n_pairs = n_nodes * (n_nodes - 1) // 2
    return n_nodes * dim + n_pairs * 2 + n_nodes * 4


def random_layout(key: jnp.ndarray, n_nodes: int, dim: int) -> jnp.ndarray:
    """Initial values for the part of `g` that determines positions (the
    first n_nodes * dim elements). If they all began near zero, nodes would
    start out on top of one another, and springs would have no direction."""
    return jax.random.uniform(key, (n_nodes * dim,), minval=-1.0, maxval=1.0)


def decode_params(g: jnp.ndarray, forces_ctrl: jnp.ndarray, hop_length: int, cfg: PhysicsConfig) -> PhysicalParams:
    """Maps an unconstrained vector `g` (see `n_global_params`) into the
    stable parameter ranges, and a frame-rate control signal `forces_ctrl`
    (n, n_frames) to a sample-rate force, held for `hop_length` samples per
    frame and cropped/zero-padded to `cfg.n_samples`."""
    n, d = cfg.n_nodes, cfg.dim
    n_pairs = n * (n - 1) // 2
    positions, stiffness, rest_ratio, mass, anchor_k, radius, damping = jnp.split(
        g, np.cumsum([n * d, n_pairs, n_pairs, n, n, n]))

    def bounded(x, value_range):
        lo, hi = value_range
        return lo + jax.nn.sigmoid(x) * (hi - lo)

    def symmetric(x):
        upper = jnp.zeros((n, n)).at[jnp.triu_indices(n, k=1)].set(x)
        return upper + upper.T

    forces = jnp.repeat(forces_ctrl, hop_length, axis=-1)[:, :cfg.n_samples]
    forces = jnp.pad(forces, ((0, 0), (0, cfg.n_samples - forces.shape[-1])))

    return PhysicalParams(
        positions=positions.reshape(n, d) * cfg.extent,
        stiffness=symmetric(log_uniform_interval(jax.nn.sigmoid(stiffness), cfg.stiffness_range)),
        rest_ratio=symmetric(bounded(rest_ratio, cfg.rest_ratio_range)),
        mass=bounded(mass, cfg.mass_range),
        anchor_k=bounded(anchor_k, cfg.anchor_range),
        damping=damping_from_unit_interval(jax.nn.sigmoid(damping), cfg.damping_range),
        radius=log_uniform_interval(jax.nn.sigmoid(radius), cfg.radius_range),
        forces=forces.T,
    )


# ---------------------------------------------------------------------------
# model: hears a mel spectrogram, guesses a PhysicalParams configuration

class PhysicsGuesser(eqx.Module):
    blocks: list                         # conv encoder (empty with attention)
    attention: Optional[AttentionEncoder]
    global_head: eqx.nn.MLP
    force_head: eqx.nn.Conv1d
    attention_exponent: float = eqx.field(static=True)
    hop_length: int = eqx.field(static=True)
    cfg: PhysicsConfig = eqx.field(static=True)

    def __init__(self, n_mels, hop_length, hidden, n_layers, cfg, key,
                 attention: Optional[AttentionConfig] = None):
        """attention: see `claude_jax_physical.PhysicsGuesser`"""
        layout_key, *keys = jax.random.split(key, n_layers + 3)
        if attention is None:
            channels = [n_mels] + [hidden] * n_layers
            self.blocks = [ConvBlock(channels[i], channels[i + 1], 5, keys[i]) for i in range(n_layers)]
            self.attention = None
            self.attention_exponent = 1.0
            head_in = hidden
        else:
            self.blocks = []
            self.attention = make_attention_encoder(n_mels, hidden, attention, keys[0])
            self.attention_exponent = attention.exponent
            head_in = hidden + 1

        global_head = eqx.nn.MLP(
            head_in, n_global_params(cfg.n_nodes, cfg.dim), width_size=hidden, depth=2, key=keys[-2])
        n_position = cfg.n_nodes * cfg.dim
        self.global_head = eqx.tree_at(
            lambda mlp: mlp.layers[-1].bias, global_head,
            replace_fn=lambda b: b.at[:n_position].set(random_layout(layout_key, cfg.n_nodes, cfg.dim)))
        self.force_head = eqx.nn.Conv1d(head_in, cfg.n_nodes, 1, key=keys[-1])
        self.hop_length = hop_length
        self.cfg = cfg

    def __call__(self, mel: jnp.ndarray) -> PhysicalParams:
        """mel: (n_mels, n_frames), log1p-compressed (see `make_mel_fn`)"""
        if self.attention is None:
            x = mel
            for block in self.blocks:
                x = block(x)
            g = self.global_head(jnp.mean(x, axis=-1))
        else:
            # undo log1p (whose +1 doesn't scale with gain), and compress
            # with a power law instead
            spec = jnp.expm1(mel).T ** self.attention_exponent    # (n_frames, n_mels)
            x, log_level = self.attention(spec)
            g = self.global_head(jnp.concatenate([jnp.mean(x, axis=-1), pooled_log_level(log_level)[None]]))
            x = jnp.concatenate([x, log_level[None]], axis=0)
        forces_ctrl = jnp.tanh(self.force_head(x))  # (n, n_frames)
        return decode_params(g, forces_ctrl, self.hop_length, self.cfg)


# ---------------------------------------------------------------------------
# overfit mode: no network, the physical parameters themselves are the
# trainable leaves, fit by gradient descent to a single real recording

class DirectParams(eqx.Module):
    g: jnp.ndarray            # (n_global_params,) unconstrained, see `decode_params`
    forces_ctrl: jnp.ndarray  # (n_nodes, n_frames) one control value per hop
    hop_length: int = eqx.field(static=True)
    cfg: PhysicsConfig = eqx.field(static=True)

    def __init__(self, hop_length, cfg, key, force_init_std: float = 0.01):
        k_g, k_layout, k_force = jax.random.split(key, 3)
        n, d = cfg.n_nodes, cfg.dim
        # small noise around each range's midpoint, just to break symmetry
        # between nodes
        g = jax.random.normal(k_g, (n_global_params(n, d),)) * 0.1
        self.g = g.at[:n * d].set(random_layout(k_layout, n, d))
        # unbounded (no tanh, unlike the guesser): there's no output gain, so
        # the forces alone have to reach the recording's level
        n_frames = -(-cfg.n_samples // hop_length)
        self.forces_ctrl = jax.random.normal(k_force, (n, n_frames)) * force_init_std
        self.hop_length = hop_length
        self.cfg = cfg

    def __call__(self) -> PhysicalParams:
        return decode_params(self.g, self.forces_ctrl, self.hop_length, self.cfg)


# ---------------------------------------------------------------------------
# training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['train', 'overfit'], default='train',
                        help="'train': the guesser network on random synthetic examples.  'overfit': no "
                             'network; fit one set of physical parameters (and a per-hop control force '
                             'per node) directly to a single random MusicNet segment')
    parser.add_argument('--wall', choices=WALLS, default='soft',
                        help="what confines each node to its sphere.  'soft': a smooth squash that absorbs energy.  "
                             "'hard': a clamp and bounce, which rattles, but needs --wall-grad-clip to train")
    parser.add_argument('--wall-knee', type=float, default=8.0,
                        help="--wall soft only: how abruptly the squash sets in; lower also affects quieter motion")
    parser.add_argument('--wall-grad-clip', type=float, default=0.01,
                        help="clip the state's gradient to this norm at every step of the backward pass, with "
                             'either wall, since the springs themselves are nonlinear here; <= 0 disables it')
    parser.add_argument('--force-init-std', type=float, default=0.01, help='overfit only')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--n-nodes', type=int, default=12)
    parser.add_argument('--dim', type=int, default=3, help='at least 2; see the module docstring')
    parser.add_argument('--extent', type=float, default=10.0,
                        help='nodes are laid out in [-extent, extent]. Smaller means that the same force moves '
                             'nodes further relative to the springs\' lengths, i.e. a more nonlinear sound')
    parser.add_argument('--rest-ratio-range', type=float, nargs=2, default=[0.3, 0.98], metavar=('LO', 'HI'),
                        help="each spring's unstretched length, as a fraction of the distance it spans at rest. "
                             'Lower is tauter: higher pitched and more linear')
    parser.add_argument('--flavors', nargs='+', choices=['string', 'plate', 'random'],
                         default=['string', 'plate', 'random'],
                         help='geometry flavors to mix; each example in a batch independently '
                              'picks one at random')
    parser.add_argument('--sparsity', type=float, default=0.25, help='edge probability, random flavor only')
    parser.add_argument('--min-impulses', type=int, default=1, help='min discrete control impulses per example')
    parser.add_argument('--max-impulses', type=int, default=4, help='max discrete control impulses per example')
    parser.add_argument('--n-samples', type=int, default=22050, help='audio length in samples')
    parser.add_argument('--sample-rate', type=int, default=22050)
    parser.add_argument('--n-fft', type=int, default=512)
    parser.add_argument('--hop-length', type=int, default=128)
    parser.add_argument('--n-mels', type=int, default=64)
    parser.add_argument('--loss', choices=['mel', 'spiking', 'hybrid'], default='mel',
                         help="'spiking' compares a straight-through-estimator gammatone/onset/"
                              "periodicity representation instead of a mel spectrogram; 'hybrid' "
                              'sums both losses. The network\'s input is always the mel '
                              'spectrogram regardless of this choice.')
    parser.add_argument('--hidden-channels', type=int, default=32)
    parser.add_argument('--n-conv-layers', type=int, default=3)
    add_attention_arguments(parser)
    parser.add_argument('--lr', type=float, default=None, help='default 1e-3 (train), 1e-2 (overfit)')
    parser.add_argument('--log-every', type=int, default=25)
    parser.add_argument('--sample-every', type=int, default=1, help='log audio to conjure every N steps')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--conjure-collection', type=str, default='claude_jax_physical_spring_length.sqlite')
    parser.add_argument('--conjure-size-limit-mb', type=float, default=2048,
                        help='the oldest audio is deleted past this size; <= 0 for no limit')
    parser.add_argument('--conjure-port', type=int, default=9998)
    parser.add_argument('--wipe-conjure-data', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.lr is None:
        args.lr = 1e-2 if args.mode == 'overfit' else 1e-3

    if args.dim < 2:
        parser.error('--dim must be at least 2')
    lo, hi = args.rest_ratio_range
    if not 0 < lo < hi <= 1:
        parser.error('--rest-ratio-range must satisfy 0 < LO < HI <= 1')

    size_limit_mb = args.conjure_size_limit_mb if args.conjure_size_limit_mb > 0 else None
    collection = SqliteCollection(path=args.conjure_collection, size_limit_mb=size_limit_mb)
    if args.wipe_conjure_data:
        print('Wiping previous experiment data')
        collection.destroy()
        collection = SqliteCollection(path=args.conjure_collection, size_limit_mb=size_limit_mb)

    true_audio_logger, pred_audio_logger = loggers(
        ['true', 'pred'],
        'audio/wav',
        lambda x: encode_audio(x, samplerate=args.sample_rate),
        collection)

    serve_conjure(
        [true_audio_logger, pred_audio_logger],
        port=args.conjure_port,
        n_workers=1,
        web_components_version='0.0.102')

    # plate geometry rounds n_nodes up to fit a rectangular grid; that
    # adjusted count becomes the canonical node count so every flavor
    # (string/plate/random) shares the same shapes and can be mixed freely
    # within a batch.
    plate_geom, n_nodes = plate_geometry(args.n_nodes, args.dim)
    string_geom, _ = string_geometry(n_nodes, args.dim)
    flavor_names = tuple(args.flavors)

    cfg = PhysicsConfig(
        n_nodes=n_nodes, dim=args.dim, n_samples=args.n_samples, sparsity=args.sparsity,
        extent=args.extent, rest_ratio_range=tuple(args.rest_ratio_range),
        min_impulses=args.min_impulses, max_impulses=args.max_impulses,
    )

    filterbank = jnp.array(build_mel_filterbank(args.sample_rate, args.n_fft, args.n_mels))
    mel_fn = make_mel_fn(args.n_fft, args.hop_length, filterbank)

    spiking_fn = make_spiking_fn(args.n_samples, args.sample_rate) if args.loss != 'mel' else None
    loss_feature_fns = {
        'mel': [mel_fn],
        'spiking': [spiking_fn],
        'hybrid': [mel_fn, spiking_fn],
    }[args.loss]

    simulate_fn = functools.partial(
        simulate, wall=args.wall, knee=args.wall_knee, grad_clip=args.wall_grad_clip)

    key = jax.random.key(args.seed)
    key, model_key = jax.random.split(key)

    if args.mode == 'overfit':
        overfit(args, cfg, n_nodes, loss_feature_fns, true_audio_logger, pred_audio_logger, model_key, simulate_fn)
        return

    model = PhysicsGuesser(
        n_mels=args.n_mels, hop_length=args.hop_length,
        hidden=args.hidden_channels, n_layers=args.n_conv_layers,
        cfg=cfg, key=model_key, attention=attention_config_from_args(args),
    )

    optimizer = optax.adam(args.lr)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    loss_fn = make_loss_fn(lambda m, mel: m(mel), mel_fn, loss_feature_fns, simulate_fn)

    @eqx.filter_jit
    def train_step(model, opt_state, key):
        true_audio = make_true_batch(key, args.batch_size, cfg, string_geom, plate_geom, flavor_names, simulate_fn)
        (loss, pred_audio), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(model, true_audio)
        updates, opt_state = optimizer.update(grads, opt_state, model)
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss, true_audio, pred_audio

    print(f'jax backend: {jax.default_backend()}, devices: {jax.devices()}')
    print(f'flavors={flavor_names} n_nodes={n_nodes} dim={args.dim}')

    for step in itertools.count(1):
        key, step_key = jax.random.split(key)
        model, opt_state, loss, true_audio, pred_audio = train_step(model, opt_state, step_key)

        if step % args.log_every == 0 or step == 1:
            print(f'step {step:5d} loss {float(loss):.5f}')

        if step % args.sample_every == 0:
            true_audio_logger(max_norm(np.asarray(true_audio[0])))
            pred_audio_logger(max_norm(np.asarray(pred_audio[0])))


def overfit(args, cfg, n_nodes, loss_feature_fns, true_audio_logger, pred_audio_logger, key, simulate_fn=simulate):
    target = jnp.asarray(load_musicnet_segment(args.n_samples, args.sample_rate))
    true_audio_logger(np.asarray(target))

    model = DirectParams(args.hop_length, cfg, key, args.force_init_std)
    optimizer = optax.adam(args.lr)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    target_features = [fn(target) for fn in loss_feature_fns]

    def loss_fn(model):
        pred_audio = simulate_fn(model(), fixed_mask=None)
        loss = sum(
            jnp.mean(jnp.abs(t - fn(pred_audio)))
            for t, fn in zip(target_features, loss_feature_fns))
        return loss, pred_audio

    @eqx.filter_jit
    def train_step(model, opt_state):
        (loss, pred_audio), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(model)
        updates, opt_state = optimizer.update(grads, opt_state, model)
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss, pred_audio

    print(f'jax backend: {jax.default_backend()}, devices: {jax.devices()}')
    print(f'overfitting one MusicNet segment: n_nodes={n_nodes} dim={args.dim} n_samples={args.n_samples}')

    for step in itertools.count(1):
        model, opt_state, loss, pred_audio = train_step(model, opt_state)

        if step % args.log_every == 0 or step == 1:
            params = model()
            print(f'step {step:5d} loss {float(loss):.5f} '
                  f'pred peak {float(jnp.abs(pred_audio).max()):.4f} '
                  f'damping {float(params.damping.min()):.5f}-{float(params.damping.max()):.5f}')

        if step % args.sample_every == 0:
            pred_audio_logger(max_norm(np.asarray(pred_audio)))

if __name__ == '__main__':
    main()
