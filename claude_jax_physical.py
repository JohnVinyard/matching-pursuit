"""
Minimal experiment: an "infinite dataset" of audio rendered from random
mass-spring-damper networks (strings, plates, or fully random graphs) driven
by a sparse control signal, plus a network that hears only the rendered
audio, guesses a mass/spring/force configuration, re-renders it through the
same (differentiable, jax.lax.scan-based) physics, and is trained purely on
a mel-spectrogram loss between the two audios.
"""
import argparse
import functools
import itertools
import math
from typing import NamedTuple, Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from conjure import LmdbCollection, loggers, serve_conjure
from conjure.logger import encode_audio

from jax_scale_attention import (
    AttentionConfig, AttentionEncoder, add_attention_arguments, attention_config_from_args, make_attention_encoder,
    pooled_log_level)


# ---------------------------------------------------------------------------
# physics: a network of masses connected by linear springs, plus a small
# per-node spring anchoring it back to its rest position (keeps the system
# bounded) and a sparse external control force.
#
# Everything is expressed as each node's scalar displacement from rest. The
# springs respond to the *difference* between displacements, so where the
# nodes are, and how long the springs are, has no effect on the sound, and
# neither do any axes besides the one that forces are applied along. See
# `claude_jax_physical_spring_length.py` for a version where geometry matters.

class PhysicalParams(NamedTuple):
    stiffness: jnp.ndarray   # (N, N) symmetric, zero diagonal
    mass: jnp.ndarray        # (N,)
    anchor_k: jnp.ndarray    # (N,)
    damping: jnp.ndarray     # (N,) in (0, 1), what velocity is scaled by each step
    radius: jnp.ndarray      # (N,) each node is confined to a sphere of this
                              # radius around its rest position (see
                              # `soft_wall` and `hard_wall`). Large enough,
                              # this is a no-op.
    forces: jnp.ndarray      # (T, N) external force, applied along axis 0


WALLS = ('soft', 'hard')


@functools.partial(jax.custom_vjp, nondiff_argnums=(1,))
def clip_cotangent(carry, max_norm: float):
    """The identity, but the gradient flowing back through it is rescaled to
    a global norm of at most `max_norm`."""
    return carry


def _clip_cotangent_fwd(carry, max_norm):
    return carry, None


def _clip_cotangent_bwd(max_norm, _, g):
    norm = jnp.sqrt(sum(jnp.sum(x ** 2) for x in g))
    scale = jnp.minimum(1.0, max_norm / (norm + 1e-30))
    return (tuple(x * scale for x in g),)


clip_cotangent.defvjp(_clip_cotangent_fwd, _clip_cotangent_bwd)


def soft_wall(disp, v, dist, normal, radius, knee: float):
    """
    Squash the displacement, dist -> dist / (1 + (dist / radius) ** knee) **
    (1 / knee): nearly the identity well inside the sphere, saturating at its
    surface. The radial velocity is scaled by the squash's slope (1 well
    inside, 0 at the wall), so it can't build up against the wall.

    Nothing rebounds: the wall absorbs energy, so loud motion saturates and
    dies away quickly. In exchange, gradients don't blow up.
    """
    # log((dist / radius) ** knee + 1), computed so that it can't overflow
    log_h = jax.nn.softplus(knee * jnp.log(dist / radius))
    slope = jnp.exp(-(1 + 1 / knee) * log_h)
    v_radial = jnp.sum(v * normal, axis=-1, keepdims=True)
    return disp * jnp.exp(-log_h / knee), v - (1 - slope) * v_radial * normal


def hard_wall(disp, v, dist, normal, radius, restitution: float):
    """
    Clamp any excess displacement back onto the sphere's surface and reflect
    the outward-radial component of velocity. This is a hard nonlinearity
    by design, meant to introduce buzzing/waveshaping-style distortion,
    not physical realism. A perfectly elastic reflection (restitution
    = 1) only corresponds to a real bounce when a node's per-step
    velocity is small relative to the radius; when it's not (a fast
    node against a small sphere), clamping to the boundary using only
    the post-step position is a discretization artifact that actively
    injects energy every bounce instead of conserving it, producing
    runaway growth / undecaying sustain. Losing some energy on each
    bounce (restitution < 1) reliably counteracts this, even in the
    worst case (smallest radius, largest velocity kick) this file's
    parameter ranges can produce.

    Repeated bounces are chaotic: the audio stays bounded, but its gradient
    can grow exponentially with time and overflow, hence `simulate`'s
    `grad_clip`.
    """
    over = dist > radius
    v_radial = jnp.sum(v * normal, axis=-1, keepdims=True)
    v = jnp.where(over & (v_radial > 0), v - (1 + restitution) * v_radial * normal, v)
    return jnp.where(over, normal * radius, disp), v


def simulate(
        params: PhysicalParams,
        fixed_mask: Optional[jnp.ndarray] = None,
        restitution: float = 0.5,
        wall: str = 'soft',
        knee: float = 8.0,
        grad_clip: float = 0.01) -> jnp.ndarray:
    """
    wall: 'soft' (see `soft_wall`, uses `knee`) or 'hard' (see `hard_wall`,
        uses `restitution` and `grad_clip`)
    grad_clip: 'hard' only: the norm that the gradient with respect to the
        (displacement, velocity) state is clipped to at every step of the
        backward pass. The audio is unaffected, but the gradient is biased.
        Clipping the final gradient instead doesn't work, since it has
        already overflowed by then. <= 0 disables it
    """
    if wall not in WALLS:
        raise ValueError(f'unknown wall {wall}')

    n_nodes = params.mass.shape[0]
    # force = -system @ displacement: the graph Laplacian of the springs (the
    # net pull on i is sum_j k_ij (x_i - x_j)), plus the anchors
    system = jnp.diag(params.stiffness.sum(axis=-1) + params.anchor_k) - params.stiffness
    mass = params.mass[:, None]
    damping = params.damping[:, None]
    radius = params.radius[:, None]
    if fixed_mask is None:
        fixed_mask = jnp.zeros((n_nodes,), dtype=bool)
    free = (~fixed_mask)[:, None]

    def step(carry, force_t):
        if wall == 'hard' and grad_clip > 0:
            carry = clip_cotangent(carry, grad_clip)
        disp, v = carry  # (N, 1) each; the walls work in any dimension
        acc = (force_t[:, None] - system @ disp) / mass
        v = (v + acc) * damping * free
        disp = disp + v

        # confine each node to a sphere around its rest position
        # jnp.linalg.norm has a NaN *gradient* at exactly-zero input (the
        # d/dx sqrt(sum(x^2)) = x/norm(x) formula is 0/0 there), and fixed
        # nodes (e.g. string endpoints) sit at disp == 0 for the entire
        # rollout, which would otherwise poison the whole backward pass
        # through this scan. Adding eps inside the sqrt keeps the gradient
        # finite (0, appropriately) instead of just patching the forward
        # value afterwards.
        dist = jnp.sqrt(jnp.sum(disp ** 2, axis=-1, keepdims=True) + 1e-12)
        normal = disp / dist
        if wall == 'soft':
            disp, v = soft_wall(disp, v, dist, normal, radius, knee)
        else:
            disp, v = hard_wall(disp, v, dist, normal, radius, restitution)

        # mix all nodes' velocity rather than reading a single fixed
        # "pickup" node: some geometries (e.g. string endpoints) pin
        # particular nodes, whose velocity is always exactly zero, which
        # would otherwise make the recording silent by construction.
        return (disp, v), jnp.mean(v[:, 0])

    init = (jnp.zeros((n_nodes, 1)), jnp.zeros((n_nodes, 1)))
    _, audio = jax.lax.scan(step, init, params.forces)
    return audio


# ---------------------------------------------------------------------------
# geometry "flavors": string (1d chain), plate (2d grid), random graph.
# Only `adjacency` and `fixed` matter to this file's physics; `positions` (in
# `dim`-dimensional space) are for `claude_jax_physical_spring_length.py` and
# `goo_physical.py`, which share these.

class Geometry(NamedTuple):
    positions: jnp.ndarray  # (N, D)
    adjacency: jnp.ndarray  # (N, N) bool
    fixed: jnp.ndarray      # (N,) bool


def string_geometry(n_nodes: int, dim: int) -> Tuple[Geometry, int]:
    positions = np.zeros((n_nodes, dim), dtype=np.float32)
    positions[:, 0] = np.linspace(-1.0, 1.0, n_nodes)
    adjacency = np.zeros((n_nodes, n_nodes), dtype=bool)
    adjacency[np.arange(n_nodes - 1), np.arange(1, n_nodes)] = True
    adjacency |= adjacency.T
    fixed = np.zeros((n_nodes,), dtype=bool)
    fixed[[0, -1]] = True
    return Geometry(jnp.array(positions), jnp.array(adjacency), jnp.array(fixed)), n_nodes


def plate_geometry(n_nodes: int, dim: int) -> Tuple[Geometry, int]:
    rows = max(1, int(round(n_nodes ** 0.5)))
    cols = int(np.ceil(n_nodes / rows))
    n_nodes = rows * cols
    node_id = np.arange(n_nodes).reshape(rows, cols)

    positions = np.zeros((n_nodes, dim), dtype=np.float32)
    xs = np.linspace(-1.0, 1.0, rows)
    ys = np.linspace(-1.0, 1.0, cols) if dim > 1 else np.zeros(cols)
    grid_r, grid_c = np.meshgrid(np.arange(rows), np.arange(cols), indexing='ij')
    positions[:, 0] = xs[grid_r].flatten()
    if dim > 1:
        positions[:, 1] = ys[grid_c].flatten()

    adjacency = np.zeros((n_nodes, n_nodes), dtype=bool)
    for r in range(rows):
        for c in range(cols):
            a = node_id[r, c]
            if r + 1 < rows:
                b = node_id[r + 1, c]
                adjacency[a, b] = adjacency[b, a] = True
            if c + 1 < cols:
                b = node_id[r, c + 1]
                adjacency[a, b] = adjacency[b, a] = True

    fixed = np.zeros((n_nodes,), dtype=bool)
    return Geometry(jnp.array(positions), jnp.array(adjacency), jnp.array(fixed)), n_nodes


def random_geometry(key: jnp.ndarray, n_nodes: int, dim: int, sparsity: float) -> Geometry:
    k_pos, k_edge = jax.random.split(key)
    positions = jax.random.uniform(k_pos, (n_nodes, dim), minval=-1.0, maxval=1.0)
    upper = jnp.triu(jax.random.bernoulli(k_edge, p=sparsity, shape=(n_nodes, n_nodes)), k=1)
    adjacency = upper | upper.T
    fixed = jnp.zeros((n_nodes,), dtype=bool)
    return Geometry(positions, adjacency, fixed)


# ---------------------------------------------------------------------------
# sampling random physical parameters ("the true dataset")

class PhysicsConfig(NamedTuple):
    n_nodes: int
    n_samples: int
    sparsity: float
    # NOTE: this simulator is a symplectic-Euler integration with a unit
    # timestep, which is only numerically stable while, roughly, the sum of
    # a node's (stiffness + anchor_k) / mass stays well under 4 (per-node
    # natural frequency omega = sqrt(k/m) radians/sample must stay under 2).
    # These ranges are kept conservative, accounting for nodes with several
    # neighbors, so random configurations don't blow up.
    # Pitch depends on the log of stiffness, so it's log-uniform.
    stiffness_range: Tuple[float, float] = (0.001, 0.15)
    mass_range: Tuple[float, float] = (1.0, 5.0)
    anchor_range: Tuple[float, float] = (0.0, 0.05)
    # decay time is exponentially sensitive to damping as it approaches 1, so
    # this range is sampled log-uniformly over (1 - damping) (see
    # `damping_from_unit_interval`), giving even coverage from percussive
    # (a few ms) to sustained/ringing-through-the-clip (a few seconds).
    damping_range: Tuple[float, float] = (0.95, 0.9999)
    # how much damping varies between one example's nodes: a standard
    # deviation, as a fraction of damping_range's (log) width. 0.1 is about a
    # factor of 2 in decay time.
    damping_spread: float = 0.1
    # a handful of discrete impulses per example, rather than a dense random
    # mask, so the system actually gets to ring and decay between hits
    # instead of being continuously re-driven.
    min_impulses: int = 1
    max_impulses: int = 4
    force_scale: float = 1.0
    # displacement magnitudes under the ranges above typically land in
    # roughly [0.4, 2.0]; sampled log-uniformly so both "constantly
    # colliding" and "effectively unconstrained" (radius >> typical
    # displacement, a no-op) are well represented.
    radius_range: Tuple[float, float] = (0.02, 5.0)


def log_uniform_interval(u: jnp.ndarray, value_range: Tuple[float, float]) -> jnp.ndarray:
    """Maps u in [0, 1] log-uniformly onto value_range."""
    lo, hi = value_range
    return jnp.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))


def damping_from_unit_interval(u: jnp.ndarray, damping_range: Tuple[float, float]) -> jnp.ndarray:
    """Maps u in [0, 1] to a damping value, log-uniform over (1 - damping)."""
    lo, hi = damping_range
    return 1.0 - log_uniform_interval(u, (1.0 - hi, 1.0 - lo))


def sample_node_damping(key: jnp.ndarray, cfg) -> jnp.ndarray:
    """(n_nodes,) One decay time per example, log-uniform over the whole
    range, with some variation between its nodes. Motion is shared between
    coupled nodes, so if each were drawn independently from the whole range,
    every example would average out to about the same decay."""
    k_center, k_spread = jax.random.split(key)
    u = jax.random.uniform(k_center, ()) + jax.random.normal(k_spread, (cfg.n_nodes,)) * cfg.damping_spread
    return damping_from_unit_interval(jnp.clip(u, 0.0, 1.0), cfg.damping_range)


def sample_stiffness(key: jnp.ndarray, adjacency: jnp.ndarray, cfg) -> jnp.ndarray:
    """(n_nodes, n_nodes) symmetric, log-uniform for each connected pair"""
    upper = jnp.triu(jax.random.uniform(key, adjacency.shape), k=1)
    return jnp.where(adjacency, log_uniform_interval(upper + upper.T, cfg.stiffness_range), 0.0)


def sample_true_example(
        key: jnp.ndarray,
        cfg: PhysicsConfig,
        string_geom: Geometry,
        plate_geom: Geometry,
        flavor_names: Tuple[str, ...],
):
    k_flavor, k_geo, k_stiff, k_mass, k_anchor, k_damp, k_radius, k_fcount, k_fidx, k_fmag = jax.random.split(key, 10)

    # every candidate geometry is computed unconditionally (cheap relative to
    # the physics rollout below), then blended by a per-example random pick,
    # so each item in a batch can land on a different flavor.
    templates = {'string': string_geom, 'plate': plate_geom,
                 'random': random_geometry(k_geo, cfg.n_nodes, 1, cfg.sparsity)}
    candidates = [templates[name] for name in flavor_names]

    flavor_id = jax.random.randint(k_flavor, (), 0, len(candidates))
    _, adjacency, fixed = candidates[0]
    for i in range(1, len(candidates)):
        match = flavor_id == i
        adjacency = jnp.where(match, candidates[i].adjacency, adjacency)
        fixed = jnp.where(match, candidates[i].fixed, fixed)

    stiffness = sample_stiffness(k_stiff, adjacency, cfg)

    lo, hi = cfg.mass_range
    mass = jax.random.uniform(k_mass, (cfg.n_nodes,), minval=lo, maxval=hi)

    lo, hi = cfg.anchor_range
    anchor_k = jax.random.uniform(k_anchor, (cfg.n_nodes,), minval=lo, maxval=hi)

    damping = sample_node_damping(k_damp, cfg)

    radius = log_uniform_interval(jax.random.uniform(k_radius, (cfg.n_nodes,)), cfg.radius_range)

    # a random `n_impulses` in [min_impulses, max_impulses], placed at random
    # (time, node) locations; `max_impulses` stays a static shape and unused
    # slots are masked out, so this remains vmap/jit friendly.
    n_impulses = jax.random.randint(k_fcount, (), cfg.min_impulses, cfg.max_impulses + 1)
    flat_size = cfg.n_samples * cfg.n_nodes
    flat_idx = jax.random.randint(k_fidx, (cfg.max_impulses,), 0, flat_size)
    active = jnp.arange(cfg.max_impulses) < n_impulses
    magnitudes = jax.random.uniform(
        k_fmag, (cfg.max_impulses,), minval=-cfg.force_scale, maxval=cfg.force_scale) * active
    forces = jnp.zeros((flat_size,)).at[flat_idx].add(magnitudes).reshape(cfg.n_samples, cfg.n_nodes)

    params = PhysicalParams(
        stiffness=stiffness,
        mass=mass,
        anchor_k=anchor_k,
        damping=damping,
        radius=radius,
        forces=forces,
    )
    return params, fixed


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
# differentiable mel spectrogram (pure numpy filterbank, jax STFT)

def build_mel_filterbank(sample_rate: int, n_fft: int, n_mels: int) -> np.ndarray:
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    n_freqs = n_fft // 2 + 1
    mel_points = np.linspace(hz_to_mel(0.0), hz_to_mel(sample_rate / 2.0), n_mels + 2)
    bins = np.floor((n_fft + 1) * mel_to_hz(mel_points) / sample_rate).astype(int)
    bins = np.clip(bins, 0, n_freqs - 1)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for i in range(n_mels):
        left, center, right = bins[i], bins[i + 1], bins[i + 2]
        if center > left:
            fb[i, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[i, center:right] = (right - np.arange(center, right)) / (right - center)
    return fb


def make_mel_fn(n_fft: int, hop_length: int, filterbank: jnp.ndarray):
    window = jnp.hanning(n_fft)

    def mel_spectrogram(audio: jnp.ndarray) -> jnp.ndarray:
        n_frames = 1 + (audio.shape[-1] - n_fft) // hop_length
        frame_idx = jnp.arange(n_fft)[None, :] + hop_length * jnp.arange(n_frames)[:, None]
        frames = audio[frame_idx] * window[None, :]
        mag = jnp.abs(jnp.fft.rfft(frames, axis=-1))
        mel = mag @ filterbank.T
        return jnp.log1p(mel).T  # (n_mels, n_frames)

    return mel_spectrogram


# ---------------------------------------------------------------------------
# spiking loss: a JAX port of `spiking.py`'s `SpikingModel`, very roughly
# inspired by the Auditory Image Model. Audio is passed through a gammatone
# filterbank (cochlear filtering), half-wave rectified (auditory nerve only
# fires on positive pressure), then an adaptive/onset stage subtracts each
# channel's own recent short-term average so only *changes* in energy
# survive (sustained tones adapt away, onsets don't). A non-maximum
# suppression step then approximates a refractory period: only the locally
# strongest candidate within a window survives, so nearby competing
# candidates can't all fire. That signal is binarized to a 0/1 "spike" in
# the forward pass, using a straight-through estimator (STE) so gradients
# flow as if it were never binarized. A second
# stage looks for periodicity within short windows of the spike train (an
# FFT magnitude spectrum per window), keeps only the top-k strongest
# periodicity bins (again via an STE), and that sparse representation is
# what the loss compares between target and reconstruction.

def build_gammatone_filterbank(
        n_channels: int, filter_size: int, sample_rate: int,
        start_hz: float = 20.0, stop_hz: Optional[float] = None) -> np.ndarray:
    from scipy.signal import gammatone
    stop_hz = stop_hz or sample_rate / 2 * 0.98
    freqs = np.linspace(start_hz, stop_hz, n_channels)
    bank = np.zeros((n_channels, filter_size), dtype=np.float32)
    for i, freq in enumerate(freqs):
        b, _ = gammatone(freq=freq, ftype='fir', order=4, numtaps=filter_size, fs=sample_rate)
        bank[i] = b
    return bank / (np.linalg.norm(bank, axis=-1, keepdims=True) + 1e-8)


def build_adaptation_kernel(n_channels: int, memory_size: int) -> np.ndarray:
    """Per-channel short-term-memory kernel: channels with a faster decay
    (higher exponent) forget more quickly, giving a spread of adaptation
    time constants across the filterbank."""
    memory = np.linspace(0.0, 1.0, memory_size)[None, :]
    decay = np.linspace(1.1, 10.0, n_channels)[:, None]
    kernel = memory ** decay
    return (kernel / kernel.sum(axis=-1, keepdims=True)).astype(np.float32)


def fft_convolve(*args: jnp.ndarray) -> jnp.ndarray:
    n_samples = args[0].shape[-1]
    padded = [jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, n_samples)]) for x in args]
    spec = jnp.fft.rfft(padded[0], axis=-1)
    for x in padded[1:]:
        spec = spec * jnp.fft.rfft(x, axis=-1)
    return jnp.fft.irfft(spec, axis=-1)[..., :n_samples]


def straight_through(soft: jnp.ndarray, hard: jnp.ndarray) -> jnp.ndarray:
    """Forward pass takes the value of `hard`; backward pass acts as the
    identity on `soft` (the standard straight-through estimator)."""
    return soft + jax.lax.stop_gradient(hard - soft)


def make_spiking_fn(
        n_samples: int, sample_rate: int,
        n_channels: int = 64, filter_size: int = 64,
        memory_size: int = 64, periodicity_size: int = 64, topk: int = 8,
        refractory_period: int = 64):
    gammatone_bank = jnp.array(build_gammatone_filterbank(n_channels, filter_size, sample_rate))
    gammatone_bank = jnp.pad(gammatone_bank, ((0, 0), (0, n_samples - filter_size)))
    memory_kernel = jnp.array(build_adaptation_kernel(n_channels, memory_size))
    memory_kernel = jnp.pad(memory_kernel, ((0, 0), (0, n_samples - memory_size)))

    step = periodicity_size // 4
    padded_len = n_samples + step
    n_frames = 1 + (padded_len - periodicity_size) // step
    frame_idx = jnp.arange(periodicity_size)[None, :] + step * jnp.arange(n_frames)[:, None]

    nms_window = 2 * refractory_period + 1

    def spiking_features(audio: jnp.ndarray) -> jnp.ndarray:
        channels = jax.nn.relu(fft_convolve(audio[None, :], gammatone_bank))  # (n_channels, n_samples)

        pooled = fft_convolve(memory_kernel, channels)
        adapted = jax.nn.relu(channels - pooled)

        # approximate refractory period: a candidate only survives if it's
        # the (weakly) largest value in its own `refractory_period`-radius
        # neighborhood, per channel. This is non-maximum suppression, not a
        # true causal refractory counter (a real one would need a
        # sequential scan), but it's feedforward/parallel and gives the
        # same practical effect -- nearby competing candidates can't both
        # survive, so spikes come out sparser and more event-like instead
        # of firing on every sample that merely clears the onset threshold.
        local_max = jax.lax.reduce_window(
            adapted, -jnp.inf, jax.lax.max, (1, nms_window), (1, 1), 'SAME')
        is_peak = adapted >= local_max
        hard = ((adapted > 0) & is_peak).astype(jnp.float32)
        spikes = straight_through(adapted, hard)

        padded = jnp.pad(spikes, ((0, 0), (0, step)))
        frames = padded[:, frame_idx]  # (n_channels, n_frames, periodicity_size)
        periodicity = jnp.abs(jnp.fft.rfft(frames, axis=-1))

        values, indices = jax.lax.top_k(periodicity, k=topk)
        sparse = jnp.zeros_like(periodicity).at[
            jnp.arange(n_channels)[:, None, None],
            jnp.arange(n_frames)[None, :, None],
            indices,
        ].set(values)

        return straight_through(periodicity, sparse)

    return spiking_features


# ---------------------------------------------------------------------------
# model: hears a mel spectrogram, guesses a PhysicalParams configuration

class ConvBlock(eqx.Module):
    conv: eqx.nn.Conv1d

    def __init__(self, in_c: int, out_c: int, kernel_size: int, key):
        self.conv = eqx.nn.Conv1d(in_c, out_c, kernel_size, padding='SAME', key=key)

    def __call__(self, x):
        return jax.nn.gelu(self.conv(x))


class PhysicsGuesser(eqx.Module):
    blocks: list                         # conv encoder (empty with attention)
    attention: Optional[AttentionEncoder]
    global_head: eqx.nn.MLP
    force_head: eqx.nn.Conv1d
    attention_exponent: float = eqx.field(static=True)
    n_nodes: int = eqx.field(static=True)
    n_samples: int = eqx.field(static=True)
    hop_length: int = eqx.field(static=True)
    stiffness_range: Tuple[float, float] = eqx.field(static=True)
    mass_range: Tuple[float, float] = eqx.field(static=True)
    anchor_range: Tuple[float, float] = eqx.field(static=True)
    damping_range: Tuple[float, float] = eqx.field(static=True)
    radius_range: Tuple[float, float] = eqx.field(static=True)

    def __init__(self, n_mels, n_nodes, n_samples, hop_length, hidden, n_layers, cfg, key,
                 attention: Optional[AttentionConfig] = None):
        """
        attention: if given, an `AttentionEncoder` (see
            jax_scale_attention.py) replaces the conv stack.  Its features
            are normalized (and, with level_mode='relative', invariant to
            gain), but this synth has no output gain, so the predicted
            forces must reproduce the target's level: both heads also get
            the input's log level, the force head per frame and the global
            head over the whole segment.
        """
        keys = jax.random.split(key, n_layers + 2)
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

        global_out = n_global_params(n_nodes)
        self.global_head = eqx.nn.MLP(head_in, global_out, width_size=hidden, depth=2, key=keys[-2])
        self.force_head = eqx.nn.Conv1d(head_in, n_nodes, 1, key=keys[-1])

        self.n_nodes = n_nodes
        self.n_samples, self.hop_length = n_samples, hop_length
        self.stiffness_range = cfg.stiffness_range
        self.mass_range = cfg.mass_range
        self.anchor_range = cfg.anchor_range
        self.damping_range = cfg.damping_range
        self.radius_range = cfg.radius_range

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
        return decode_params(
            g, forces_ctrl, self.n_nodes, self.hop_length, self.n_samples,
            self.stiffness_range, self.mass_range, self.anchor_range, self.damping_range, self.radius_range)


def n_global_params(n_nodes: int) -> int:
    """pairwise stiffness, mass, anchor_k, radius, damping"""
    n_pairs = n_nodes * (n_nodes - 1) // 2
    return n_pairs + n_nodes * 4


def decode_params(
        g: jnp.ndarray, forces_ctrl: jnp.ndarray, n: int, hop_length: int, n_samples: int,
        stiffness_range, mass_range, anchor_range, damping_range, radius_range) -> PhysicalParams:
    """Maps an unconstrained vector `g` (see `n_global_params`) into the
    stable parameter ranges, and a frame-rate control signal `forces_ctrl`
    (n, n_frames) to a sample-rate force, held for `hop_length` samples per
    frame and cropped/zero-padded to `n_samples`."""
    n_pairs = n * (n - 1) // 2

    i = 0
    stiff_flat = log_uniform_interval(jax.nn.sigmoid(g[i:i + n_pairs]), stiffness_range); i += n_pairs

    lo, hi = mass_range
    mass = lo + jax.nn.sigmoid(g[i:i + n]) * (hi - lo); i += n

    lo, hi = anchor_range
    anchor_k = lo + jax.nn.sigmoid(g[i:i + n]) * (hi - lo); i += n

    damping = damping_from_unit_interval(jax.nn.sigmoid(g[i:i + n]), damping_range); i += n

    radius = log_uniform_interval(jax.nn.sigmoid(g[i:i + n]), radius_range); i += n

    stiffness = jnp.zeros((n, n))
    iu = jnp.triu_indices(n, k=1)
    stiffness = stiffness.at[iu].set(stiff_flat)
    stiffness = stiffness + stiffness.T

    forces = jnp.repeat(forces_ctrl, hop_length, axis=-1)
    pad = n_samples - forces.shape[-1]
    forces = forces[:, :n_samples] if pad <= 0 else jnp.pad(forces, ((0, 0), (0, pad)))

    return PhysicalParams(
        stiffness=stiffness,
        mass=mass,
        anchor_k=anchor_k,
        damping=damping,
        radius=radius,
        forces=forces.T,
    )


# ---------------------------------------------------------------------------
# overfit mode: no network, the physical parameters themselves are the
# trainable leaves, fit by gradient descent to a single real recording

class DirectParams(eqx.Module):
    g: jnp.ndarray            # (n_global_params,) unconstrained, see `decode_params`
    forces_ctrl: jnp.ndarray  # (n_nodes, n_frames) one control value per hop
    n_nodes: int = eqx.field(static=True)
    n_samples: int = eqx.field(static=True)
    hop_length: int = eqx.field(static=True)
    stiffness_range: Tuple[float, float] = eqx.field(static=True)
    mass_range: Tuple[float, float] = eqx.field(static=True)
    anchor_range: Tuple[float, float] = eqx.field(static=True)
    damping_range: Tuple[float, float] = eqx.field(static=True)
    radius_range: Tuple[float, float] = eqx.field(static=True)

    def __init__(self, n_nodes, n_samples, hop_length, cfg, key, force_init_std: float = 0.01):
        k_g, k_force = jax.random.split(key)
        # small noise around each range's midpoint, just to break symmetry
        # between nodes
        self.g = jax.random.normal(k_g, (n_global_params(n_nodes),)) * 0.1
        # unbounded (no tanh, unlike the guesser): there's no output gain, so
        # the forces alone have to reach the recording's level
        n_frames = -(-n_samples // hop_length)
        self.forces_ctrl = jax.random.normal(k_force, (n_nodes, n_frames)) * force_init_std

        self.n_nodes = n_nodes
        self.n_samples, self.hop_length = n_samples, hop_length
        self.stiffness_range = cfg.stiffness_range
        self.mass_range = cfg.mass_range
        self.anchor_range = cfg.anchor_range
        self.damping_range = cfg.damping_range
        self.radius_range = cfg.radius_range

    def __call__(self) -> PhysicalParams:
        return decode_params(
            self.g, self.forces_ctrl, self.n_nodes, self.hop_length, self.n_samples,
            self.stiffness_range, self.mass_range, self.anchor_range, self.damping_range, self.radius_range)


def load_musicnet_segment(n_samples: int, sample_rate: int) -> np.ndarray:
    # imported lazily: only overfit mode needs the dataset
    from hyper_rnn import batch_stream
    audio = np.asarray(next(iter(batch_stream('overfit', 1, n_samples, sample_rate))))[0]
    return max_norm(audio).astype(np.float32)


# ---------------------------------------------------------------------------
# training

def max_norm(audio: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    return audio / (np.abs(audio).max() + epsilon)


def make_loss_fn(model_apply, input_feature_fn, loss_feature_fns, simulate_fn=simulate):
    """`input_feature_fn` is what the network hears (always the mel
    spectrogram); `loss_feature_fns` is a list of perceptual spaces the loss
    is computed in and summed over (e.g. just the mel spectrogram, just the
    spiking features, or both for a "hybrid" loss)."""
    def loss_fn(model, true_audio):
        mel_true = jax.vmap(input_feature_fn)(true_audio)
        pred_params = jax.vmap(model_apply, in_axes=(None, 0))(model, mel_true)
        pred_audio = jax.vmap(lambda p: simulate_fn(p, fixed_mask=None))(pred_params)
        loss = sum(
            jnp.mean(jnp.abs(jax.vmap(fn)(true_audio) - jax.vmap(fn)(pred_audio)))
            for fn in loss_feature_fns
        )
        return loss, pred_audio

    return loss_fn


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
                        help="--wall hard only: clip the state's gradient to this norm at every step of the "
                             'backward pass; <= 0 disables it')
    parser.add_argument('--force-init-std', type=float, default=0.01, help='overfit only')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--n-nodes', type=int, default=12)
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
    parser.add_argument('--conjure-collection', type=str, default='claude_jax_physical')
    parser.add_argument('--conjure-port', type=int, default=9998)
    parser.add_argument('--wipe-conjure-data', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.lr is None:
        args.lr = 1e-2 if args.mode == 'overfit' else 1e-3

    collection = LmdbCollection(path=args.conjure_collection)
    if args.wipe_conjure_data:
        print('Wiping previous experiment data')
        collection.destroy()
        collection = LmdbCollection(path=args.conjure_collection)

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
    plate_geom, n_nodes = plate_geometry(args.n_nodes, 1)
    string_geom, _ = string_geometry(n_nodes, 1)
    flavor_names = tuple(args.flavors)

    cfg = PhysicsConfig(
        n_nodes=n_nodes, n_samples=args.n_samples, sparsity=args.sparsity,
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
        n_mels=args.n_mels, n_nodes=n_nodes,
        n_samples=args.n_samples, hop_length=args.hop_length,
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
    print(f'flavors={flavor_names} n_nodes={n_nodes}')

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

    model = DirectParams(n_nodes, args.n_samples, args.hop_length, cfg, key, args.force_init_std)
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
    print(f'overfitting one MusicNet segment: n_nodes={n_nodes} n_samples={args.n_samples}')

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
