"""
Train an encoder that hears audio and guesses a `goo_physical` instrument
(the spring network's physics, a sparse control signal, and the pluggable
high-frequency generator's parameters), which is then re-rendered through the
same differentiable synth and compared in a (mel / multiband) spectral space.

Two kinds of targets, as in `jax_ae.py` and `claude_jax_physical.py`:

  - real audio (`--mode train` streams it; `--mode overfit` repeats one
    segment)
  - synthetic audio: random instruments drawn from `goo_physical`'s sampler
    (`--flavors`), rendered by the *current* model's synth, so every target is
    exactly reachable. Turned off with `--synthetic-coeff 0`.

The high-frequency generator(s) are chosen with `--hf` (several are summed);
any global weights they own (e.g. `energy`'s filter bank) are trained by the
real-audio loss alongside the encoder.

The encoder predicts a dense, symmetric stiffness matrix, and per-node
damping, both in log space. With `--springs linear`, that's all there is to
the network's shape: positions have no effect, so they aren't predicted.
With `--springs length` (see `goo_physical`), the encoder also predicts every
node's rest position, and every spring's rest length, as a fraction of the
distance it spans.
"""
import argparse
import itertools
import math
from typing import NamedTuple, Optional

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from conjure import SqliteCollection, loggers, serve_conjure
from conjure.logger import encode_audio

from claude_jax_physical import build_mel_filterbank, damping_from_unit_interval, make_mel_fn
from claude_jax_physical_spring_length import random_layout
from goo_physical import (
    FLAVORS, HF_GENERATORS, GooConfig, HFGenerator, Physics, add_spring_arguments, add_wall_arguments,
    log_uniform_interval, make_geometries, make_hf_generator, render, sample_geometry,
    sample_physics, spring_config, stabilize,
)
from hyper_rnn import AntiCausalBlock, batch_stream, flattened_multiband_spectrogram, max_norm, stft
from jax_scale_attention import (
    AttentionConfig, AttentionEncoder, add_attention_arguments, attention_config_from_args, make_attention_encoder,
    pooled_log_level)


class Guess(NamedTuple):
    physics: Physics
    hf_params: object
    gain: jnp.ndarray  # () overall output gain


class Encoder(eqx.Module):
    proj: eqx.nn.Conv1d
    blocks: list
    global_head: eqx.nn.MLP
    force_head: eqx.nn.Conv1d
    window: int = eqx.field(static=True)
    hop: int = eqx.field(static=True)

    def __init__(self, window, hop, channels, n_global, n_force, dilations, key):
        keys = jax.random.split(key, len(dilations) + 3)
        self.proj = eqx.nn.Conv1d(window // 2 + 1, channels, 1, key=keys[0])
        self.blocks = [AntiCausalBlock(channels, kernel_size=2, dilation=d, key=k) for d, k in zip(dilations, keys[1:])]
        self.global_head = eqx.nn.MLP(channels, n_global, width_size=channels, depth=2, key=keys[-2])
        self.force_head = eqx.nn.Conv1d(channels, n_force, 1, key=keys[-1])
        self.window, self.hop = window, hop

    def __call__(self, audio):
        spec = stft(audio, self.window, self.hop, pad=True).T  # (freqs, frames)
        x = self.proj(jnp.log(spec + 1e-3))
        for block in self.blocks:
            x = block(x)
        return self.global_head(jnp.max(x, axis=-1)), self.force_head(x)


class ScaleAwareEncoder(eqx.Module):
    """
    `Encoder`'s interface, with an `AttentionEncoder` (see
    jax_scale_attention.py) in place of the conv stack.  Its features are
    normalized (and, with level_mode='relative', invariant to gain), so both
    heads also get the input's log level: the force head per frame (where
    the strongest impulses are chosen), the global head (which predicts the
    output gain) over the whole segment.
    """
    attention: AttentionEncoder
    global_head: eqx.nn.MLP
    force_head: eqx.nn.Conv1d
    window: int = eqx.field(static=True)
    hop: int = eqx.field(static=True)
    exponent: float = eqx.field(static=True)

    def __init__(self, window, hop, channels, n_global, n_force, config: AttentionConfig, key):
        k1, k2, k3 = jax.random.split(key, 3)
        self.attention = make_attention_encoder(window // 2 + 1, channels, config, k1)
        self.global_head = eqx.nn.MLP(channels + 1, n_global, width_size=channels, depth=2, key=k2)
        self.force_head = eqx.nn.Conv1d(channels + 1, n_force, 1, key=k3)
        self.window, self.hop, self.exponent = window, hop, config.exponent

    def __call__(self, audio):
        # a power law, unlike log(x + eps), scales with gain
        spec = stft(audio, self.window, self.hop, pad=True) ** self.exponent  # (frames, freqs)
        x, log_level = self.attention(spec)
        g = self.global_head(jnp.concatenate([jnp.max(x, axis=-1), pooled_log_level(log_level)[None]]))
        return g, self.force_head(jnp.concatenate([x, log_level[None]], axis=0))


class GooAutoencoder(eqx.Module):
    encoder: eqx.Module  # `Encoder` or `ScaleAwareEncoder`
    hf: HFGenerator
    cfg: GooConfig = eqx.field(static=True)
    n_impulses: int = eqx.field(static=True)

    def __init__(self, cfg: GooConfig, hf: HFGenerator, window, hop, channels, dilations, n_impulses, key,
                 attention: Optional[AttentionConfig] = None):
        """attention: if given, a `ScaleAwareEncoder` replaces the conv `Encoder`"""
        self.cfg, self.hf, self.n_impulses = cfg, hf, n_impulses
        n_global, n_force = self.n_physics_params + hf.n_params, cfg.n_nodes * cfg.dim
        encoder_key, layout_key = jax.random.split(key)
        if attention is None:
            encoder = Encoder(window, hop, channels, n_global, n_force, dilations, encoder_key)
        else:
            encoder = ScaleAwareEncoder(window, hop, channels, n_global, n_force, attention, encoder_key)
        if cfg.springs == 'length':
            # positions start spread out, as the global head's bias: if they
            # all began near zero, nodes would sit on top of one another, and
            # springs would have no direction
            start = self.n_linear_params
            encoder = eqx.tree_at(
                lambda e: e.global_head.layers[-1].bias, encoder,
                replace_fn=lambda b: b.at[start:start + cfg.n_nodes * cfg.dim].set(
                    random_layout(layout_key, cfg.n_nodes, cfg.dim)))
        self.encoder = encoder

    @property
    def n_linear_params(self) -> int:
        """stiffness pairs, mass, anchor, radius, mics, damping, gain"""
        n, d = self.cfg.n_nodes, self.cfg.dim
        return n * (n - 1) // 2 + n * 3 + n * d + n + 1

    @property
    def n_physics_params(self) -> int:
        """`n_linear_params`, then, for 'length' springs, positions and rest
        ratios"""
        n, d = self.cfg.n_nodes, self.cfg.dim
        extra = n * d + n * (n - 1) // 2 if self.cfg.springs == 'length' else 0
        return self.n_linear_params + extra

    def unpack_physics(self, raw, force_frames) -> Physics:
        cfg = self.cfg
        n, d = cfg.n_nodes, cfg.dim
        n_pairs = n * (n - 1) // 2
        sizes = [n_pairs, n, n, n, n * d, n]
        stiff, mass, anchor, radius, mics, damping, gain = jnp.split(
            raw[:self.n_linear_params], np.cumsum(sizes))
        extra = raw[self.n_linear_params:]  # empty, with 'linear' springs
        positions, rest_ratio = extra[:n * d], extra[n * d:]

        def symmetric(x):
            upper = jnp.zeros((n, n)).at[jnp.triu_indices(n, k=1)].set(x)
            return upper + upper.T

        stiffness = symmetric(log_uniform_interval(jax.nn.sigmoid(stiff), cfg.stiffness_range))
        lo, hi = cfg.mass_range
        mass = lo + jax.nn.sigmoid(mass) * (hi - lo)
        lo, hi = cfg.anchor_range
        anchor_k = lo + jax.nn.sigmoid(anchor) * (hi - lo)
        radius = log_uniform_interval(jax.nn.sigmoid(radius), cfg.radius_range)
        damping = damping_from_unit_interval(jax.nn.sigmoid(damping), cfg.damping_range)
        if cfg.springs == 'length':
            positions = positions.reshape(n, d) * cfg.extent
            lo, hi = cfg.rest_ratio_range
            rest_ratio = symmetric(lo + jax.nn.sigmoid(rest_ratio) * (hi - lo))
        else:
            positions, rest_ratio = jnp.zeros((n, d)), jnp.ones((n, n))

        # sparse control: the `n_impulses` strongest (frame, node) force
        # vectors, each applied for one low-rate step at the start of its frame
        n_frames = force_frames.shape[-1]
        f = jnp.tanh(force_frames).T.reshape(n_frames, n, d) * cfg.force_scale
        strength = jnp.linalg.norm(f, axis=-1).reshape(-1)
        threshold = jax.lax.top_k(strength, self.n_impulses)[0][-1]
        f = f * (strength >= threshold).reshape(n_frames, n, 1)
        forces = jnp.zeros((cfg.n_steps, n, d)).at[jnp.arange(n_frames) * cfg.control_stride].set(f)

        physics = Physics(
            positions=positions, stiffness=stiffness, rest_ratio=rest_ratio, mass=mass, anchor_k=anchor_k,
            damping=damping, radius=radius, forces=forces, mics=jnp.tanh(mics.reshape(n, d)))
        return stabilize(physics), log_uniform_interval(jax.nn.sigmoid(gain[0]), (0.01, 100.0))

    def guess(self, audio) -> Guess:
        g, force_frames = self.encoder(audio)
        physics, gain = self.unpack_physics(g[:self.n_physics_params], force_frames)
        hf_params = self.hf.unpack(g[self.n_physics_params:])
        return Guess(physics, hf_params, gain)

    def render(self, guess: Guess, key, fixed=None):
        cfg = self.cfg
        out = render(
            guess.physics, self.hf, guess.hf_params, key, cfg.block, fixed,
            cfg.restitution, cfg.wall, cfg.knee, cfg.wall_grad_clip, cfg.springs)
        return out._replace(audio=out.audio * guess.gain, lf=out.lf * guess.gain, hf=out.hf * guess.gain)


def make_spectral_loss(args):
    mel_fn = make_mel_fn(args.window, args.hop, jnp.array(build_mel_filterbank(args.samplerate, args.window, 128)))
    fns = {
        'mel': [mel_fn],
        'multiband': [flattened_multiband_spectrogram],
        'both': [mel_fn, flattened_multiband_spectrogram],
    }[args.loss]

    def loss(a, b):
        # magnitudes are compressed so quiet detail (decays, hf) still counts.
        # the eps matters: x ** c (c < 1) has an infinite derivative at 0, and
        # exact zeros (silence, empty bins) turn every gradient into NaN
        c = args.compression
        return sum(jnp.mean(jnp.abs((fn(a) + 1e-6) ** c - (fn(b) + 1e-6) ** c)) for fn in fns)

    return loss


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=['train', 'overfit'], required=True)
    parser.add_argument('--batch-size', type=int, default=4, help='real examples per step; ignored in overfit mode')
    parser.add_argument('--n-samples', type=int, default=2 ** 16)
    parser.add_argument('--samplerate', type=int, default=22050)
    # synth
    parser.add_argument('--n-nodes', type=int, default=16, help='rounded up to a grid, see goo_physical.Geometries')
    parser.add_argument('--dim', type=int, default=3)
    parser.add_argument('--block', type=int, default=8, help='physics runs at samplerate / block')
    add_wall_arguments(parser)
    add_spring_arguments(parser)
    parser.add_argument('--hf', nargs='+', choices=HF_GENERATORS, default=['collision'],
                        help='high-frequency generator(s); several are summed')
    parser.add_argument('--n-modes', type=int, default=8, help="'collision': damped oscillators per node")
    parser.add_argument('--n-filters', type=int, default=32, help="'energy': learned filter bank size")
    parser.add_argument('--n-impulses', type=int, default=16,
                        help='predicted control signal keeps this many (frame, node) force vectors')
    # encoder
    parser.add_argument('--window', type=int, default=1024, help='spectrogram window (encoder input and mel loss)')
    parser.add_argument('--hop', type=int, default=256, help='spectrogram hop; also the control rate')
    parser.add_argument('--channels', type=int, default=128)
    parser.add_argument('--dilations', type=int, nargs='+', default=[1, 2, 4, 8, 16, 32, 64, 1],
                        help="'conv' encoder only")
    add_attention_arguments(parser)
    # loss
    parser.add_argument('--loss', choices=['mel', 'multiband', 'both'], default='both')
    parser.add_argument('--compression', type=float, default=0.5, help='spectral magnitudes ** this')
    parser.add_argument('--synthetic-coeff', type=float, default=1.0, help='0 turns off synthetic targets')
    parser.add_argument('--synthetic-batch-size', type=int, default=4)
    parser.add_argument('--flavors', nargs='+', choices=FLAVORS, default=list(FLAVORS),
                        help='geometries synthetic instruments are drawn from')
    parser.add_argument('--max-impulses', type=int, default=4, help='per synthetic instrument')
    # optimization / logging
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--collection', type=str, default='goo_physical.sqlite')
    parser.add_argument('--collection-size-limit-mb', type=float, default=2048,
                        help='the oldest audio is deleted past this size; <= 0 for no limit')
    parser.add_argument('--port', type=int, default=9996)
    args = parser.parse_args(argv)

    if args.hop % args.block != 0:
        raise ValueError('--hop must be divisible by --block')
    if args.n_samples % args.hop != 0:
        raise ValueError('--n-samples must be divisible by --hop')
    return args


def build(args):
    """-> (cfg, model, compute_loss(model, batch, key) -> (loss, aux))"""
    geometries = make_geometries(args.n_nodes, args.dim)
    cfg = GooConfig(
        n_nodes=geometries.n_nodes, dim=args.dim, n_samples=args.n_samples, block=args.block,
        sample_rate=args.samplerate, restitution=args.restitution,
        wall=args.wall, knee=args.wall_knee, wall_grad_clip=args.wall_grad_clip, max_impulses=args.max_impulses,
        control_stride=args.hop // args.block, **spring_config(args))

    model_key, hf_key = jax.random.split(jax.random.key(args.seed))
    hf = make_hf_generator(args.hf, cfg, hf_key, n_modes=args.n_modes, n_filters=args.n_filters)
    model = GooAutoencoder(
        cfg, hf, args.window, args.hop, args.channels, args.dilations, args.n_impulses, model_key,
        attention=attention_config_from_args(args))

    spectral_loss = make_spectral_loss(args)

    def compute_loss(model, batch, key):
        real_key, synth_key, s_noise_key, p_noise_key = jax.random.split(key, 4)

        guesses = jax.vmap(model.guess)(batch)
        recon = jax.vmap(model.render)(guesses, jax.random.split(real_key, batch.shape[0]))
        real_loss = jnp.mean(jax.vmap(spectral_loss)(batch, recon.audio))

        aux = dict(real=real_loss, recon=recon, collisions=jnp.mean(recon.n_collisions))

        if args.synthetic_coeff > 0:
            n = args.synthetic_batch_size

            def random_instrument(k):
                k_geo, k_phys, k_hf, k_noise = jax.random.split(k, 4)
                geometry = sample_geometry(k_geo, cfg, geometries, args.flavors)
                truth = Guess(sample_physics(k_phys, cfg, geometry), model.hf.sample(k_hf), jnp.array(1.0))
                audio = model.render(truth, k_noise, geometry.fixed).audio
                # the encoder hears (and the loss compares) max-normalized
                # audio, like the real data; the predicted gain absorbs it
                return audio / (jnp.max(jnp.abs(audio)) + 1e-8)

            synthetic = jax.lax.stop_gradient(jax.vmap(random_instrument)(jax.random.split(synth_key, n)))
            s_guesses = jax.vmap(model.guess)(synthetic)
            s_recon = jax.vmap(model.render)(s_guesses, jax.random.split(p_noise_key, n))
            synthetic_loss = jnp.mean(jax.vmap(spectral_loss)(synthetic, s_recon.audio))
            aux.update(synthetic_loss=synthetic_loss, synthetic=synthetic, synthetic_recon=s_recon.audio)
        else:
            synthetic_loss = jnp.zeros(())

        return real_loss + args.synthetic_coeff * synthetic_loss, aux

    return cfg, model, compute_loss


def main():
    args = parse_args()
    cfg, model, compute_loss = build(args)
    key = jax.random.key(args.seed + 1)

    optimizer = optax.apply_if_finite(
        optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.lr)),
        max_consecutive_errors=100)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    @eqx.filter_jit
    def train_step(model, opt_state, batch, key):
        (loss, aux), grads = eqx.filter_value_and_grad(compute_loss, has_aux=True)(model, batch, key)
        updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_array))
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss, aux

    size_limit_mb = args.collection_size_limit_mb if args.collection_size_limit_mb > 0 else None
    collection = SqliteCollection(path=args.collection, size_limit_mb=size_limit_mb)
    # conjure looks up a logger's audio by name prefix, so no name may be a
    # prefix of another (as 'recon' was of 'recon-lf')
    names = ['orig', 'recon-mix', 'recon-lf', 'recon-hf']
    if args.synthetic_coeff > 0:
        names += ['synthetic-target', 'synthetic-recon']
    audio_loggers = dict(zip(names, loggers(
        names, 'audio/wav', lambda x: encode_audio(x, samplerate=args.samplerate), collection)))
    serve_conjure(list(audio_loggers.values()), port=args.port, n_workers=1, web_components_version='0.0.102')

    print(f'jax backend: {jax.default_backend()}, devices: {jax.devices()}')
    print(f'physics at {cfg.sample_rate / cfg.block:.0f} Hz, {cfg.n_nodes} nodes, {cfg.springs} springs, hf={args.hf} '
          f'({model.n_physics_params} physics + {model.hf.n_params} hf params/example, '
          f'control every {cfg.control_stride} steps)')

    stream = batch_stream(args.mode, args.batch_size, args.n_samples, args.samplerate)
    for i, batch in zip(itertools.count(), stream):
        key, step_key = jax.random.split(key)
        model, opt_state, loss, aux = train_step(model, opt_state, batch, step_key)

        recon = aux['recon']
        audio_loggers['orig'](max_norm(np.asarray(batch[0])))
        audio_loggers['recon-mix'](max_norm(np.asarray(recon.audio[0])))
        audio_loggers['recon-lf'](max_norm(np.asarray(recon.lf[0])))
        audio_loggers['recon-hf'](max_norm(np.asarray(recon.hf[0])))

        line = f'{i} loss {float(loss):.4f}  real {float(aux["real"]):.4f}  collisions {float(aux["collisions"]):.0f}'
        if args.synthetic_coeff > 0:
            audio_loggers['synthetic-target'](max_norm(np.asarray(aux['synthetic'][0])))
            audio_loggers['synthetic-recon'](max_norm(np.asarray(aux['synthetic_recon'][0])))
            line += f'  synthetic {float(aux["synthetic_loss"]):.4f}'
        print(line)


if __name__ == '__main__':
    main()
