"""
Iterative refinement of a set of events toward a target, a sibling of
`jax_ae.py` that reuses its event generators, but instead of removing events
from the target one at a time, starts from a fixed-size set of random
("noise") events and repeatedly nudges *all* of them toward the target.

State: `--n-events` events, each with

    coarse   an integer frame (its start sample is `coarse * hop`)
    fine     a fraction of a hop, in (0, 1), kept as a logit
    magnitude  its L2 norm, in (--min-magnitude, --max-magnitude),
             log-scaled, kept as a logit (as in jax_ae's magnitude head)
    event    an `--event-dim` vector in (-1, 1), the generator's input,
             kept as its pre-tanh latent
    key      a fixed random key for the generator's noise, so an event
             that doesn't change doesn't change its sound either

Everything continuous is stored unconstrained, so a delta is just added, and
a zero delta is exactly the identity.

One step:

    1. Render every event (as in `EventAutoencoder.render`: the generator's
       output, normalized to unit norm, times the magnitude, shifted by
       `fine * hop`, placed at `coarse * hop`), sum, and take the STFT.
    2. A transformer sees one token per event (its event vector, fine
       offset, and magnitude, both absolute and relative to the target's
       norm) and one token per frame (log spectrogram of the target and of
       the current reconstruction, both scaled by the target's level).
       Attention is unmasked, and rotary position embeddings rotate with
       *time in frames*: `coarse + fine` for events, the frame index for
       frames, so every event sees exactly where it is relative to every
       frame (and every other event).
    3. Heads on the event tokens give each event's deltas: additive changes
       to the fine, magnitude and event latents, and logits over a relative
       coarse shift of -R..R frames (`--max-shift`), masked so it stays in
       the segment.  The shift is chosen by argmax, with a straight-through
       one-hot: the event is rendered through a convolution with the one-hot
       (upsampled to impulses a hop apart), so its gradient is the
       softmax's.  The output heads start at zero, and the shift logits
       with a bias toward "don't move", so the untrained model is the
       identity.

Loss: after each step, the L1 distance between the target's spectrogram
and the refined reconstruction's, relative to the target's L1 norm (1 for
silence), as in jax_ae's `--energy-loss final`.  Steps are trained
greedily: the state is not differentiated through from one step to the
next, so each step is rewarded only for how close it gets from where it
started.  A state that can't be improved is then best left alone, which is
what should drive the deltas to zero near convergence (`--delta-coeff`
penalizes them directly, too).

Training starts each batch from noise, runs a random number (0 to
`--max-warmup`) of steps without gradients, so later states are seen too,
then `--grad-steps` steps with.  The generator is trained jointly, through
the same loss.

Monitored with conjure: the target ('orig'), the reconstruction after the
last training step ('recon'), and, every `--eval-every` iterations, a fresh
noise start ('noise') refined for `--eval-steps` steps ('refined'), with its
error and mean delta size along the way printed, to see whether it keeps
improving and settles.
"""
import argparse
import itertools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from conjure import SqliteCollection, loggers, serve_conjure
from conjure.logger import encode_audio

from hyper_rnn import batch_stream, max_norm, stft
from jax_ae import add_generator_arguments, build_generator, straight_through_one_hot


# ---------------------------------------------------------------------------
# transformer

class Linear(eqx.Module):
    w: jax.Array
    b: jax.Array

    def __init__(self, key, n_in: int, n_out: int, std: float = None):
        std = n_in ** -0.5 if std is None else std
        self.w = std * jax.random.normal(key, (n_in, n_out))
        self.b = jnp.zeros((n_out,))

    def __call__(self, x):
        return x @ self.w + self.b


class RMSNorm(eqx.Module):
    scale: jax.Array

    def __init__(self, dim: int):
        self.scale = jnp.ones((dim,))

    def __call__(self, x):
        return x * jax.lax.rsqrt(jnp.mean(x ** 2, axis=-1, keepdims=True) + 1e-6) * self.scale


def rotary_angles(times: jnp.ndarray, n: int, periods) -> jnp.ndarray:
    """
    times: (length,), in frames (fractional for events)
    returns: (length, n) angles, at `n` geometrically spaced periods
    """
    lo, hi = periods
    p = lo * (hi / lo) ** (jnp.arange(n) / max(1, n - 1))
    return 2 * jnp.pi * times[:, None] / p


def rotate(x, cos, sin):
    """x: (length, heads, head_dim); cos, sin: (length, head_dim // 2)"""
    x1, x2 = jnp.split(x, 2, axis=-1)
    cos, sin = cos[:, None], sin[:, None]
    return jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


class Block(eqx.Module):
    """Pre-norm, unmasked attention with QK-norm and rotary time, then an MLP."""
    norm1: RMSNorm
    qkv: Linear
    q_norm: RMSNorm
    k_norm: RMSNorm
    out: Linear
    norm2: RMSNorm
    up: Linear
    down: Linear
    n_heads: int = eqx.field(static=True)

    def __init__(self, key, dim: int, n_heads: int, n_layers: int):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        head_dim = dim // n_heads
        residual_std = dim ** -0.5 / np.sqrt(2 * n_layers)
        self.n_heads = n_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = Linear(k1, dim, 3 * dim)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)
        self.out = Linear(k2, dim, dim, residual_std)
        self.norm2 = RMSNorm(dim)
        self.up = Linear(k3, dim, 4 * dim)
        self.down = Linear(k4, 4 * dim, dim, residual_std / 2)

    def __call__(self, x, cos, sin):
        """x: (length, dim)"""
        length, dim = x.shape
        q, k, v = jnp.split(self.qkv(self.norm1(x)), 3, axis=-1)
        shape = (length, self.n_heads, dim // self.n_heads)
        q = rotate(self.q_norm(q.reshape(shape)), cos, sin)
        k = rotate(self.k_norm(k.reshape(shape)), cos, sin)
        v = v.reshape(shape)
        scores = jnp.einsum('qnh,knh->nqk', q, k) / np.sqrt(shape[-1])
        attended = jnp.einsum('nqk,knh->qnh', jax.nn.softmax(scores, axis=-1), v)
        x = x + self.out(attended.reshape(length, dim))
        return x + self.down(jax.nn.gelu(self.up(self.norm2(x))))


class Head(eqx.Module):
    """A small MLP whose output layer starts at zero (so: zero deltas)."""
    norm: RMSNorm
    hidden: Linear
    out: Linear

    def __init__(self, key, dim: int, n_out: int):
        k1, k2 = jax.random.split(key)
        self.norm = RMSNorm(dim)
        self.hidden = Linear(k1, dim, dim)
        self.out = Linear(k2, dim, n_out, std=0.)

    def __call__(self, h):
        return self.out(jax.nn.gelu(self.hidden(self.norm(h))))


# ---------------------------------------------------------------------------
# the model

class EventRefiner(eqx.Module):
    generator: eqx.Module
    frame_in: Linear
    event_in: Linear
    frame_type: jax.Array
    event_type: jax.Array
    blocks: list
    to_shift: Head
    shift_bias: jax.Array
    to_fine: Head
    to_magnitude: Head
    to_event: Head

    n_samples: int = eqx.field(static=True)
    window: int = eqx.field(static=True)
    hop: int = eqx.field(static=True)
    event_dim: int = eqx.field(static=True)
    max_shift: int = eqx.field(static=True)
    min_magnitude: float = eqx.field(static=True)
    max_magnitude: float = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)

    def __init__(
            self,
            generator: eqx.Module,
            n_samples: int,
            window: int,
            hop: int,
            event_dim: int,
            max_shift: int,
            min_magnitude: float,
            max_magnitude: float,
            dim: int,
            n_layers: int,
            n_heads: int,
            stay_bias: float,
            key):
        self.generator = generator
        self.n_samples = n_samples
        self.window = window
        self.hop = hop
        self.event_dim = event_dim
        self.max_shift = max_shift
        self.min_magnitude = min_magnitude
        self.max_magnitude = max_magnitude
        self.head_dim = dim // n_heads

        keys = jax.random.split(key, 8 + n_layers)
        n_coeffs = window // 2 + 1
        # target and current log spectrograms
        self.frame_in = Linear(keys[0], 2 * n_coeffs, dim)
        # event vector, fine, magnitude logit's sigmoid, log magnitude
        # relative to the target's norm
        self.event_in = Linear(keys[1], event_dim + 3, dim)
        self.frame_type = 0.02 * jax.random.normal(keys[2], (dim,))
        self.event_type = 0.02 * jax.random.normal(keys[3], (dim,))
        self.blocks = [Block(k, dim, n_heads, n_layers) for k in keys[8:]]

        n_shifts = 2 * max_shift + 1
        self.to_shift = Head(keys[4], dim, n_shifts)
        # untrained, every event stays where it is
        self.shift_bias = jnp.zeros((n_shifts,)).at[max_shift].set(stay_bias)
        self.to_fine = Head(keys[5], dim, 1)
        self.to_magnitude = Head(keys[6], dim, 1)
        self.to_event = Head(keys[7], dim, event_dim)

    @property
    def n_frames(self) -> int:
        return self.n_samples // self.hop

    def spectrogram(self, audio: jnp.ndarray) -> jnp.ndarray:
        """audio: (n_samples,) -> (n_frames, n_coeffs)"""
        return stft(audio, ws=self.window, step=self.hop, pad=True)

    def magnitude(self, logit: jnp.ndarray) -> jnp.ndarray:
        log_min, log_max = np.log(self.min_magnitude), np.log(self.max_magnitude)
        return jnp.exp(log_min + jax.nn.sigmoid(logit) * (log_max - log_min))

    def noise(self, key, n_events: int, magnitude_logit: float) -> dict:
        """A random starting state: uniform frames, everything else gaussian."""
        coarse_key, fine_key, magnitude_key, event_key = jax.random.split(key, 4)
        return dict(
            coarse=jax.random.randint(coarse_key, (n_events,), 0, self.n_frames),
            fine=jax.random.normal(fine_key, (n_events,)),
            magnitude=magnitude_logit + jax.random.normal(magnitude_key, (n_events,)),
            event=jax.random.normal(event_key, (n_events, self.event_dim)))

    def render_event(self, coarse, shift, fine, magnitude, event, key, context) -> jnp.ndarray:
        """
        coarse: int frame, before the shift
        shift: (2 * max_shift + 1,), a (straight-through) one-hot over
            relative shifts of -max_shift..max_shift frames
        fine: in (0, 1), a fraction of a hop
        magnitude: the event's L2 norm
        event: (event_dim,), in (-1, 1)
        returns: (n_samples,)
        """
        samples = self.generator(event, key, context)
        samples = samples / (jnp.linalg.norm(samples) + 1e-8) * magnitude

        # placed at `coarse`, on a canvas long enough that it rings out
        # rather than wrapping
        canvas = jnp.zeros(self.n_samples + samples.shape[0])
        canvas = jax.lax.dynamic_update_slice(canvas, samples, (coarse * self.hop,))

        # then convolved with the shift's impulses, one hop apart, and
        # delayed by the fine offset, both in one (linear, not circular)
        # FFT product; cropping from max_shift hops in undoes the kernel's
        # offset, so the one-hot's middle (no shift) is the identity
        impulses = jnp.zeros((shift.shape[0], self.hop)).at[:, 0].set(shift).reshape(-1)
        n = canvas.shape[0] + impulses.shape[0]
        k = jnp.arange(n // 2 + 1)
        spec = jnp.fft.rfft(canvas, n=n) * jnp.fft.rfft(impulses, n=n)
        spec = spec * jnp.exp(-2j * jnp.pi * k * fine * self.hop / n)
        start = self.max_shift * self.hop
        return jnp.fft.irfft(spec, n=n)[start:start + self.n_samples]

    def render(self, state: dict, keys, context, shift=None) -> jnp.ndarray:
        """
        state: one item's events (see `noise`)
        keys: (n_events,), the generator's noise
        shift: (n_events, 2 * max_shift + 1), or None for no shift
        returns: (n_samples,), all events summed
        """
        if shift is None:
            shift = jnp.zeros((state['coarse'].shape[0], 2 * self.max_shift + 1)).at[:, self.max_shift].set(1.)
        audio = jax.vmap(lambda c, s, f, m, e, kk: self.render_event(c, s, f, m, e, kk, context))(
            state['coarse'], shift, jax.nn.sigmoid(state['fine']), self.magnitude(state['magnitude']),
            jnp.tanh(state['event']), keys)
        return audio.sum(axis=0)

    def deltas(self, state: dict, current_spec: jnp.ndarray, target_spec: jnp.ndarray,
               target_norm: jnp.ndarray) -> dict:
        """
        One item's per-event deltas.

        current_spec, target_spec: (n_frames, n_coeffs)
        target_norm: the target audio's L2 norm
        returns: dict of shift logits (n_events, 2 * max_shift + 1), masked
            to stay in the segment, and fine, magnitude (n_events,) and
            event (n_events, event_dim) deltas
        """
        level = jnp.mean(target_spec) + 1e-8
        frames = jnp.concatenate([jnp.log1p(target_spec / level), jnp.log1p(current_spec / level)], axis=-1)
        x_frames = self.frame_in(frames) + self.frame_type

        fine = jax.nn.sigmoid(state['fine'])
        relative = jnp.log(self.magnitude(state['magnitude'])) - jnp.log(target_norm + 1e-8)
        events = jnp.concatenate([
            jnp.tanh(state['event']),
            fine[:, None],
            jax.nn.sigmoid(state['magnitude'])[:, None],
            relative[:, None]], axis=-1)
        x_events = self.event_in(events) + self.event_type

        n_events = events.shape[0]
        x = jnp.concatenate([x_events, x_frames], axis=0)
        times = jnp.concatenate([state['coarse'] + fine, jnp.arange(self.n_frames, dtype=jnp.float32)])
        angles = rotary_angles(times, self.head_dim // 2, (2., 4. * self.n_frames))
        cos, sin = jnp.cos(angles), jnp.sin(angles)
        for block in self.blocks:
            x = block(x, cos, sin)
        h = x[:n_events]

        offsets = jnp.arange(2 * self.max_shift + 1) - self.max_shift
        target = state['coarse'][:, None] + offsets[None, :]
        valid = (target >= 0) & (target < self.n_frames)
        shift_logits = jnp.where(valid, jax.vmap(self.to_shift)(h) + self.shift_bias, -1e9)

        return dict(
            shift=shift_logits,
            fine=jax.vmap(self.to_fine)(h)[:, 0],
            magnitude=jax.vmap(self.to_magnitude)(h)[:, 0],
            event=jax.vmap(self.to_event)(h))

    def step(self, state: dict, keys, current_spec, target_spec, target_norm, context):
        """
        One refinement step, for one item.

        returns: the new state (the shift resolved to an integer frame), the
            new state's audio (differentiable, through the straight-through
            shift), and the deltas
        """
        d = self.deltas(state, current_spec, target_spec, target_norm)
        shift = jax.vmap(straight_through_one_hot)(d['shift'])
        moved = dict(
            coarse=state['coarse'],
            fine=state['fine'] + d['fine'],
            magnitude=state['magnitude'] + d['magnitude'],
            event=state['event'] + d['event'])
        audio = self.render(moved, keys, context, shift)
        new_state = dict(moved, coarse=state['coarse'] + jnp.argmax(d['shift'], axis=-1) - self.max_shift)
        return new_state, audio, d


# ---------------------------------------------------------------------------
# training

def spectral_error(target_spec: jnp.ndarray, spec: jnp.ndarray) -> jnp.ndarray:
    """L1 spectrogram distance relative to the target's L1 norm (1 for silence)"""
    return jnp.abs(target_spec - spec).sum() / (jax.lax.stop_gradient(jnp.abs(target_spec).sum()) + 1e-8)


def delta_size(model: EventRefiner, d: dict) -> dict:
    """mean absolute continuous deltas, and the fraction of events that moved frames"""
    moved = jnp.argmax(d['shift'], axis=-1) != model.max_shift
    return dict(
        fine=jnp.abs(d['fine']).mean(),
        magnitude=jnp.abs(d['magnitude']).mean(),
        event=jnp.abs(d['event']).mean(),
        moved=moved.mean())


def refine(model: EventRefiner, state, keys, target_spec, target_norm, context, n_steps: int):
    """
    `n_steps` steps without gradients, for one item.

    returns: the final state, its spectrogram, and each step's error and
        delta sizes, (n_steps,) each, plus the final audio
    """
    current = model.spectrogram(model.render(state, keys, context))

    def body(carry, _):
        state, current, _ = carry
        state, audio, d = model.step(state, keys, current, target_spec, target_norm, context)
        spec = model.spectrogram(audio)
        return (state, spec, audio), dict(error=spectral_error(target_spec, spec), **delta_size(model, d))

    (state, current, audio), history = jax.lax.scan(
        body, (state, current, jnp.zeros(model.n_samples)), None, length=n_steps)
    return state, current, history, audio


def train_loss(model: EventRefiner, state, keys, current_spec, target_spec, target_norm, context,
               n_steps: int, delta_coeff: float):
    """
    `n_steps` greedy steps, for one item: each step's error after it,
    averaged, with no gradient through the state between steps.
    """

    def body(carry, _):
        state, current = carry
        state, audio, d = model.step(state, keys, current, target_spec, target_norm, context)
        spec = model.spectrogram(audio)
        error = spectral_error(target_spec, spec)
        penalty = (d['fine'] ** 2).mean() + (d['magnitude'] ** 2).mean() + (d['event'] ** 2).mean()
        carry = (jax.tree.map(jax.lax.stop_gradient, state), jax.lax.stop_gradient(spec))
        return carry, dict(error=error, penalty=penalty, audio=audio, **delta_size(model, d))

    _, out = jax.lax.scan(
        jax.checkpoint(body, prevent_cse=False), (state, current_spec), None, length=n_steps)
    loss = out['error'].mean() + delta_coeff * out['penalty'].mean()
    return loss, out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=['train', 'overfit'], required=True)
    parser.add_argument('--batch-size', type=int, default=2, help='ignored in overfit mode')
    parser.add_argument('--n-samples', type=int, default=2 ** 17)
    parser.add_argument('--samplerate', type=int, default=22050)
    parser.add_argument('--window', type=int, default=2048, help='spectrogram window size')
    parser.add_argument('--hop', type=int, default=256, help='spectrogram hop size (the coarse time grid)')
    add_generator_arguments(parser)
    parser.add_argument('--min-magnitude', type=float, default=0.01, help="smallest event magnitude (L2 norm)")
    parser.add_argument('--max-magnitude', type=float, default=50., help="largest event magnitude (L2 norm)")

    parser.add_argument('--n-events', type=int, default=32, help='events in the state')
    parser.add_argument('--init-magnitude-logit', type=float, default=-2.,
                        help='mean of the noise state\'s magnitude logits (sigmoid -> log-magnitude range); '
                             '-2 is ~0.1 at the default range')
    parser.add_argument('--max-shift', type=int, default=16, help='largest coarse move per step, in frames')
    parser.add_argument('--stay-bias', type=float, default=2.,
                        help="initial shift-logit bias for not moving (the other heads start at zero)")
    parser.add_argument('--dim', type=int, default=256, help='transformer width')
    parser.add_argument('--layers', type=int, default=6)
    parser.add_argument('--heads', type=int, default=8, help='--dim / heads must be divisible by 4')

    parser.add_argument('--grad-steps', type=int, default=2, help='refinement steps trained per batch')
    parser.add_argument('--max-warmup', type=int, default=14,
                        help='at most this many refinement steps (uniformly 0..this) are run without '
                             'gradients first, so later states are trained too')
    parser.add_argument('--delta-coeff', type=float, default=0.,
                        help='penalty on the mean squared continuous deltas')
    parser.add_argument('--eval-steps', type=int, default=32, help='steps refined from noise when evaluating')
    parser.add_argument('--eval-every', type=int, default=50)

    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--collection', type=str, default='jax_refine.sqlite')
    parser.add_argument('--collection-size-limit-mb', type=float, default=2048)
    parser.add_argument('--port', type=int, default=9995)
    parser.add_argument('--save-path', type=str, default=None, help='where to save the model, if anywhere')
    parser.add_argument('--save-every', type=int, default=500)
    return parser


def build_model(args, key) -> EventRefiner:
    generator_key, model_key = jax.random.split(key)
    return EventRefiner(
        generator=build_generator(args, generator_key),
        n_samples=args.n_samples,
        window=args.window,
        hop=args.hop,
        event_dim=args.event_dim,
        max_shift=args.max_shift,
        min_magnitude=args.min_magnitude,
        max_magnitude=args.max_magnitude,
        dim=args.dim,
        n_layers=args.layers,
        n_heads=args.heads,
        stay_bias=args.stay_bias,
        key=model_key)


def main():
    args = build_parser().parse_args()
    if args.n_samples % args.hop != 0:
        raise ValueError('--n-samples must be divisible by --hop')
    if (args.dim // args.heads) % 4 != 0:
        raise ValueError('--dim / --heads must be divisible by 4')

    size_limit_mb = args.collection_size_limit_mb if args.collection_size_limit_mb > 0 else None
    collection = SqliteCollection(path=args.collection, size_limit_mb=size_limit_mb)
    audio_loggers = loggers(
        ['orig', 'recon', 'noise', 'refined'],
        'audio/wav',
        lambda x: encode_audio(x, samplerate=args.samplerate),
        collection)
    orig_audio, recon_audio, noise_audio, refined_audio = audio_loggers
    serve_conjure(audio_loggers, port=args.port, n_workers=1, web_components_version='0.0.102')

    model_key, random_key = jax.random.split(jax.random.key(args.seed))
    model = build_model(args, model_key)

    optimizer = optax.apply_if_finite(
        optax.chain(optax.clip(0.5), optax.adam(args.lr)),
        max_consecutive_errors=100)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    def start(model, batch, key):
        """noise states, their generator keys, and the targets' spectrograms and norms"""
        n = batch.shape[0]
        state_key, generator_key = jax.random.split(key)
        states = jax.vmap(lambda kk: model.noise(kk, args.n_events, args.init_magnitude_logit))(
            jax.random.split(state_key, n))
        keys = jax.random.split(generator_key, (n, args.n_events))
        return states, keys, jax.vmap(model.spectrogram)(batch), jnp.linalg.norm(batch, axis=-1)

    @eqx.filter_jit
    def train_step(model, opt_state, batch, key, n_warmup):
        start_key, key = jax.random.split(key)
        states, keys, target_specs, target_norms = start(model, batch, start_key)
        context = model.generator.prepare()

        # warmup, without gradients: a dynamic number of steps is a while
        # loop, which reverse-mode autodiff can't go through, so it's kept
        # out of `loss_fn`
        frozen, frozen_context = model, context
        currents = jax.vmap(lambda s, kk: frozen.spectrogram(frozen.render(s, kk, frozen_context)))(states, keys)

        def warm(_, carry):
            states, currents = carry
            states, audio, _ = jax.vmap(
                lambda s, kk, c, t, tn: frozen.step(s, kk, c, t, tn, frozen_context))(
                states, keys, currents, target_specs, target_norms)
            return states, jax.vmap(frozen.spectrogram)(audio)

        states, currents = jax.lax.fori_loop(0, n_warmup, warm, (states, currents))
        start_error = jax.vmap(spectral_error)(target_specs, currents).mean()

        def loss_fn(model):
            context = model.generator.prepare()
            losses, out = jax.vmap(
                lambda s, kk, c, t, tn: train_loss(
                    model, s, kk, c, t, tn, context, args.grad_steps, args.delta_coeff))(
                states, keys, currents, target_specs, target_norms)
            return losses.mean(), out

        (loss, out), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(model)
        updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_array))
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss, start_error, out

    @eqx.filter_jit
    def evaluate(model, target, key):
        """refine one target from noise, for --eval-steps steps"""
        states, keys, target_specs, target_norms = start(model, target[None], key)
        context = model.generator.prepare()
        state = jax.tree.map(lambda x: x[0], states)
        noise = model.render(state, keys[0], context)
        start_error = spectral_error(target_specs[0], model.spectrogram(noise))
        _, _, history, audio = refine(
            model, state, keys[0], target_specs[0], target_norms[0], context, args.eval_steps)
        return noise, audio, start_error, history

    print(f'jax backend: {jax.default_backend()}, devices: {jax.devices()}')
    stream = batch_stream(args.mode, args.batch_size, args.n_samples, args.samplerate)
    rng = np.random.default_rng(args.seed)

    for i, batch in zip(itertools.count(), stream):
        random_key, step_key = jax.random.split(random_key)
        n_warmup = int(rng.integers(0, args.max_warmup + 1))
        model, opt_state, loss, start_error, out = train_step(
            model, opt_state, batch, step_key, jnp.asarray(n_warmup))

        if args.save_path and i > 0 and i % args.save_every == 0:
            eqx.tree_serialise_leaves(args.save_path, model)

        orig_audio(max_norm(np.asarray(batch[0])))
        recon_audio(max_norm(np.asarray(out['audio'][0, -1])))

        errors = np.asarray(out['error']).mean(axis=0)
        print(
            f'{i} loss {float(loss):.4f}  warmup {n_warmup:2d}  error {float(start_error):.3f} -> '
            + ' -> '.join(f'{e:.3f}' for e in errors)
            + f'  moved {float(out["moved"].mean()):.2f}'
            + f'  |d| fine {float(out["fine"].mean()):.3f}'
            + f' mag {float(out["magnitude"].mean()):.3f} event {float(out["event"].mean()):.3f}')

        if i % args.eval_every == 0:
            random_key, eval_key = jax.random.split(random_key)
            noise, refined, eval_start, history = evaluate(model, batch[0], eval_key)
            noise_audio(max_norm(np.asarray(noise)))
            refined_audio(max_norm(np.asarray(refined)))
            shown = sorted({0, 1, 3, 7, 15, 31, args.eval_steps - 1} & set(range(args.eval_steps)))
            error = np.asarray(history['error'])
            print(
                f'  eval: error {float(eval_start):.3f} (noise) '
                + ' '.join(f'[{s + 1}] {error[s]:.3f}' for s in shown)
                + f'  last step: moved {float(history["moved"][-1]):.2f}'
                + f' |d| fine {float(history["fine"][-1]):.4f} mag {float(history["magnitude"][-1]):.4f}'
                + f' event {float(history["event"][-1]):.4f}')


if __name__ == '__main__':
    main()
