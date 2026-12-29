"""
An audio autoencoder that decomposes a segment of audio greedily, one event
at a time, in the spirit of `iterativedecomposition.py`, but in jax.

At each of a fixed number of steps:

    1. The encoder (an anti-causal, dilated conv stack, as in `hyper_rnn.py`)
       hears the current *residual* spectrogram, joined with a positional
       encoding of each frame, and produces one vector per frame.
    2. Per-frame (1x1) heads turn each frame's vector into a *candidate*
       event starting in that frame:
         - a magnitude (log-scaled, bounded),
         - a "fine" offset in [0, 1), the fraction of a hop into the frame
           at which the event starts, and
         - a low-dimensional event vector.
    3. The frame whose candidate has the largest magnitude is selected (as in
       `iterativedecomposition.py`, where the same relu'd attention value
       both selects the frame and scales the event).  That frame index is the
       event's "coarse" position.
    4. The event generator turns the selected event vector into samples.
       By default (`--generator resonance`, see `ResonanceGenerator`):
       enveloped noise, convolved with a segment-length resonance mixed from
       a learned bank of stacked damped harmonic oscillators (as in
       songsplat), a dry/filtered mix, then a mixture of fixed room impulse
       responses and a dry/wet mix.  Or
       (`--generator atoms`) a sparse, linear combination of a learned
       dictionary of raw-sample atoms.  Or (`--generator parallel`, see
       `ParallelGenerator`) `parallel.py`'s whole pipeline: hard-sparse
       control signals driving layers of routed damped harmonic
       oscillators (by default, resonators run per sample, each driven by
       its own mix of strikes, noise and a bowed sawtooth), then a room.  Or (`--generator multires`, see
       `MultiResolutionGenerator`) a router's (straight-through) choice of
       one of several octave bands, whose expert generates that band's
       complex FFT coefficients and a gamma envelope, then a room; these
       events are half the segment long.  Or (`--generator multires-full`,
       see `MultiResolutionFullGenerator`) every band at once, in a
       constant-Q time/frequency tiling, then a room.  Or (`--generator
       siren`, see `SirenGenerator`) a SIREN (sine-activated coordinate
       network) evaluated at every sample, over a learned positional
       encoding shared by all events, with weights generated from the
       event vector by a hypernetwork, under a gamma envelope, then a
       room.  Or (`--generator nerf`, see `NerfGenerator`) the same, but
       over a learned per-sample positional-encoding table (initialized as
       noise), with leaky-ReLU layers.  The result is normalized to unit
       (L2) norm, so the event vector describes only the event's character,
       then scaled by the magnitude, circularly FFT-shifted by `fine * hop`
       samples (fine position; the buffer has a hop of zero padding, so
       nothing audible wraps around), and placed at sample `frame * hop`
       (coarse position).
    5. The event's spectrogram is subtracted from the residual.

The selection itself is not differentiable.  The selected frame's heads get
gradients from the loss, so a frame chosen wrongly has its magnitude pushed
down until another frame wins, and the fine offset learns sub-frame timing.

By default (`--energy-loss greedy`), the loss is greedy: each step is
rewarded for the energy it removes from the residual spectrogram it was
given (the residual is not differentiated through, so steps don't trade off
against each other).  It's normalized by
the target's energy, so the summed loss is -(fraction of energy removed).
Alternatively (`--energy-loss final`), there's no per-step energy loss at
all: just the mean absolute error between the target's spectrogram and the
spectrogram of the final reconstruction (all events summed), normalized by
the target's L1 norm, so it's 1 for silence.  The steps then share credit,
and can trade off against each other.

Alongside it (by default; `--information-coeff 0` turns it off), each step is
also rewarded for the *information* it removes, regardless of scale: the
residual spectrogram, normalized to sum to one, is treated as a distribution
over (frame, bin) cells, and its entropy, relative to the maximum (a flat
spectrogram), measures how far it is from structureless, uniform noise.
Each step is rewarded for the increase in entropy it causes, normalized by
the target's entropy deficit, so this summed loss is -(fraction of the
target's structure removed).  Since it ignores scale, late steps, which can
only remove a sliver of the energy, still count fully for flattening what's
left.  Over-subtraction is clipped to zero before measuring, so it digs holes
(structure) rather than counting as added noise.  White noise's spectrogram
is about 1% short of the maximum entropy, real segments 13-23% short.

By default (`--information-scope patches`), that measurement isn't made on
the whole spectrogram but on half-overlapping patches of it, in two shapes:
"tall" (`--tall-patch`, short and spanning many bins) and "wide"
(`--wide-patch`, long and spanning few bins).  Each patch is normalized to
sum to one on its own, so a quiet region's structure counts as much as a
loud one's (the energy loss handles level).  Each shape's summed patch
deficits are normalized by the target's, and the two shapes are averaged.
`--information-scope global` restores the whole-spectrogram version.

An auxiliary, self-supervised loss: synthetic targets are built from a few
known events, with random frames and fine offsets, random magnitudes
(log-uniform over the magnitude head's range) and random event vectors
(uniform over the event head's tanh-bounded range).  The same iterative
process runs on these, with the same greedy loss, and additionally, each
step's selected event is matched to a known one (a rough, greedy best
alignment on position, magnitude and event vector).  Then, at each step, the
heads' outputs *at the matched known event's frame* (not the selected frame)
are pulled toward the known fine offset, magnitude and event vector, i.e.,
the candidates are trained where the events really are, which is also what
makes those frames win the selection.
"""
import argparse
import glob
import itertools
import json
import os
import sys
import time
from typing import Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from conjure import SqliteCollection, SupportedContentType, NumpySerializer, NumpyDeserializer, loggers, serve_conjure
from conjure.logger import encode_audio

from hyper_rnn import (
    PARALLEL_DT, AntiCausalBlock, batch_stream, fft_shift, flattened_multiband_spectrogram, leaky_integrator,
    max_norm, modified_damped_harmonic_oscillator, stft)
from scalar_jax import gaussian_blur
from jax_scale_attention import AttentionEncoder


# ---------------------------------------------------------------------------
# helpers

def positional_encoding(n_frames: int, n_freqs: int) -> jnp.ndarray:
    """
    (2 * n_freqs + 1, n_frames): the normalized time itself, followed by
    sines and cosines at octave-spaced frequencies.
    """
    t = jnp.linspace(0, 1, n_frames, endpoint=False)
    freqs = (2.0 ** jnp.arange(n_freqs)) * jnp.pi
    angles = freqs[:, None] * t[None, :]
    return jnp.concatenate([t[None, :], jnp.sin(angles), jnp.cos(angles)], axis=0)


def sparsify_by_magnitude(x: jnp.ndarray, n_to_keep: int) -> jnp.ndarray:
    """
    Keep the `n_to_keep` elements of `x` with the largest magnitudes (signs
    intact), zeroing the rest.
    """
    _, indices = jax.lax.top_k(jnp.abs(x), n_to_keep)
    return jnp.zeros_like(x).at[indices].set(x[indices])


def gamma_noise_dictionary(key, n_atoms: int, atom_size: int) -> jnp.ndarray:
    """
    (n_atoms, atom_size): uniform [-1, 1] white noise, each atom under a
    gamma-distribution-shaped envelope, t ** (k - 1) * exp(-t / theta),
    peak-normalized, with random shape k in [1, 4] and a mean duration
    (k * theta) log-uniform in [32, atom_size / 4] samples.  The last 10% of
    each atom is faded out, so nothing is cut off abruptly.
    """
    k_shape, k_dur, k_noise = jax.random.split(key, 3)
    shape = jax.random.uniform(k_shape, (n_atoms, 1), minval=1., maxval=4.)
    mean_duration = jnp.exp(jax.random.uniform(
        k_dur, (n_atoms, 1), minval=np.log(32.), maxval=np.log(atom_size / 4)))
    theta = mean_duration / shape

    t = jnp.arange(atom_size)[None, :] + 1.
    log_env = (shape - 1) * jnp.log(t) - t / theta
    env = jnp.exp(log_env - log_env.max(axis=-1, keepdims=True))

    fade_size = atom_size // 10
    fade = jnp.concatenate([jnp.ones(atom_size - fade_size), jnp.linspace(1, 0, fade_size)])

    noise = jax.random.uniform(k_noise, (n_atoms, atom_size), minval=-1, maxval=1)
    return noise * env * fade


def greedy_match(cost: jnp.ndarray) -> jnp.ndarray:
    """
    A rough best alignment: repeatedly pair the (predicted, known) events
    with the lowest remaining cost, removing both from consideration.

    cost: (n_predicted, n_known), n_predicted == n_known
    returns: (n_predicted,), the known event matched to each predicted one
    """
    n = cost.shape[0]

    def body(_, state):
        cost, assignment = state
        flat_index = jnp.argmin(cost)
        i, j = flat_index // n, flat_index % n
        assignment = assignment.at[i].set(j)
        cost = cost.at[i, :].set(jnp.inf).at[:, j].set(jnp.inf)
        return cost, assignment

    _, assignment = jax.lax.fori_loop(0, n, body, (cost, jnp.zeros(n, dtype=jnp.int32)))
    return assignment


# ---------------------------------------------------------------------------
# event generators
#
# Each maps an event vector (and a random key, for generators that use fresh
# noise) to `size` samples.  `EventAutoencoder.render` then normalizes the
# result to unit norm, scales it by the event's magnitude and positions it.

def fft_convolve(a: jnp.ndarray, b: jnp.ndarray, size: int) -> jnp.ndarray:
    """
    The (linear, not circular) convolution of `a` and `b`, cropped to its
    first `size` samples.
    """
    n = a.shape[-1] + b.shape[-1]
    return jnp.fft.irfft(jnp.fft.rfft(a, n=n) * jnp.fft.rfft(b, n=n), n=n)[..., :size]


def load_rooms(path: str, samplerate: int, size: int) -> np.ndarray:
    """
    (n_rooms, size): every .wav impulse response in `path`, mono, resampled
    to `samplerate`, cropped (with a 10% fade-out, so a long tail doesn't end
    in a click) or zero-padded to `size` samples, and normalized to unit L2
    norm, so convolving white noise with any room preserves its energy and
    the dry/wet mix is a mix of comparable levels.  (`NeuralReverb` peak-
    normalizes instead.)
    """
    import glob
    import pathlib
    from librosa import load, to_mono

    paths = sorted(glob.glob(str(pathlib.Path(path).joinpath('*.wav'))))
    if not paths:
        raise ValueError(f'no .wav impulse responses found in {path}')

    fade_size = size // 10
    fade = np.concatenate([np.ones(size - fade_size), np.linspace(1, 0, fade_size)])

    rooms = []
    for p in paths:
        audio, _ = load(p, sr=samplerate, mono=False)
        audio = to_mono(audio)
        if len(audio) > size:
            audio = audio[:size] * fade
        else:
            audio = np.pad(audio, (0, size - len(audio)))
        rooms.append(audio / (np.linalg.norm(audio) + 1e-8))

    print(f'loaded {len(rooms)} impulse responses from {path}')
    return np.stack(rooms).astype(np.float32)


def gamma_envelope_targets(events: jnp.ndarray, n_frames: int, directions: jnp.ndarray) -> jnp.ndarray:
    """
    A gamma-distribution-shaped envelope for each event vector, peak 1, over
    `n_frames` control points: t ** (k - 1) * exp(-t / theta), with shape k
    in [1, 4] and mean duration (k * theta) log-uniform-ish in [2, n_frames /
    4] frames, each a smooth (sigmoid) function of the event vector's
    projection onto one of two fixed random directions, so nearby event
    vectors get similar envelopes.

    events: (n, event_dim), uniform in [-1, 1]
    directions: (2, event_dim), unit norm
    returns: (n, n_frames), the *log* envelopes
    """
    # a projection of U(-1, 1) ** event_dim onto a unit direction has std
    # 1 / sqrt(3); scaled to std 1.5, the sigmoids cover most of their range
    z = (events @ directions.T) * np.sqrt(3.) * 1.5
    shape = 1. + 3. * jax.nn.sigmoid(z[:, :1])
    log_min, log_max = np.log(2.), np.log(n_frames / 4)
    mean_duration = jnp.exp(log_min + jax.nn.sigmoid(z[:, 1:]) * (log_max - log_min))
    theta = mean_duration / shape

    t = jnp.arange(n_frames)[None, :] + 1.
    log_env = (shape - 1) * jnp.log(t) - t / theta
    return log_env - log_env.max(axis=-1, keepdims=True)


def fit_gamma_envelope_head(trunk, head: eqx.nn.Linear, event_dim: int, key, n_fit: int = 4096):
    """
    Initialize the envelope head (only its weights; the parameterization,
    softplus(head(trunk(event))), is unchanged and stays free) so that
    different event vectors produce different gamma-shaped envelopes (see
    `gamma_envelope_targets`): a ridge regression, over `n_fit` random event
    vectors, from the (initial) trunk's features to the inverse softplus of
    each event's target envelope.

    Log-gamma curves, (k - 1) log t - t / theta + c, are closed under linear
    combination, so the head's outputs for unseen event vectors (linear
    combinations of the features) are also roughly gamma-shaped.
    """
    k_dir, k_events = jax.random.split(key)
    directions = jax.random.normal(k_dir, (2, event_dim))
    directions = directions / jnp.linalg.norm(directions, axis=-1, keepdims=True)

    n_frames = head.out_features
    events = jax.random.uniform(k_events, (n_fit, event_dim), minval=-1., maxval=1.)
    log_env = gamma_envelope_targets(events, n_frames, directions)

    # the inverse of softplus, log(exp(y) - 1), computed from log(y); for
    # small y it's ~log(y).  Floored at -12 (softplus(-12) ~ 6e-6, ~-100 dB):
    # fast-decaying targets' log tails run to -100s, and unfloored, those
    # (silent) tails dominate the squared error at the expense of the peaks
    y = jnp.exp(log_env)
    targets = jnp.where(log_env < -10., log_env, jnp.log(jnp.expm1(jnp.maximum(y, 1e-12))))
    targets = jnp.maximum(targets, -12.)

    features = jax.vmap(trunk)(events)
    features = jnp.concatenate([features, jnp.ones((n_fit, 1))], axis=-1)
    gram = features.T @ features
    ridge = 1e-3 * jnp.trace(gram) / gram.shape[0]
    solution = jnp.linalg.solve(gram + ridge * jnp.eye(gram.shape[0]), features.T @ targets)

    head = eqx.tree_at(lambda h: h.weight, head, solution[:-1].T)
    return eqx.tree_at(lambda h: h.bias, head, solution[-1])


class AtomGenerator(eqx.Module):
    """
    `--generator atoms`: a sparse, linear combination of a learned
    dictionary of raw-sample atoms (initialized as white noise with gamma-
    distribution envelopes); only the `n_active_atoms` largest weights (by
    magnitude) are kept.
    """
    to_atom_weights: eqx.nn.MLP
    dictionary: jnp.ndarray
    n_active_atoms: int = eqx.field(static=True)

    def __init__(self, event_dim: int, n_atoms: int, atom_size: int, n_active_atoms: int, key):
        k_mlp, k_dict = jax.random.split(key)
        self.to_atom_weights = eqx.nn.MLP(event_dim, n_atoms, width_size=256, depth=2, key=k_mlp)
        self.dictionary = gamma_noise_dictionary(k_dict, n_atoms, atom_size)
        self.n_active_atoms = n_active_atoms

    @property
    def size(self) -> int:
        return self.dictionary.shape[-1]

    def prepare(self):
        """Nothing shared between events to precompute."""
        return None

    def atom_weights(self, event: jnp.ndarray) -> jnp.ndarray:
        """
        event: (event_dim,)
        returns: (n_atoms,), with only `n_active_atoms` non-zero
        """
        return sparsify_by_magnitude(self.to_atom_weights(event), self.n_active_atoms)

    def __call__(self, event: jnp.ndarray, key=None, context=None) -> jnp.ndarray:
        return self.atom_weights(event) @ self.dictionary


# the damped harmonic oscillators' time step, per sample: songsplat's
# `torch.linspace(0, 10, n_samples)` for its 2 ** 15-sample events.  It's
# fixed, rather than tied to the segment length, so the oscillators'
# frequencies and decay rates (and the init ranges below, calibrated to it)
# mean the same thing whatever --n-samples is.  One time unit is ~3277
# samples, ~0.15s at 22050Hz; the Nyquist frequency is omega = pi / DHO_DT,
# ~10294, i.e., tension ~10 ** 8.
DHO_DT = 10. / 2 ** 15


def damped_harmonic_oscillator(
        time: jnp.ndarray,
        mass: jnp.ndarray,
        damping: jnp.ndarray,
        tension: jnp.ndarray,
        initial_displacement: jnp.ndarray) -> jnp.ndarray:
    """
    `modules.transfer.damped_harmonic_oscillator` (with zero initial
    velocity): the closed-form, underdamped displacement of a mass on a
    spring, released from `initial_displacement`.  All arguments broadcast.
    """
    x = damping / (2 * mass)
    omega = jnp.sqrt(jnp.clip(tension - x ** 2, 1e-12, None))
    phi = jnp.arctan2(x * initial_displacement, initial_displacement * omega)
    a = initial_displacement / jnp.cos(phi)
    return a * jnp.exp(-x * time) * jnp.cos(omega * time - phi)


class DampedHarmonicOscillatorBlock(eqx.Module):
    """
    songsplat's `DampedHarmonicOscillatorBlock` (with expressivity 1):
    `n_resonances` resonances, each the sum of `n_oscillators` damped
    harmonic oscillators, each soft-clipped (tanh of the oscillator times a
    learned amplitude).  Optionally, each oscillator's (log10) tension is
    modulated, over time, by another signal per resonance, scaled by
    per-oscillator `influence`.
    """
    mass: jnp.ndarray
    damping: jnp.ndarray
    tension: jnp.ndarray
    initial_displacement: jnp.ndarray
    amplitudes: jnp.ndarray

    def __init__(self, n_oscillators: int, n_resonances: int, key):
        shape = (n_oscillators, n_resonances)
        k_mass, k_damping, k_tension, k_disp, k_amp = jax.random.split(key, 5)
        self.mass = jax.random.uniform(k_mass, shape, minval=-2., maxval=2.)
        # songsplat initializes damping in U(0.5, 1.5); measured on the
        # mixed resonances (whose tails follow their slowest oscillators),
        # that's a T60 of only 0.10-0.16s, short for a resonance as long as
        # the whole segment.  U(-3, 1.5) spreads T60 over ~0.3-1.6s (10th-90th
        # percentile, median ~0.75s); U(-5, 1.5) overshoots, with a quarter of
        # them ringing past a 6s segment
        self.damping = jax.random.uniform(k_damping, shape, minval=-3., maxval=1.5)
        # songsplat: U(4, 9); capped at 8 here, as tensions above ~10 ** 8
        # alias (see DHO_DT)
        self.tension = jax.random.uniform(k_tension, shape, minval=4., maxval=8.)
        self.initial_displacement = jax.random.uniform(k_disp, shape, minval=-1., maxval=2.)
        self.amplitudes = jax.random.uniform(k_amp, shape, minval=-1., maxval=1.)

    def __call__(
            self,
            time: jnp.ndarray,
            modulation: Optional[jnp.ndarray] = None,
            influence: Optional[jnp.ndarray] = None) -> jnp.ndarray:
        """
        time: (n_samples,)
        modulation: optional (n_resonances, n_samples)
        influence: optional (n_oscillators, n_resonances)
        returns: (n_resonances, n_samples)

        (Or, with every parameter sliced to a single resonance, i.e.,
        (n_oscillators,), and modulation (n_samples,): (n_samples,).)
        """
        log_tension = self.tension[..., None]
        if modulation is not None:
            log_tension = log_tension + modulation[None] * influence[..., None]

        x = damped_harmonic_oscillator(
            time=time,
            mass=jax.nn.sigmoid(self.mass[..., None]) * 2,
            damping=jax.nn.sigmoid(self.damping[..., None]) * 30,
            tension=10 ** log_tension,
            initial_displacement=self.initial_displacement[..., None])
        x = jnp.tanh(x * self.amplitudes[..., None])
        return x.sum(axis=0)


class DampedHarmonicOscillatorResonances(eqx.Module):
    """
    songsplat's `DampedHarmonicOscillatorResonances`: a stack of
    `DampedHarmonicOscillatorBlock`s, each block's tension modulated by the
    previous block's output, and the blocks' outputs mixed (softmax over
    blocks, shared by all resonances).  songsplat computes the third block
    with the second block's weights (`self.dho2` twice, leaving `self.dho3`
    unused), which looks unintended; here each block has its own.

    The resonances are learned, but they don't depend on the event: each
    event chooses a mixture of them.  Each resonance is normalized to unit L2
    norm, so the mixture weights, not the resonances' (very different)
    lengths, decide which dominate.
    """
    blocks: list
    influences: list
    mix: jnp.ndarray
    n_samples: int = eqx.field(static=True)

    def __init__(self, n_samples: int, n_resonances: int, n_oscillators: int, n_layers: int, key):
        keys = jax.random.split(key, 2 * n_layers + 1)
        self.n_samples = n_samples
        self.blocks = [
            DampedHarmonicOscillatorBlock(n_oscillators, n_resonances, k) for k in keys[:n_layers]]
        self.influences = [
            jax.random.uniform(k, (n_oscillators, n_resonances), minval=-0.01, maxval=0.011)
            for k in keys[n_layers:2 * n_layers - 1]]
        self.mix = jax.random.uniform(keys[-1], (n_layers,), minval=-1., maxval=1.)

    def __call__(self, chunk_size: int = 16) -> jnp.ndarray:
        """
        returns: (n_resonances, n_samples)

        Each resonance's stack depends only on its own oscillators (block
        k + 1's modulation is block k's output for the same resonance), so
        resonances are computed `chunk_size` at a time, each chunk
        checkpointed: materializing every oscillator of every resonance at
        once, at full length, costs ~4GB in the backward pass.
        """
        time = jnp.arange(self.n_samples) * DHO_DT
        mix = jax.nn.softmax(self.mix)

        @jax.checkpoint
        def one_resonance(params):
            blocks, influences = params
            x = blocks[0](time)
            outputs = [x]
            for block, influence in zip(blocks[1:], influences):
                x = block(time, x, influence)
                outputs.append(x)
            return jnp.stack(outputs, axis=-1) @ mix

        # (n_oscillators, n_resonances) -> (n_resonances, n_oscillators),
        # so `lax.map` slices out one resonance at a time
        params, static = eqx.partition((self.blocks, self.influences), eqx.is_array)
        params = jax.tree_util.tree_map(lambda a: jnp.moveaxis(a, 1, 0), params)
        x = jax.lax.map(
            lambda p: one_resonance(eqx.combine(p, static)), params, batch_size=chunk_size)
        return x / (jnp.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


class ResonanceGenerator(eqx.Module):
    """
    `--generator resonance` (the default), after songsplat's
    `EventGenerator`, the resonance model in `iterativedecomposition.py` and
    `modules/reverb.NeuralReverb`.  A shared MLP trunk turns the event vector
    into:

        1. a low-frequency envelope (`envelope_frames` positive control
           points, linearly upsampled to `envelope_size` samples), which
           multiplies fresh uniform noise: the energy injected.  By default,
           it's initialized so that different event vectors start with
           different gamma-shaped envelopes (`--envelope-init`),
        2. a resonance as long as the whole segment: a (dense, linear)
           mixture of a learned bank of stacked damped harmonic oscillator
           resonances (`DampedHarmonicOscillatorResonances`), normalized to
           unit L2 norm, with which the noise burst is convolved,
        3. a dry/filtered mix (softmax over 2) between the noise burst and the
           noise burst convolved with the resonance,
        4. a room choice (softmax over the fixed impulse responses, so a
           convex combination of rooms) and a dry/wet mix (softmax over 2)
           between the signal from 3 and that signal convolved with the room.

    The rooms are fixed (never trained); everything else, including the
    resonance bank, is learned.  Events are `n_samples` long.
    """
    trunk: eqx.nn.MLP
    to_envelope: eqx.nn.Linear
    to_resonance: eqx.nn.Linear
    to_noise_mix: eqx.nn.Linear
    to_room: eqx.nn.Linear
    to_room_mix: eqx.nn.Linear
    resonances: DampedHarmonicOscillatorResonances
    rooms: jnp.ndarray

    n_samples: int = eqx.field(static=True)
    envelope_size: int = eqx.field(static=True)

    def __init__(
            self,
            event_dim: int,
            n_samples: int,
            envelope_frames: int,
            envelope_size: int,
            n_resonances: int,
            n_oscillators: int,
            n_dho_layers: int,
            rooms: np.ndarray,
            key,
            width: int = 256,
            envelope_init: str = 'gamma'):
        """
        rooms: (n_rooms, n_samples)
        envelope_init: 'gamma' initializes the envelope head so that
            different event vectors start with different gamma-shaped
            envelopes (see `fit_gamma_envelope_head`); 'random' leaves equinox's
            default init (near-flat envelopes)
        """
        keys = jax.random.split(key, 8)
        self.n_samples = n_samples
        self.envelope_size = envelope_size

        self.trunk = eqx.nn.MLP(
            event_dim, width, width_size=width, depth=2, final_activation=jax.nn.leaky_relu, key=keys[0])
        self.to_envelope = eqx.nn.Linear(width, envelope_frames, key=keys[1])
        if envelope_init == 'gamma':
            self.to_envelope = fit_gamma_envelope_head(self.trunk, self.to_envelope, event_dim, keys[7])
        self.to_resonance = eqx.nn.Linear(width, n_resonances, key=keys[2])
        self.to_noise_mix = eqx.nn.Linear(width, 2, key=keys[3])
        self.to_room = eqx.nn.Linear(width, rooms.shape[0], key=keys[4])
        self.to_room_mix = eqx.nn.Linear(width, 2, key=keys[5])
        self.resonances = DampedHarmonicOscillatorResonances(
            n_samples, n_resonances, n_oscillators, n_dho_layers, keys[6])
        self.rooms = jnp.asarray(rooms)

    @property
    def size(self) -> int:
        return self.n_samples

    def prepare(self) -> jnp.ndarray:
        """
        The resonance bank, (n_resonances, n_samples), shared by every event;
        computed once per batch, rather than once per event.
        """
        return self.resonances()

    def parameters(self, event: jnp.ndarray) -> dict:
        """
        The event's interpretable parameters (all but the noise itself).
        """
        h = self.trunk(event)
        control = jax.nn.softplus(self.to_envelope(h))
        return dict(
            envelope=jax.image.resize(control, (self.envelope_size,), method='linear'),
            resonance_weights=self.to_resonance(h),
            noise_mix=jax.nn.softmax(self.to_noise_mix(h)),
            room=jax.nn.softmax(self.to_room(h)),
            room_mix=jax.nn.softmax(self.to_room_mix(h)))

    def __call__(self, event: jnp.ndarray, key, context: jnp.ndarray) -> jnp.ndarray:
        """
        context: the resonance bank, from `prepare`
        """
        p = self.parameters(event)

        # 1. the energy injected: enveloped uniform noise
        noise = jax.random.uniform(key, (self.envelope_size,), minval=-1., maxval=1.)
        burst = jnp.pad(noise * p['envelope'], (0, self.n_samples - self.envelope_size))

        # 2, 3. the resonance (unit norm, so filtering white noise keeps its
        # energy, roughly), mixed with the unfiltered burst
        resonance = p['resonance_weights'] @ context
        resonance = resonance / (jnp.linalg.norm(resonance) + 1e-8)
        filtered = fft_convolve(burst, resonance, self.n_samples)
        dry = p['noise_mix'][0] * burst + p['noise_mix'][1] * filtered

        # 4. the room: a convex combination of the fixed impulse responses,
        # renormalized, since the rooms are largely uncorrelated, so a spread-
        # out combination (as at initialization, ~uniform over the rooms)
        # cancels most of their energy, and the wet signal would be far
        # quieter than the dry; then mixed with the dry signal
        room = p['room'] @ jax.lax.stop_gradient(self.rooms)
        room = room / (jnp.linalg.norm(room) + 1e-8)
        wet = fft_convolve(dry, room, self.n_samples)
        return p['room_mix'][0] * dry + p['room_mix'][1] * wet


def sparse_control(x: jnp.ndarray, n_to_keep: int) -> jnp.ndarray:
    """
    `parallel.py`'s `ControlSignalCreator`, followed by its hard `sparsify`:
    rectify, subtract the mean, rectify again, then keep only the
    `n_to_keep` largest elements (of the whole plane), zeroing the rest.
    Gradients reach only the kept elements.
    """
    x = jnp.abs(x)
    x = jax.nn.relu(x - x.mean())
    flat = x.reshape(-1)
    _, indices = jax.lax.top_k(flat, n_to_keep)
    return jnp.zeros_like(flat).at[indices].set(flat[indices]).reshape(x.shape)


def linear_recurrence(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """
    h[n] = a[n] * h[n - 1] + b[n], h[-1] = 0, along the last axis, as a
    parallel (associative) scan; a and b may be complex.  The combine only
    multiplies by a's (|a| <= 1 here), never divides, so -- unlike
    `parallel.py`'s cumprod/cumsum trick -- both passes stay finite for any
    damping.  (`leaky_integrator` is the real special case b = a * forces.)
    """
    def combine(left, right):
        a1, b1 = left
        a2, b2 = right
        return a1 * a2, a2 * b1 + b2

    _, h = jax.lax.associative_scan(combine, (a, b), axis=-1)
    return h


def poly_blep(t: jnp.ndarray, dt: jnp.ndarray) -> jnp.ndarray:
    """the polyBLEP correction for a unit step at phase 0, for phase t in [0, 1) advancing dt per sample"""
    a = t / dt
    b = (t - 1) / dt
    return jnp.where(t < dt, 2 * a - a * a - 1, jnp.where(t > 1 - dt, b * b + 2 * b + 1, 0.))


def sawtooth(cycles_per_sample: jnp.ndarray, n_samples: int) -> jnp.ndarray:
    """
    A polyBLEP-antialiased sawtooth in [-1, 1], one per row of a constant
    frequency.

    cycles_per_sample: (n,), clipped to [1e-5, 0.5]
    returns: (n, n_samples)

    The phase, frac(i * f), isn't a float32 running sum (over 2 ** 17
    samples, that loses most of its fractional digits), but is computed
    directly, splitting i = 1024 * j + k: frac(j * frac(1024 f) + k * f),
    where 1024 f is exact, and j * frac(1024 f) and k * f both stay below
    ~512, so the phase error is ~1e-5 cycles.  The gradient with respect
    to f is still i (frac's derivative is 1).
    """
    f = jnp.clip(cycles_per_sample, 1e-5, 0.5)[:, None]
    i = jnp.arange(n_samples)
    j, k = (i // 1024).astype(f.dtype), (i % 1024).astype(f.dtype)
    frac = lambda x: x - jnp.floor(x)
    t = frac(j * frac(1024 * f) + k * f)
    return 2 * t - 1 - poly_blep(t, f)


# how each node's (routed) forces become its audio-rate drive, under the
# sample-rate integrator (see ParallelGenerator.excitation)
EXCITATIONS = ('impulse', 'noise', 'bow')

# overflow guard for ParallelGenerator's (log10) tension: the base exponent
# and the bow's are capped (ParallelLayerHeads), but the modulations added to the base
# -- the tension modulation and, above all, the previous layer's output,
# routed (FM: up to |output_gain| times a router column's abs sum, neither
# bounded) -- are not, and float32 `10 ** x` overflows at x ~ 38.5.  The
# frequency is clipped below Nyquist *after* the exponential, so the
# forward pass still looks fine, but the gradient through the overflow is
# NaN.  So the total is capped by soft_ceiling first, MARGIN decades above
# the tension whose frequency is clipped (~9.2 at PARALLEL_DT, so ~12.2):
# above that it sounds the same anyway.  SHARPNESS: the cap lowers the
# exponent by log(1 + e ** (-SHARPNESS * decades below the ceiling)) /
# SHARPNESS: ~1e-11 decades 3 below (exactly 0 in float32), ~0.09 at the
# ceiling; above it, the gradient fades by e ** -SHARPNESS per decade
TENSION_CEILING_MARGIN = 3.
TENSION_CEILING_SHARPNESS = 8.
PARALLEL_LOG_TENSION_CEILING = 2 * np.log10(0.95 * np.pi / PARALLEL_DT) + TENSION_CEILING_MARGIN


def soft_ceiling(x: jnp.ndarray, ceiling: float, sharpness: float = TENSION_CEILING_SHARPNESS) -> jnp.ndarray:
    """
    a smooth min(x, ceiling): x well below (exactly, in floating point), ->
    ceiling above, with a gradient that fades (as sigmoid(sharpness *
    (ceiling - x))) rather than vanishing outright
    """
    return x - jax.nn.softplus(sharpness * (x - ceiling)) / sharpness


# `parallel.py`'s: the longest decay is this fraction of (1 - base_resonance)
# below 1
MIN_DAMPING_LOSS = 2e-4


def log_space_damping(x: jnp.ndarray, base_resonance: float) -> jnp.ndarray:
    """
    `parallel.py`'s `compute_damping`, with its LOG_SPACE_DAMPING: unbounded
    x -> the per-control-frame decay multiplier, increasing in x, from
    base_resonance to 1 - (1 - base_resonance) * MIN_DAMPING_LOSS.  The
    sigmoid interpolates log(1 - damping), the (log) fraction of amplitude
    lost per frame, rather than damping itself, so long decays aren't all
    squeezed into its upper tail: 0.95, 0.99 and 0.999 are at x ~ -0.6, 0.15
    and 1.4, rather than 2.9, 4.6 and 7.1.
    """
    return 1 - (1 - base_resonance) * jnp.exp(jax.nn.sigmoid(x) * np.log(MIN_DAMPING_LOSS))


# as `parallel.py`'s TENSION_EXPONENT_RANGE: where each node's log10 tension
# starts
PARALLEL_INIT_TENSION = (4., 9.)
# as `parallel.py`'s FM_LAYER_GAIN: how much higher ParallelGenerator's gains
# start in every layer but the last, which are heard only as FM on the next.
# For the same peak FM at init, ~0.25 (log10 tension): it needs 15, but the
# forces here start larger, and at 15 the loudest nodes' FM starts near 1,
# saturated
PARALLEL_FM_LAYER_GAIN = 3.


class ParallelLayerHeads(eqx.Module):
    """
    One layer's `InstrumentHyperNetwork`, from `parallel.py`: everything that
    defines a layer of `n_nodes` routed, modified damped harmonic
    oscillators, from the generator's shared (trunk) features.  As there:

      - mass starts at U(0, 1), and isn't scaled down (`mass_coeff`, 1).
        Starting near 0, times 0.01, (1 / 2 mass) ** 2 was larger than the
        tension on 77% of nodes, and so set their pitch, and the modulations
        and FM hardly moved it
      - log10 tension is the head's own output, starting at
        U(*PARALLEL_INIT_TENSION), and bounded only by the soft ceiling
      - gains start at U(0.5, 1.5), times `gain_scale`.  Not near 0: the drive
        is divided by the mass, so that would leave the FM, and the gradient
        to the layers it comes from, close to nothing
    """
    to_mass: eqx.nn.Linear
    to_tension: eqx.nn.Linear
    to_damping: eqx.nn.Linear
    to_gain: eqx.nn.Linear
    to_output_gain: eqx.nn.Linear
    to_filters: eqx.nn.Linear
    to_filters_mix: eqx.nn.Linear
    to_force_router: eqx.nn.Linear
    to_tension_router: eqx.nn.Linear
    to_excitation_mix: eqx.nn.Linear
    to_bow_tension: eqx.nn.Linear

    n_nodes: int = eqx.field(static=True)
    n_filter_taps: int = eqx.field(static=True)

    def __init__(self, width: int, n_nodes: int, n_filter_taps: int, key, gain_scale: float = 1.):
        keys = jax.random.split(key, 11)
        mass_key, tension_key, gain_key = jax.random.split(jax.random.fold_in(key, 3), 3)
        self.n_nodes = n_nodes
        self.n_filter_taps = n_filter_taps

        def head(k, size, weight_scale=1., bias=None):
            layer = eqx.nn.Linear(width, size, key=k)
            layer = eqx.tree_at(lambda l: l.weight, layer, layer.weight * weight_scale)
            if bias is not None:
                layer = eqx.tree_at(lambda l: l.bias, layer, jnp.asarray(bias, dtype=jnp.float32))
            return layer

        eye = jnp.eye(n_nodes).reshape(-1)
        self.to_mass = head(keys[0], n_nodes, bias=jax.random.uniform(mass_key, (n_nodes,), minval=-1., maxval=1.))
        # each node starts at its own pitch, which the event vector then moves
        lo, hi = PARALLEL_INIT_TENSION
        self.to_tension = head(
            keys[1], n_nodes, weight_scale=4.,
            bias=jax.random.uniform(tension_key, (n_nodes,), minval=lo, maxval=hi))
        # likewise, each node's own decay, from ~0.49 per control frame (60 dB
        # down in ~0.2 seconds), through ~0.90 (the median, ~1.5 seconds), to
        # ~0.995 (rings for the whole segment); see `log_space_damping`
        self.to_damping = head(
            keys[2], n_nodes, weight_scale=4.,
            bias=jax.random.uniform(keys[10], (n_nodes,), minval=-2.5, maxval=0.5))
        self.to_gain = head(
            keys[3], n_nodes, bias=gain_scale * jax.random.uniform(gain_key, (n_nodes,), minval=0.5, maxval=1.5))
        # output gain starts at 1, not ~0 (+-0.03, either sign): for the last
        # layer that's immaterial (the event is unit-normed), but every
        # earlier layer reaches the output only as FM, through this gain
        self.to_output_gain = head(keys[4], 1, bias=jnp.ones(1))
        self.to_filters = head(keys[5], n_nodes * n_filter_taps)
        self.to_filters_mix = head(keys[6], n_nodes * 2)
        # as in `parallel.py`'s `Layer`: forces start (nearly) routed to their
        # own nodes, and so does the layer-to-layer tension (FM) routing
        self.to_force_router = head(keys[7], n_nodes * n_nodes, weight_scale=0.1, bias=eye)
        self.to_tension_router = head(keys[8], n_nodes * n_nodes, weight_scale=0.1, bias=eye)

        # the sample-rate integrator's excitation (unused by the control-rate
        # one).  Keys folded in from `key`, rather than split along with the
        # rest, so the heads above initialize exactly as they did before.
        # Each node's drive is a mix of EXCITATIONS, starting even
        self.to_excitation_mix = head(jax.random.fold_in(key, 1), n_nodes * len(EXCITATIONS), bias=jnp.zeros(n_nodes * len(EXCITATIONS)))
        # and the bow's frequency, as a log10 tension like the nodes', each node's bow starting at its own node's tension
        # (same bias), so a bowed node starts out driven at its own pitch
        self.to_bow_tension = head(
            jax.random.fold_in(key, 2), n_nodes, weight_scale=4., bias=self.to_tension.bias)

    def __call__(self, h: jnp.ndarray, base_resonance: float) -> dict:
        n = self.n_nodes
        return dict(
            mass=1e-5 + jnp.abs(self.to_mass(h)),
            log_tension=soft_ceiling(self.to_tension(h), PARALLEL_LOG_TENSION_CEILING),
            damping=log_space_damping(self.to_damping(h), base_resonance),
            gain=self.to_gain(h),
            output_gain=self.to_output_gain(h)[0],
            filter_taps=self.to_filters(h).reshape(n, self.n_filter_taps),
            filters_mix=self.to_filters_mix(h).reshape(n, 2),
            force_router=self.to_force_router(h).reshape(n, n),
            tension_router=self.to_tension_router(h).reshape(n, n),
            excitation_mix=jax.nn.softmax(self.to_excitation_mix(h).reshape(n, len(EXCITATIONS)), axis=-1),
            bow_log_tension=soft_ceiling(self.to_bow_tension(h), PARALLEL_LOG_TENSION_CEILING))


class ParallelGenerator(eqx.Module):
    """
    `--generator parallel`: `parallel.py`'s whole generation pipeline
    (`InstrumentAutoencoder`'s decoder), driven by a single event vector.
    A shared MLP trunk turns the event vector into:

        1. sparse control signals, (n_nodes, control_frames) each, for the
           first `control_frames` frames (of `control_rate` samples) of the
           event: forces, and tension and damping modulations, each hard-
           sparsified to its `n_to_keep` largest elements
           (`sparse_control`),
        2. for each of `n_layers` layers of `n_nodes` oscillators, the
           layer's definition (`ParallelLayerHeads`): mass, tension, damping,
           gains, low-pass filters, force and tension routing, and (for the
           sample-rate integrator) each node's excitation: a mix of impulse,
           noise and bow, and the bow's frequency,
        3. a room choice and a dry/wet mix, as in `ResonanceGenerator`.

    Each layer (`parallel.py`'s `execute_parallel_layer`): the forces are
    routed to the nodes.  Its tension is modulated, in log10 space, by the
    tension modulation, and by the previous layer's output, routed (FM).
    Then, by `integrator`:

      - 'sample_rate' (`parallel.py --integrator sample_rate`): each node is
        a resonator, a complex one-pole filter run per sample as a parallel
        scan (`linear_recurrence`), decaying by the node's damping plus the
        damping modulation (per control frame, spread evenly over its
        samples) and rotating at its (modulated, per-sample) frequency.  It's
        driven by an audio-rate excitation built from the forces (see
        `excitation`): a strike at the start of each frame, white noise
        under the forces (blown), or a sawtooth at the node's bow frequency
        under the forces (bowed/scraped), mixed per node.  The resonator
        hears the drive's content near its own frequency, so a bow's
        harmonics excite whichever nodes they land near.
      - 'control_rate' (the original): the forces, divided by mass, are
        accumulated by a leaky integrator at the control rate
        (`leaky_integrator`), upsampled to samples, and that energy envelope
        scales a damped harmonic oscillator's carrier (in place of its
        exponential decay).  Anything in the drive faster than the control
        rate is lost, so the excitation heads go unused.

    With impulses only, the two agree: a strike is a decaying sinusoid, at
    amplitude force / mass, with the same frequency and decay.  Each node is
    then mixed with itself through its own short low-pass filter,
    soft-clipped with a gain, and scaled by the layer's output gain.  The
    last layer's nodes are summed, then the room is applied.  Events are
    `n_samples` long.

    Departures from `parallel.py`: the excitation mix and bow frequency are
    per node, rather than per instrument; the room mixture and dry/wet mix are softmaxes
    (as in `ResonanceGenerator`), rather than relu'd and unconstrained.
    """
    trunk: eqx.nn.MLP
    to_forces: eqx.nn.Linear
    to_tension_mod: eqx.nn.Linear
    to_damp_mod: eqx.nn.Linear
    layers: list
    to_room: eqx.nn.Linear
    to_room_mix: eqx.nn.Linear
    rooms: jnp.ndarray

    n_samples: int = eqx.field(static=True)
    n_nodes: int = eqx.field(static=True)
    control_rate: int = eqx.field(static=True)
    control_frames: int = eqx.field(static=True)
    n_forces: int = eqx.field(static=True)
    n_modulations: int = eqx.field(static=True)
    tension_mod_scale: float = eqx.field(static=True)
    damp_mod_scale: float = eqx.field(static=True)
    filter_size: int = eqx.field(static=True)
    mass_coeff: float = eqx.field(static=True)
    base_resonance: float = eqx.field(static=True)
    integrator: str = eqx.field(static=True)

    def __init__(
            self,
            event_dim: int,
            n_samples: int,
            rooms: np.ndarray,
            key,
            n_nodes: int = 16,
            n_layers: int = 2,
            control_rate: int = 512,
            control_frames: int = 16,
            n_forces: int = 8,
            n_modulations: int = 4,
            tension_mod_scale: float = 0.1,
            damp_mod_scale: float = -0.3,
            filter_size: int = 256,
            n_filter_taps: int = 64,
            mass_coeff: float = 1.,
            base_resonance: float = 0.02,
            width: int = 256,
            integrator: str = 'sample_rate'):
        """
        rooms: (n_rooms, n_samples)
        control_frames: the control signals span the event's first
            `control_frames * control_rate` samples (by default 8192, like
            `ResonanceGenerator`'s noise burst); the oscillators ring on for
            the rest of the event
        n_forces, n_modulations: how many nonzero elements the force and
            the (each of the) tension/damping modulation planes keep
        tension_mod_scale: the tension modulation's scale, in log10 units
        damp_mod_scale: the damping modulation's scale, added to each node's
            per-frame decay multiplier.  Negative, as `parallel.py`'s
            DAMP_MOD_SCALE: `sparse_control` is non-negative, so the
            modulation can only shorten decays, muting a ringing node.  A
            positive scale could only lengthen them, and would run into the
            multiplier's ceiling of 1
        integrator: 'sample_rate' or 'control_rate' (see the class docstring)
        """
        if n_samples % control_rate != 0:
            raise ValueError('n_samples must be divisible by control_rate')
        if integrator not in ('sample_rate', 'control_rate'):
            raise ValueError(f'unknown integrator {integrator}')
        self.integrator = integrator
        keys = jax.random.split(key, 6 + n_layers)
        self.n_samples = n_samples
        self.n_nodes = n_nodes
        self.control_rate = control_rate
        self.control_frames = control_frames
        self.n_forces = n_forces
        self.n_modulations = n_modulations
        self.tension_mod_scale = tension_mod_scale
        self.damp_mod_scale = damp_mod_scale
        self.filter_size = filter_size
        self.mass_coeff = mass_coeff
        self.base_resonance = base_resonance

        control_size = n_nodes * control_frames
        self.trunk = eqx.nn.MLP(
            event_dim, width, width_size=width, depth=2, final_activation=jax.nn.leaky_relu, key=keys[0])
        self.to_forces = eqx.nn.Linear(width, control_size, key=keys[1])
        self.to_tension_mod = eqx.nn.Linear(width, control_size, key=keys[2])
        self.to_damp_mod = eqx.nn.Linear(width, control_size, key=keys[3])
        self.layers = [
            ParallelLayerHeads(
                width, n_nodes, n_filter_taps, keys[6 + i],
                gain_scale=1. if i == n_layers - 1 else PARALLEL_FM_LAYER_GAIN)
            for i in range(n_layers)]
        self.to_room = eqx.nn.Linear(width, rooms.shape[0], key=keys[4])
        self.to_room_mix = eqx.nn.Linear(width, 2, key=keys[5])
        self.rooms = jnp.asarray(rooms)

    @property
    def size(self) -> int:
        return self.n_samples

    @property
    def n_frames(self) -> int:
        return self.n_samples // self.control_rate

    def prepare(self):
        return None

    def parameters(self, event: jnp.ndarray) -> dict:
        """
        The event's control signals, at the control rate and zero past the
        first `control_frames`, (n_nodes, n_frames) each; each layer's
        definition; and the room and dry/wet mix.
        """
        h = self.trunk(event)
        shape = (self.n_nodes, self.control_frames)
        pad = ((0, 0), (0, self.n_frames - self.control_frames))

        def control(head, n_to_keep, scale=1.):
            return jnp.pad(sparse_control(head(h).reshape(shape), n_to_keep) * scale, pad)

        return dict(
            forces=control(self.to_forces, self.n_forces),
            tension_mod=control(self.to_tension_mod, self.n_modulations, self.tension_mod_scale),
            damp_mod=control(self.to_damp_mod, self.n_modulations, self.damp_mod_scale),
            layers=[layer(h, self.base_resonance) for layer in self.layers],
            room=jax.nn.softmax(self.to_room(h)),
            room_mix=jax.nn.softmax(self.to_room_mix(h)))

    def upsample(self, x: jnp.ndarray) -> jnp.ndarray:
        """(n_nodes, n_frames) -> (n_nodes, n_samples), linearly"""
        return jax.image.resize(x, (x.shape[0], self.n_samples), method='linear')

    def excitation(self, p: dict, forces: jnp.ndarray, key) -> jnp.ndarray:
        """
        Each node's audio-rate drive, from its (routed) control-rate forces:
        a per-node mix (`p['excitation_mix']`, a softmax over EXCITATIONS) of
          - impulse: each frame's force as a single sample at the start of
            the frame (struck/plucked)
          - noise: white noise under the forces, linearly interpolated
            (blown, with the forces as breath pressure)
          - bow: a sawtooth at the node's bow frequency under the forces
            (bowed/scraped, the forces as bow pressure).  A forced sawtooth
            approximates real bowing, which self-oscillates through
            nonlinear feedback.
        Noise and bow are scaled so a frame of either, at a constant force,
        carries the same energy as one strike of that force (unit variance
        over `control_rate` samples, times 1 / sqrt(control_rate)), so the
        mix weighs like against like.

        p: the layer's definition
        forces: (n_nodes, n_frames), routed
        returns: (n_nodes, n_samples)
        """
        n = self.n_samples
        impulse = jnp.zeros((*forces.shape, self.control_rate)).at[..., 0].set(forces).reshape(self.n_nodes, n)

        envelope = self.upsample(forces) / np.sqrt(self.control_rate)
        noise = envelope * jax.random.uniform(key, envelope.shape, minval=-1., maxval=1.) * np.sqrt(3.)
        # the bow's frequency as the nodes' is: radians per (PARALLEL_DT)
        # time unit, sqrt(10 ** log_tension), to cycles per sample
        bow_cycles = 10. ** (p['bow_log_tension'] / 2) * PARALLEL_DT / (2 * np.pi)
        bow = envelope * sawtooth(bow_cycles, n) * np.sqrt(3.)

        mix = p['excitation_mix']
        return mix[:, :1] * impulse + mix[:, 1:2] * noise + mix[:, 2:] * bow

    def resonate(self, drive: jnp.ndarray, damping: jnp.ndarray, log_tension: jnp.ndarray, mass: jnp.ndarray):
        """
        The sample-rate integrator: z[n] = exp(-alpha[n] + i omega[n] dt)
        z[n - 1] + drive[n] / mass, read out the way
        `modified_damped_harmonic_oscillator` is, so a strike sounds the same.

        drive: (n_nodes, n_samples)
        damping: (n_nodes, n_frames), the per-control-frame decay factor
        log_tension: (n_nodes, 1) or (n_nodes, n_samples)
        mass: (n_nodes, 1)
        returns: (n_nodes, n_samples)
        """
        # the per-frame decay factor, spread evenly over the frame's samples
        alpha = self.upsample(-jnp.log(jnp.clip(damping, 1e-6, 1.)) / self.control_rate)

        # `modified_damped_harmonic_oscillator`'s frequency: radians per
        # PARALLEL_DT, clipped below Nyquist (and floored, since the
        # read-out divides by it)
        x = 1. / (2 * mass)
        omega = jnp.sqrt(jnp.abs(10. ** log_tension - x ** 2))
        omega = jnp.clip(omega, 1e-3, 0.95 * np.pi / PARALLEL_DT)

        a = jnp.exp(jax.lax.complex(-alpha, jnp.broadcast_to(omega * PARALLEL_DT, alpha.shape)))
        z = linear_recurrence(a, (drive / mass).astype(a.dtype))
        # energy * cos(theta - phi) / cos(phi), with tan(phi) = x / omega
        return z.real + (x / omega) * z.imag

    def layer(self, p: dict, forces, tension_mod, damp_mod, previous, key) -> jnp.ndarray:
        """
        `parallel.py`'s `execute_parallel_layer`.

        p: the layer's definition, from `ParallelLayerHeads`
        previous: the previous layer's output, (n_nodes, n_samples), or None
        key: for the noise excitation
        returns: (n_nodes, n_samples)
        """
        forces = p['force_router'].T @ forces
        damping = jnp.clip(p['damping'][:, None] + damp_mod, 0., 1.)
        mass = p['mass'][:, None] * self.mass_coeff

        # modulations accumulate in log10 space; the base tension's exponent
        # is capped, but the modulations aren't, so the total is capped
        # before anything exponentiates it (see TENSION_CEILING_MARGIN)
        log_tension = p['log_tension'][:, None] + self.upsample(tension_mod)
        if previous is not None:
            log_tension = log_tension + p['tension_router'].T @ previous
        log_tension = soft_ceiling(log_tension, PARALLEL_LOG_TENSION_CEILING)

        if self.integrator == 'sample_rate':
            z = self.resonate(self.excitation(p, forces, key), damping, log_tension, mass)
        else:
            energy = self.upsample(leaky_integrator(forces / mass, damping))
            # the (modified) damped harmonic oscillator: the energy envelope
            # replaces the decay
            z = modified_damped_harmonic_oscillator(energy, log_tension, mass)

        # each node's own low-pass filter (`parallel.py`'s `compute_filters`:
        # taps upsampled in the frequency domain, so nothing above their own
        # Nyquist), unit norm, and a dry/filtered mix
        filters = jnp.fft.irfft(jnp.fft.rfft(p['filter_taps'], axis=-1), n=self.filter_size, axis=-1)
        filters = filters / (jnp.linalg.norm(filters, axis=-1, keepdims=True) + 1e-8)
        filtered = fft_convolve(z, filters, self.n_samples)
        z = p['filters_mix'][:, :1] * z + p['filters_mix'][:, 1:] * filtered

        return jnp.tanh(z * p['gain'][:, None]) * p['output_gain']

    def __call__(self, event: jnp.ndarray, key=None, context=None) -> jnp.ndarray:
        p = self.parameters(event)
        if key is None:
            key = jax.random.key(0)
        keys = jax.random.split(key, len(p['layers']))

        out = None
        for layer, k in zip(p['layers'], keys):
            out = self.layer(layer, p['forces'], p['tension_mod'], p['damp_mod'], out, k)
        dry = out.sum(axis=0)

        # the room, as in `ResonanceGenerator`
        room = p['room'] @ jax.lax.stop_gradient(self.rooms)
        room = room / (jnp.linalg.norm(room) + 1e-8)
        wet = fft_convolve(dry, room, self.n_samples)
        return p['room_mix'][0] * dry + p['room_mix'][1] * wet

    def diagnostics(self, event: jnp.ndarray) -> dict:
        """
        Overflow warning signs for one event, from its parameters alone (no
        rendering, so cheap): bounds on what `layer` exponentiates, before
        the soft ceiling, since each layer's output is tanh-bounded by its
        output gain:
          - fm_bound: the largest possible FM term, |previous output_gain|
            times the largest abs column sum of the tension router
          - log10_tension_bound: the largest base exponent, plus the largest
            tension modulation, plus fm_bound
        and mass_min (the floor is 1e-5 * mass_coeff), damping_max,
        output_gain_max (what feeds the FM), and log10_bow_tension_max.
        All scalars; see DIAGNOSTIC_MINIMA for the ones where low is bad.
        """
        p = self.parameters(event)
        tension_mod = p['tension_mod'].max()
        fm, log_tension, previous_gain = [], [], None
        for layer in p['layers']:
            fm_bound = jnp.zeros(()) if previous_gain is None else \
                previous_gain * jnp.abs(layer['tension_router']).sum(axis=0).max()
            fm.append(fm_bound)
            log_tension.append(layer['log_tension'].max() + tension_mod + fm_bound)
            previous_gain = jnp.abs(layer['output_gain'])
        layers = p['layers']
        return dict(
            fm_bound=jnp.stack(fm).max(),
            log10_tension_bound=jnp.stack(log_tension).max(),
            mass_min=jnp.stack([l['mass'].min() for l in layers]).min() * self.mass_coeff,
            damping_max=jnp.stack([l['damping'].max() for l in layers]).max(),
            output_gain_max=jnp.stack([jnp.abs(l['output_gain']) for l in layers]).max(),
            log10_bow_tension_max=jnp.stack([l['bow_log_tension'].max() for l in layers]).max())


def gamma_envelope(
        params: jnp.ndarray,
        n_samples: int,
        shape_range: Tuple[float, float],
        duration_range: Tuple[float, float]) -> jnp.ndarray:
    """
    params: (2,) raw shape and mean duration
    returns: (n_samples,), a gamma-distribution-shaped envelope, peak 1:
        t ** (k - 1) * exp(-t / theta), with shape k in `shape_range` and
        mean duration k * theta log-scaled in `duration_range` samples
    """
    k_lo, k_hi = shape_range
    shape = k_lo + jax.nn.sigmoid(params[0]) * (k_hi - k_lo)
    log_lo, log_hi = np.log(duration_range[0]), np.log(duration_range[1])
    theta = jnp.exp(log_lo + jax.nn.sigmoid(params[1]) * (log_hi - log_lo)) / shape

    t = jnp.arange(n_samples) + 1.
    log_env = (shape - 1) * jnp.log(t) - t / theta
    return jnp.exp(log_env - log_env.max())


def apply_room(dry: jnp.ndarray, room_logits: jnp.ndarray, rooms: jnp.ndarray) -> jnp.ndarray:
    """
    As in `ResonanceGenerator`: a softmax over the fixed impulse responses
    (renormalized), convolved with `dry`, then a softmax dry/wet mix.

    dry: (n_samples,)
    room_logits: (n_rooms + 2,), the room mixture's logits, then the dry/wet
        mix's two
    rooms: (n_rooms, n_samples), never trained
    """
    room = jax.nn.softmax(room_logits[:-2]) @ jax.lax.stop_gradient(rooms)
    room = room / (jnp.linalg.norm(room) + 1e-8)
    wet = fft_convolve(dry, room, dry.shape[-1])
    room_mix = jax.nn.softmax(room_logits[-2:])
    return room_mix[0] * dry + room_mix[1] * wet


def hann_bump_basis(n_values: int, n_bins: int) -> np.ndarray:
    """
    (n_values, n_bins): `n_values` smooth, 50%-overlapping raised-cosine
    bumps evenly spaced across `n_bins` bins, normalized so that every bin's
    weights sum to one (a partition of unity, so a flat set of values
    upsamples to a flat curve, edges included).
    """
    width = n_bins / n_values
    centers = (np.arange(n_values) + 0.5) * width
    distance = (np.arange(n_bins)[None, :] + 0.5 - centers[:, None]) / width
    bumps = np.where(np.abs(distance) < 1, 0.5 + 0.5 * np.cos(np.pi * distance), 0.)
    return (bumps / bumps.sum(axis=0, keepdims=True)).astype(np.float32)


def straight_through_one_hot(logits: jnp.ndarray) -> jnp.ndarray:
    """
    The argmax of `logits`, one-hot, in the forward pass; the gradient of
    softmax(logits) in the backward pass.
    """
    p = jax.nn.softmax(logits)
    hard = jax.nn.one_hot(jnp.argmax(logits), logits.shape[-1], dtype=p.dtype)
    return hard + p - jax.lax.stop_gradient(p)


class MultiResolutionGenerator(eqx.Module):
    """
    `--generator multires`: an event made from one octave band (resolution),
    chosen by a router, as in a mixture of experts.  Events are `n_samples`
    long, which the caller sets to half the segment.

    The bands follow `fft_frequency_decompose`/`fft_frequency_recompose`:
    `n_levels` band sizes, n_samples / 2 ** (n_levels - 1), ..., n_samples.
    Every band spans the whole event, at its own sample rate.  The smallest
    band owns rfft bins [0, N // 2) and each larger band of size N owns the
    octave [N // 4, N // 2); the largest band also owns the Nyquist bin.  A
    band of size N is upsampled to n_samples by zero-padding its spectrum,
    so its bin i is the full-rate spectrum's bin i.  Each band therefore
    writes its coefficients straight into the event's (n_samples // 2 + 1)-
    bin spectrum, which is the same as `fft_frequency_recompose`.  The
    masked-out bins below the octave are never generated.

    1. The router (an MLP) maps the event vector to one logit per band.
    2. Each band's expert (an MLP) maps the event vector to its octave's
       complex coefficients and to the two parameters of a gamma-
       distribution envelope, t ** (k - 1) * exp(-t / theta), defined over
       the event's normalized time and peak-normalized.  The shape k is in
       `shape_range`, and the mean duration k * theta is log-scaled in
       `duration_range` samples.
    3. Each band's signal is the irfft of its coefficients times its
       envelope, normalized to unit norm.
    4. Routing is straight-through: the forward pass is the argmax band's
       signal alone.  The backward pass gives the router softmax(logits)'s
       gradient through the mixture sum_k p_k * signal_k.  Every expert is
       evaluated (n_levels irffts per event) so that every band's logit
       gets a gradient.  A routing scale on the single chosen signal would
       be cancelled when `render` normalizes the event to unit norm.  Only
       the chosen expert's coefficient and envelope heads get gradients.
    5. A room, as in `ResonanceGenerator`: a softmax over the fixed impulse
       responses (cropped to the event's length), renormalized, then a
       softmax dry/wet mix.  A separate head (an MLP of the event vector)
       chooses both.
    """
    router: eqx.nn.MLP
    experts: list
    to_room: eqx.nn.MLP
    rooms: jnp.ndarray

    n_samples: int = eqx.field(static=True)
    n_levels: int = eqx.field(static=True)
    bins: Tuple[Tuple[int, int], ...] = eqx.field(static=True)
    shape_range: Tuple[float, float] = eqx.field(static=True)
    duration_range: Tuple[float, float] = eqx.field(static=True)

    def __init__(
            self,
            event_dim: int,
            n_samples: int,
            n_levels: int,
            rooms: np.ndarray,
            key,
            width: int = 256,
            shape_range: Tuple[float, float] = (1., 4.),
            duration_range: Optional[Tuple[float, float]] = None):
        """
        n_samples: the event's length (half the segment)
        rooms: (n_rooms, n_samples)
        duration_range: the envelope's mean duration, in samples; by
            default 256 to n_samples
        """
        smallest = n_samples >> (n_levels - 1)
        if smallest << (n_levels - 1) != n_samples or smallest < 4:
            raise ValueError(
                f'the event length ({n_samples}) must be divisible by 2 ** (n_levels - 1) '
                f'= {2 ** (n_levels - 1)}, with a smallest band of at least 4 samples')

        self.n_samples = n_samples
        self.n_levels = n_levels
        self.shape_range = shape_range
        self.duration_range = duration_range or (256., float(n_samples))

        bins = []
        for level in range(n_levels):
            size = smallest << level
            lo = 0 if level == 0 else size // 4
            hi = size // 2 + (1 if level == n_levels - 1 else 0)
            bins.append((lo, hi))
        self.bins = tuple(bins)

        router_key, room_key, *expert_keys = jax.random.split(key, n_levels + 2)
        self.router = eqx.nn.MLP(event_dim, n_levels, width_size=width, depth=2, key=router_key)
        # the room mixture's logits, then the dry/wet mix's two
        self.to_room = eqx.nn.MLP(event_dim, rooms.shape[0] + 2, width_size=width, depth=2, key=room_key)
        self.rooms = jnp.asarray(rooms)
        # each expert: (real, imag) per owned bin, then the envelope's 2 params
        self.experts = [
            eqx.nn.MLP(event_dim, 2 * (hi - lo) + 2, width_size=width, depth=2, key=k)
            for (lo, hi), k in zip(self.bins, expert_keys)]

    @property
    def size(self) -> int:
        return self.n_samples

    @property
    def band_sizes(self) -> Tuple[int, ...]:
        return tuple((self.n_samples >> (self.n_levels - 1)) << level for level in range(self.n_levels))

    def prepare(self):
        """Nothing shared between events to precompute."""
        return None

    def route(self, event: jnp.ndarray) -> jnp.ndarray:
        """(n_levels,) router logits"""
        return self.router(event)

    def envelope(self, params: jnp.ndarray) -> jnp.ndarray:
        """(n_samples,), see `gamma_envelope`"""
        return gamma_envelope(params, self.n_samples, self.shape_range, self.duration_range)

    def band_signal(self, level: int, event: jnp.ndarray) -> jnp.ndarray:
        """
        The `level`th expert's event: its octave's coefficients, at full rate,
        under its envelope, at unit norm.  (n_samples,)
        """
        lo, hi = self.bins[level]
        out = self.experts[level](event)
        n_bins = hi - lo
        coeffs = out[:n_bins] + 1j * out[n_bins:2 * n_bins]
        spec = jnp.zeros(self.n_samples // 2 + 1, dtype=coeffs.dtype).at[lo:hi].set(coeffs)
        signal = jnp.fft.irfft(spec, n=self.n_samples, norm='ortho') * self.envelope(out[2 * n_bins:])
        return signal / (jnp.linalg.norm(signal) + 1e-8)

    def __call__(self, event: jnp.ndarray, key=None, context=None) -> jnp.ndarray:
        weights = straight_through_one_hot(self.route(event))
        signals = jnp.stack([self.band_signal(level, event) for level in range(self.n_levels)])
        dry = weights @ signals

        # the room (convolution is linear, so applying it to the straight-
        # through mixture is the same as applying it to each band's signal)
        return apply_room(dry, self.to_room(event), self.rooms)


class MultiResolutionFullGenerator(eqx.Module):
    """
    `--generator multires-full`: every event sounds in every one of
    `n_levels` octave bands (the same bands as `MultiResolutionGenerator`,
    with no router), and every band spends the same budget of `n` values,
    where n is the lowest band's coefficient count (its size // 2).  Going up
    an octave halves the frequency resolution and doubles the time
    resolution, i.e., a constant-Q tiling of the time/frequency plane:

        band 0 (lowest): 1 frame of n complex coefficients, exact, over the
            whole event (rfft bins [0, n), as in `MultiResolutionGenerator`)
        band k >= 1: 2 ** k frames (grains) of n / 2 ** k values each

    Band k >= 1 is overlap-added from 2 ** k grains, each 2 * hop long
    (hop = n_samples / 2 ** k) under a periodic Hann window (50% overlap, so
    the windows sum to one).  The band's octave is grain bins [n, 2 * n) in
    every band (the grain gets shorter exactly as the octave gets higher).
    Each grain's n / 2 ** k values are upsampled to those n bins with fixed,
    50%-overlapping Hann bumps (`hann_bump_basis`), each spanning 2 ** k
    grain bins.  The values are magnitudes (softplus) multiplying white
    noise's spectrum, so the band is noise filtered by a time-varying
    spectral envelope: the phase, which matters less and less as frequency
    goes up, is given up for time resolution.  Bands below `complex_levels`
    (just band 0, by default) instead generate complex values and use them
    as the grains' spectra directly, with no noise.

    Each band also has its own gamma envelope over the whole event (see
    `gamma_envelope`, which band 0 needs for any shape in time) and a gain
    logit; the band's signal is enveloped, normalized to unit norm and
    weighted by the softmax of the gain logits over bands, so the gains set
    the bands' relative levels, and the values only the shape within each
    band.  Then the bands are summed and a room applied (`apply_room`).

    Every band has its own expert, an MLP of the event vector producing its
    values (2 * n for complex bands, n otherwise), its 2 envelope parameters
    and its gain logit.
    """
    experts: list
    to_room: eqx.nn.MLP
    rooms: jnp.ndarray

    n_samples: int = eqx.field(static=True)
    n_levels: int = eqx.field(static=True)
    complex_levels: int = eqx.field(static=True)
    shape_range: Tuple[float, float] = eqx.field(static=True)
    duration_range: Tuple[float, float] = eqx.field(static=True)

    def __init__(
            self,
            event_dim: int,
            n_samples: int,
            n_levels: int,
            rooms: np.ndarray,
            key,
            complex_levels: int = 1,
            width: int = 256,
            shape_range: Tuple[float, float] = (1., 4.),
            duration_range: Optional[Tuple[float, float]] = None):
        """
        n_samples: the event's length (half the segment)
        rooms: (n_rooms, n_samples)
        complex_levels: how many of the lowest bands generate complex values
            (with their own phase), rather than magnitudes over noise; >= 1
        duration_range: the envelopes' mean duration, in samples; by
            default 256 to n_samples
        """
        smallest = n_samples >> (n_levels - 1)
        if smallest << (n_levels - 1) != n_samples:
            raise ValueError(
                f'the event length ({n_samples}) must be divisible by 2 ** (n_levels - 1) '
                f'= {2 ** (n_levels - 1)}')
        if (smallest // 2) % (2 ** (n_levels - 1)) != 0:
            raise ValueError(
                f"the lowest band's {smallest // 2} coefficients must be divisible by 2 ** (n_levels - 1) "
                f'= {2 ** (n_levels - 1)}, so the top band has at least one value per frame; '
                f'use fewer levels or a longer segment')
        if not 1 <= complex_levels <= n_levels:
            raise ValueError('complex_levels must be in [1, n_levels]')

        self.n_samples = n_samples
        self.n_levels = n_levels
        self.complex_levels = complex_levels
        self.shape_range = shape_range
        self.duration_range = duration_range or (256., float(n_samples))

        room_key, *expert_keys = jax.random.split(key, n_levels + 1)
        self.experts = [
            eqx.nn.MLP(event_dim, self.n_values(level) + 3, width_size=width, depth=2, key=k)
            for level, k in enumerate(expert_keys)]
        self.to_room = eqx.nn.MLP(event_dim, rooms.shape[0] + 2, width_size=width, depth=2, key=room_key)
        self.rooms = jnp.asarray(rooms)

    @property
    def size(self) -> int:
        return self.n_samples

    @property
    def n(self) -> int:
        """the values every band spends: the lowest band's coefficient count"""
        return (self.n_samples >> (self.n_levels - 1)) // 2

    def n_values(self, level: int) -> int:
        """the expert's (real) outputs for its band's values"""
        return 2 * self.n if level < self.complex_levels else self.n

    def prepare(self):
        """Nothing shared between events to precompute."""
        return None

    def gain_logits(self, event: jnp.ndarray) -> jnp.ndarray:
        """(n_levels,), whose softmax is the bands' relative levels"""
        return jnp.stack([expert(event)[-1] for expert in self.experts])

    def lowest_band(self, values: jnp.ndarray) -> jnp.ndarray:
        """band 0: n complex coefficients, exact, over the whole event"""
        coeffs = values[:self.n] + 1j * values[self.n:]
        spec = jnp.zeros(self.n_samples // 2 + 1, dtype=coeffs.dtype).at[:self.n].set(coeffs)
        return jnp.fft.irfft(spec, n=self.n_samples, norm='ortho')

    def grain_band(self, level: int, values: jnp.ndarray, key) -> jnp.ndarray:
        """
        band `level` >= 1: 2 ** level overlap-added grains, each with
        n / 2 ** level values upsampled to the octave's n grain bins
        """
        n_frames = 2 ** level
        n_per_frame = self.n // n_frames
        hop = self.n_samples // n_frames
        basis = jnp.asarray(hann_bump_basis(n_per_frame, self.n))

        if level < self.complex_levels:
            values = values[:self.n] + 1j * values[self.n:]
            band = values.reshape(n_frames, n_per_frame) @ basis
        else:
            magnitudes = jax.nn.softplus(values).reshape(n_frames, n_per_frame) @ basis
            noise = jax.random.normal(key, (2, n_frames, self.n))
            band = magnitudes * (noise[0] + 1j * noise[1])

        # the octave is grain bins [n, 2n) at every level
        spec = jnp.zeros((n_frames, hop + 1), dtype=band.dtype).at[:, self.n:2 * self.n].set(band)
        window = 0.5 - 0.5 * jnp.cos(2 * jnp.pi * jnp.arange(2 * hop) / (2 * hop))
        grains = jnp.fft.irfft(spec, n=2 * hop, axis=-1) * window

        # overlap-add, grain t covering [t * hop, (t + 2) * hop), then shifted
        # back by half a hop, so grain t is centered on frame t's center
        first = jnp.pad(grains[:, :hop], ((0, 1), (0, 0)))
        second = jnp.pad(grains[:, hop:], ((1, 0), (0, 0)))
        canvas = (first + second).reshape(-1)
        return canvas[hop // 2:hop // 2 + self.n_samples]

    def __call__(self, event: jnp.ndarray, key, context=None) -> jnp.ndarray:
        gains = jax.nn.softmax(self.gain_logits(event))
        keys = jax.random.split(key, self.n_levels)

        dry = jnp.zeros(self.n_samples)
        for level, expert in enumerate(self.experts):
            out = expert(event)
            n_values = self.n_values(level)
            values, envelope_params = out[:n_values], out[n_values:n_values + 2]
            if level == 0:
                signal = self.lowest_band(values)
            else:
                signal = self.grain_band(level, values, keys[level])
            signal = signal * gamma_envelope(
                envelope_params, self.n_samples, self.shape_range, self.duration_range)
            dry = dry + gains[level] * signal / (jnp.linalg.norm(signal) + 1e-8)

        return apply_room(dry, self.to_room(event), self.rooms)


# ---------------------------------------------------------------------------
# model

# see SirenGenerator.__init__: at init, the hypernetwork's deltas vary
# across (uniform random) event vectors with std ~0.042; this brings that
# to ~1 / sqrt(3), the std of the base weights' U(-1, 1) * bound (measured).
# It depends only on the hypernetwork's shape (event_dim in, hyper_width,
# depth 2), not on the network it generates, so NerfGenerator shares it
HYPER_DELTA_INIT_SCALE = 13.6


# ---------------------------------------------------------------------------
# coordinate networks with hypernetwork-generated weights (SirenGenerator,
# NerfGenerator): a per-sample network whose weights are a shared base plus
# a per-event delta, under a gamma envelope, then a room

def init_uniform_layers(keys, shapes: Tuple[Tuple[int, int], ...], bounds: Tuple[float, ...]) -> list:
    """[(W, b)] per layer, each ~ U(-bound, bound); shapes are (out_dim, fan_in)"""
    layers = []
    for (out_dim, fan_in), bound, k in zip(shapes, bounds, keys):
        kw, kb = jax.random.split(k)
        layers.append((
            jax.random.uniform(kw, (out_dim, fan_in), minval=-bound, maxval=bound),
            jax.random.uniform(kb, (out_dim,), minval=-bound, maxval=bound)))
    return layers


def delta_hypernetwork(
        event_dim: int,
        shapes: Tuple[Tuple[int, int], ...],
        n_rooms: int,
        width: int,
        key) -> eqx.nn.MLP:
    """
    An MLP of the event vector to every layer's delta (W and b), flattened,
    then the envelope's 2 params, the room's logits and the dry/wet mix's
    2 (see `generated_layers`, `envelope_and_room`).  Its last layer is
    scaled so the deltas vary across events about as much as the base
    weights do (see HYPER_DELTA_INIT_SCALE).
    """
    n_weights = sum(o * i + o for o, i in shapes)
    hyper = eqx.nn.MLP(event_dim, n_weights + 2 + n_rooms + 2, width_size=width, depth=2, key=key)
    last = hyper.layers[-1]
    return eqx.tree_at(lambda m: m.layers[-1].weight, hyper, last.weight * HYPER_DELTA_INIT_SCALE)


def generated_layers(
        hyper: eqx.nn.MLP,
        base: list,
        shapes: Tuple[Tuple[int, int], ...],
        bounds: Tuple[float, ...],
        gain: float,
        event: jnp.ndarray):
    """
    The event's network, [(W, b)] per layer: the base plus the
    hypernetwork's delta, scaled per layer by `gain * bound`.  The delta is
    the hypernetwork's output for the event minus its output for the zero
    vector: most of its output at init is the same for every event (its
    hidden layers' relus have a positive mean), which would just be a
    second base, so the zero event's network is exactly the base.
    returns: the layers, and the hypernetwork's remaining outputs (the
    envelope's and room's controls)
    """
    out = hyper(event)
    n_weights = sum(o * i + o for o, i in shapes)
    deltas = out[:n_weights] - hyper(jnp.zeros_like(event))[:n_weights]
    layers, offset = [], 0
    for (w, b), (out_dim, fan_in), bound in zip(base, shapes, bounds):
        scale = gain * bound
        dw = deltas[offset:offset + out_dim * fan_in].reshape(out_dim, fan_in)
        offset += out_dim * fan_in
        db = deltas[offset:offset + out_dim]
        offset += out_dim
        layers.append((w + scale * dw, b + scale * db))
    return layers, out[n_weights:]


def envelope_and_room(
        signal: jnp.ndarray,
        controls: jnp.ndarray,
        rooms: jnp.ndarray,
        shape_range: Tuple[float, float],
        duration_range: Tuple[float, float],
        use_envelope: bool = True) -> jnp.ndarray:
    """
    signal: (n_samples,); controls: the envelope's 2 params, then the room's
    (see `apply_room`).  Without `use_envelope` (--no-gamma-envelope), the
    signal goes to the room as is: the envelope's params are still among
    the controls, just unused, so nothing else changes
    """
    if use_envelope:
        signal = signal * gamma_envelope(controls[:2], signal.shape[0], shape_range, duration_range)
    return apply_room(signal, controls[2:], rooms)


def siren_bound(fan_in: int, w0: float) -> float:
    """SIREN's (Sitzmann et al.) init: weights ~ U(-b, b), b = sqrt(6 / fan_in) / w0"""
    return float(np.sqrt(6. / fan_in) / w0)


def siren_network(layers, pe: jnp.ndarray, w0: float) -> jnp.ndarray:
    """
    SirenGenerator's network: sine layers, then a linear output layer.
    layers: [(W, b)]; pe: (n_samples, in_dim); returns (n_samples,)
    """
    x = pe
    for w, b in layers[:-1]:
        x = jnp.sin(w0 * (x @ w.T + b))
    w, b = layers[-1]
    return (x @ w.T + b)[:, 0]


class SirenGenerator(eqx.Module):
    """
    `--generator siren`: a NeRF/SIREN-style coordinate network, evaluated at
    every sample of the event, whose weights a hypernetwork generates from
    the event vector.

    1. A positional encoding of each sample index i, shared by every event
       (and every generated network), and learned: the normalized time
       i / n_samples, then sin and cos of 2 pi f_k i + phi_k for `n_pe`
       frequencies f_k (initialized log-spaced from `min_hz` to 0.45 of
       the sample rate) and phases phi_k (initialized at 0).  It doesn't
       depend on the event, so `prepare` computes it once per batch (as
       the context the other generators use for shared banks).
       The frequencies are learned in log space, in units of
       `pe_freq_scale`: the phase's gradient with respect to f is i, up to
       n_samples, so unscaled, these few parameters' gradients (norm ~600
       at init) would dominate the global gradient norm (~180 for
       everything else).  At 0.1 that's ~60, and since Adam moves
       each parameter ~lr per step whatever its gradient's scale, log f
       moves ~lr * 0.1 per step: at 1e-4, ~10k steps to cross the initial
       spacing between neighboring frequencies (~0.1).  As in
       `sawtooth`, the phase is computed from i = 1024 j + k, not i * f in
       float32, which over 2 ** 17 samples loses most of the fractional
       digits.
    2. The network: `n_layers` sine layers, sin(w0 * (W x + b)), of width
       `width`, then a linear output layer to one sample.  Its weights are
       a shared base, SIREN-initialized (U(-b, b), b = sqrt(6 / fan_in) /
       w0, which keeps every layer's pre-activations ~ arcsine-distributed
       at any depth), plus a per-event delta from the hypernetwork, scaled
       per layer by `hyper_gain * b`.  Base plus delta, rather than the
       hypernetwork generating the weights outright, so that every event's
       network starts out as a well-conditioned SIREN while differing from
       the others by a comparable amount.  The delta is measured from the
       zero vector's, so the zero event's network is exactly the base (see
       `generated_layers`).
    3. The hypernetwork (an MLP of the event vector) outputs every layer's
       delta (W and b), flattened, plus the event's controls: a gamma
       envelope (as in `MultiResolutionGenerator`), and a room and dry/wet
       mix (`apply_room`).
    4. The network's output times the envelope (unless
       --no-gamma-envelope), then the room.  `render` normalizes the result
       to unit norm, as for every generator.

    The network runs over all n_samples samples for every event, so its
    activations (n_samples x width per layer) are recomputed in the
    backward pass (`jax.checkpoint`) rather than stored for every step of
    the greedy decomposition.
    """
    pe_log_freqs: jnp.ndarray
    pe_phases: jnp.ndarray
    base: list  # [(W, b)] per layer, sine layers then the output layer
    hyper: eqx.nn.MLP

    n_samples: int = eqx.field(static=True)
    n_rooms: int = eqx.field(static=True)
    rooms: jnp.ndarray
    w0: float = eqx.field(static=True)
    hyper_gain: float = eqx.field(static=True)
    pe_freq_scale: float = eqx.field(static=True)
    bounds: Tuple[float, ...] = eqx.field(static=True)
    shapes: Tuple[Tuple[int, int], ...] = eqx.field(static=True)
    shape_range: Tuple[float, float] = eqx.field(static=True)
    duration_range: Tuple[float, float] = eqx.field(static=True)
    use_envelope: bool = eqx.field(static=True)

    def __init__(
            self,
            event_dim: int,
            n_samples: int,
            rooms: np.ndarray,
            samplerate: int,
            key,
            n_layers: int = 3,
            width: int = 32,
            n_pe: int = 64,
            w0: float = 30.,
            hyper_width: int = 256,
            hyper_gain: float = 1.,
            min_hz: float = 20.,
            pe_freq_scale: float = 0.1,
            shape_range: Tuple[float, float] = (1., 4.),
            duration_range: Optional[Tuple[float, float]] = None,
            use_envelope: bool = True):
        """
        rooms: (n_rooms, n_samples)
        n_layers: sine layers (the output layer is one more)
        width: the sine layers' width
        n_pe: learned positional-encoding frequencies (2 * n_pe + 1 inputs)
        w0: the sine layers' frequency scale
        hyper_gain: each event's weight delta, relative to the base's init
            scale
        duration_range: the envelope's mean duration, in samples; by
            default 256 to n_samples
        use_envelope: False skips the gamma envelope (see
            `envelope_and_room`)
        """
        self.n_samples = n_samples
        self.n_rooms = rooms.shape[0]
        self.rooms = jnp.asarray(rooms)
        self.w0 = w0
        self.hyper_gain = hyper_gain
        self.pe_freq_scale = pe_freq_scale
        self.shape_range = shape_range
        self.duration_range = duration_range or (256., float(n_samples))
        self.use_envelope = use_envelope

        in_dim = 2 * n_pe + 1
        dims = [in_dim] + [width] * n_layers + [1]
        self.shapes = tuple((dims[l + 1], dims[l]) for l in range(len(dims) - 1))
        self.bounds = tuple(siren_bound(fan_in, w0) for _, fan_in in self.shapes)

        k_hyper, *k_base = jax.random.split(key, len(self.shapes) + 1)
        self.base = init_uniform_layers(k_base, self.shapes, self.bounds)

        # learned in units of pe_freq_scale, around log-spaced initial values
        lo, hi = np.log(min_hz / samplerate), np.log(0.45)
        self.pe_log_freqs = jnp.linspace(lo, hi, n_pe) / pe_freq_scale
        self.pe_phases = jnp.zeros(n_pe)

        self.hyper = delta_hypernetwork(event_dim, self.shapes, self.n_rooms, hyper_width, k_hyper)

    @property
    def size(self) -> int:
        return self.n_samples

    def positional_encoding(self) -> jnp.ndarray:
        """(n_samples, 2 * n_pe + 1), shared by every event"""
        f = jnp.exp(self.pe_log_freqs * self.pe_freq_scale)[None, :]
        i = jnp.arange(self.n_samples)
        j, k = (i // 1024).astype(f.dtype)[:, None], (i % 1024).astype(f.dtype)[:, None]
        frac = lambda x: x - jnp.floor(x)
        cycles = frac(j * frac(1024 * f) + k * f)
        angles = 2 * jnp.pi * cycles + self.pe_phases[None, :]
        t = (i / self.n_samples).astype(f.dtype)[:, None]
        return jnp.concatenate([t, jnp.sin(angles), jnp.cos(angles)], axis=-1)

    def prepare(self):
        """the shared positional encoding, computed once for every event"""
        return self.positional_encoding()

    def layers(self, event: jnp.ndarray):
        """the event's network, and its envelope/room controls (see `generated_layers`)"""
        return generated_layers(self.hyper, self.base, self.shapes, self.bounds, self.hyper_gain, event)

    def network(self, layers, pe: jnp.ndarray) -> jnp.ndarray:
        """(n_samples, 2 * n_pe + 1) -> (n_samples,), recomputed in the backward pass"""
        return jax.checkpoint(siren_network, static_argnums=(2,))(layers, pe, self.w0)

    def __call__(self, event: jnp.ndarray, key=None, context=None) -> jnp.ndarray:
        pe = self.positional_encoding() if context is None else context
        layers, controls = self.layers(event)
        return envelope_and_room(
            self.network(layers, pe), controls, self.rooms, self.shape_range, self.duration_range,
            self.use_envelope)


def leaky_relu_bound(fan_in: int, negative_slope: float) -> float:
    """He (Kaiming) uniform init for a leaky ReLU: U(-b, b), b = sqrt(6 / ((1 + a ** 2) * fan_in))"""
    return float(np.sqrt(6. / ((1. + negative_slope ** 2) * fan_in)))


def leaky_relu_network(layers, pe: jnp.ndarray, negative_slope: float) -> jnp.ndarray:
    """
    NerfGenerator's network: leaky-ReLU layers, then a linear output layer.
    layers: [(W, b)]; pe: (n_samples, in_dim); returns (n_samples,)
    """
    x = pe
    for w, b in layers[:-1]:
        x = jax.nn.leaky_relu(x @ w.T + b, negative_slope)
    w, b = layers[-1]
    return (x @ w.T + b)[:, 0]


class NerfGenerator(eqx.Module):
    """
    `--generator nerf`: like `SirenGenerator` (a per-sample network whose
    weights are a shared base plus a per-event, hypernetwork-generated
    delta, under a gamma envelope, then a room), but with

    1. A positional encoding that's a free, learned table: one `pe_dim`-
       vector per sample of the event (row i is i samples after the
       event's onset), shared by every event, initialized as uniform noise,
       U(-sqrt(3), sqrt(3)) (unit variance, which the network's init
       assumes).  That's n_samples * pe_dim parameters (8.4M at the
       defaults), and nothing ties neighboring samples together except
       what training puts there: at init, every sample's input is
       independent noise, so (whatever the event's weights) the network's
       output is white noise, shaped only by the envelope and the room.
       Each row is only trained by events long enough to reach it (and,
       placed near a segment's end, events are cropped), so later rows
       see fewer gradients.
    2. Leaky ReLU layers, leaky_relu(W x + b) with slope `negative_slope`,
       then a linear output layer.  The base is He-initialized for the
       leaky ReLU (U(-b, b), b = sqrt(6 / ((1 + a ** 2) * fan_in))), which
       keeps every layer's activations ~unit scale at any depth; the
       output layer's bound is sqrt(3 / fan_in), the same for a linear
       layer.  As in `SirenGenerator`, each event's delta is scaled per
       layer by `hyper_gain * b`.

    As there, the network's activations are recomputed in the backward
    pass (`jax.checkpoint`).
    """
    pe: jnp.ndarray
    base: list  # [(W, b)] per layer, leaky-ReLU layers then the output layer
    hyper: eqx.nn.MLP

    n_samples: int = eqx.field(static=True)
    n_rooms: int = eqx.field(static=True)
    rooms: jnp.ndarray
    negative_slope: float = eqx.field(static=True)
    hyper_gain: float = eqx.field(static=True)
    bounds: Tuple[float, ...] = eqx.field(static=True)
    shapes: Tuple[Tuple[int, int], ...] = eqx.field(static=True)
    shape_range: Tuple[float, float] = eqx.field(static=True)
    duration_range: Tuple[float, float] = eqx.field(static=True)
    use_envelope: bool = eqx.field(static=True)

    def __init__(
            self,
            event_dim: int,
            n_samples: int,
            rooms: np.ndarray,
            key,
            n_layers: int = 3,
            width: int = 32,
            pe_dim: int = 64,
            negative_slope: float = 0.2,
            hyper_width: int = 256,
            hyper_gain: float = 1.,
            shape_range: Tuple[float, float] = (1., 4.),
            duration_range: Optional[Tuple[float, float]] = None,
            use_envelope: bool = True):
        """
        rooms: (n_rooms, n_samples)
        n_layers: leaky-ReLU layers (the output layer is one more)
        width: the leaky-ReLU layers' width
        pe_dim: the learned positional encoding's size, per sample
        negative_slope: the leaky ReLU's slope below zero
        hyper_gain: each event's weight delta, relative to the base's init
            scale
        duration_range: the envelope's mean duration, in samples; by
            default 256 to n_samples
        use_envelope: False skips the gamma envelope (see
            `envelope_and_room`)
        """
        self.n_samples = n_samples
        self.n_rooms = rooms.shape[0]
        self.rooms = jnp.asarray(rooms)
        self.negative_slope = negative_slope
        self.hyper_gain = hyper_gain
        self.shape_range = shape_range
        self.duration_range = duration_range or (256., float(n_samples))
        self.use_envelope = use_envelope

        dims = [pe_dim] + [width] * n_layers + [1]
        self.shapes = tuple((dims[l + 1], dims[l]) for l in range(len(dims) - 1))
        self.bounds = tuple(
            [leaky_relu_bound(fan_in, negative_slope) for _, fan_in in self.shapes[:-1]]
            + [float(np.sqrt(3. / self.shapes[-1][1]))])

        k_pe, k_hyper, *k_base = jax.random.split(key, len(self.shapes) + 2)
        self.pe = jax.random.uniform(k_pe, (n_samples, pe_dim), minval=-np.sqrt(3.), maxval=np.sqrt(3.))
        self.base = init_uniform_layers(k_base, self.shapes, self.bounds)
        self.hyper = delta_hypernetwork(event_dim, self.shapes, self.n_rooms, hyper_width, k_hyper)

    @property
    def size(self) -> int:
        return self.n_samples

    def prepare(self):
        """the shared positional encoding (the table itself)"""
        return self.pe

    def layers(self, event: jnp.ndarray):
        """the event's network, and its envelope/room controls (see `generated_layers`)"""
        return generated_layers(self.hyper, self.base, self.shapes, self.bounds, self.hyper_gain, event)

    def network(self, layers, pe: jnp.ndarray) -> jnp.ndarray:
        """(n_samples, pe_dim) -> (n_samples,), recomputed in the backward pass"""
        return jax.checkpoint(leaky_relu_network, static_argnums=(2,))(layers, pe, self.negative_slope)

    def __call__(self, event: jnp.ndarray, key=None, context=None) -> jnp.ndarray:
        pe = self.pe if context is None else context
        layers, controls = self.layers(event)
        return envelope_and_room(
            self.network(layers, pe), controls, self.rooms, self.shape_range, self.duration_range,
            self.use_envelope)


class Encoder(eqx.Module):
    """
    Anti-causal, dilated, gated conv stack (as in `hyper_rnn.Analysis`), fed
    a spectrogram joined with a positional encoding of each frame.  Being
    anti-causal, each frame's output summarizes that frame and what follows
    it, i.e., what an event starting there would have to account for.
    """
    spec_proj: eqx.nn.Conv1d
    pe_proj: eqx.nn.Conv1d
    join: eqx.nn.Conv1d
    blocks: list
    ff: eqx.nn.Conv1d
    pe: jnp.ndarray

    def __init__(self, n_coeffs: int, n_frames: int, channels: int, pe_freqs: int, dilations, key):
        keys = jax.random.split(key, len(dilations) + 4)
        self.pe = positional_encoding(n_frames, pe_freqs)
        self.spec_proj = eqx.nn.Conv1d(n_coeffs, channels, 1, key=keys[0])
        self.pe_proj = eqx.nn.Conv1d(self.pe.shape[0], channels, 1, key=keys[1])
        self.join = eqx.nn.Conv1d(channels * 2, channels, 1, key=keys[2])
        self.blocks = [
            AntiCausalBlock(channels, kernel_size=2, dilation=d, key=k)
            for d, k in zip(dilations, keys[3:-1])
        ]
        self.ff = eqx.nn.Conv1d(channels, channels, 1, key=keys[-1])

    def __call__(self, spec: jnp.ndarray) -> jnp.ndarray:
        """
        spec: (n_frames, n_coeffs)
        returns: (channels, n_frames)
        """
        x = self.spec_proj(spec.T)
        p = self.pe_proj(jax.lax.stop_gradient(self.pe))
        x = self.join(jnp.concatenate([x, p], axis=0))

        output = jnp.zeros_like(x)
        for block in self.blocks:
            x = block(x)
            output = output + x
        return self.ff(output / len(self.blocks))


class EventAutoencoder(eqx.Module):
    encoder: eqx.Module  # `Encoder` or `AttentionEncoder`
    frame_norm: Optional[eqx.nn.LayerNorm]  # `Encoder` only
    to_magnitude: eqx.nn.Conv1d
    to_fine: eqx.nn.Conv1d
    to_event: eqx.nn.Conv1d
    generator: eqx.Module

    n_samples: int = eqx.field(static=True)
    window: int = eqx.field(static=True)
    hop: int = eqx.field(static=True)
    spectrogram_exponent: float = eqx.field(static=True)
    min_magnitude: float = eqx.field(static=True)
    max_magnitude: float = eqx.field(static=True)

    def __init__(
            self,
            n_samples: int,
            window: int,
            hop: int,
            spectrogram_exponent: float,
            channels: int,
            pe_freqs: int,
            event_dim: int,
            generator: eqx.Module,
            min_magnitude: float,
            max_magnitude: float,
            key,
            encoder: str = 'conv',
            attention_layers: int = 6,
            attention_heads: int = 4,
            attention_mask: str = 'anticausal',
            attention_levels: str = 'relative'):
        """
        generator: an event generator (`AtomGenerator` or
            `ResonanceGenerator`), mapping an event vector of size
            `event_dim` (and a random key) to `generator.size` samples
        encoder: 'conv' (`Encoder`) or 'attention' (`AttentionEncoder`; see
            `jax_scale_attention.py`)
        """

        self.n_samples = n_samples
        self.window = window
        self.hop = hop
        self.spectrogram_exponent = spectrogram_exponent
        self.min_magnitude = min_magnitude
        self.max_magnitude = max_magnitude

        keys = jax.random.split(key, 4)  # the LayerNorm needs no key
        if encoder == 'attention':
            # normalizes each frame itself, and ends in a (scale-aware) norm,
            # so needs no frame_norm
            self.encoder = AttentionEncoder(
                window // 2 + 1,
                channels,
                n_layers=attention_layers,
                n_heads=attention_heads,
                anticausal=attention_mask == 'anticausal',
                level_mode=attention_levels,
                key=keys[0])
            self.frame_norm = None
        else:
            self.encoder = Encoder(
                window // 2 + 1,
                n_samples // hop,
                channels,
                pe_freqs,
                dilations=(1, 2, 4, 8, 16, 32, 64, 1),
                key=keys[0])

            # brings each frame's vector to unit scale, so the heads' biases
            # can't swamp it
            self.frame_norm = eqx.nn.LayerNorm(channels)

        # per-frame heads.  The magnitude head also sees a log level the
        # encoder's normalization removes: the whole residual's ('conv') or
        # each frame's ('attention'); see `analyze`
        self.to_magnitude = eqx.nn.Conv1d(channels + 1, 1, 1, key=keys[1])
        self.to_fine = eqx.nn.Conv1d(channels, 1, 1, key=keys[2])
        self.to_event = eqx.nn.Conv1d(channels, event_dim, 1, key=keys[3])
        self.generator = generator

    @property
    def n_frames(self) -> int:
        return self.n_samples // self.hop

    def spectrogram(self, audio: jnp.ndarray) -> jnp.ndarray:
        """
        audio: (n_samples,)
        returns: (n_frames, n_coeffs); frame f covers samples
            [f * hop, f * hop + window)
        """
        return stft(audio, ws=self.window, step=self.hop, pad=True) ** self.spectrogram_exponent

    def log_magnitude(self, logits: jnp.ndarray) -> jnp.ndarray:
        """
        Loudness spans orders of magnitude, so the magnitude head chooses a
        point in log-magnitude, bounded to the same range the synthetic
        targets' known magnitudes are drawn from (log-uniformly).
        """
        log_min, log_max = np.log(self.min_magnitude), np.log(self.max_magnitude)
        return log_min + jax.nn.sigmoid(logits) * (log_max - log_min)

    def analyze(self, spec: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """
        One candidate event per frame.

        spec: (n_frames, n_coeffs), the current residual
        returns: magnitude logits (n_frames,), fine offsets in (0, 1)
            (n_frames,) and event vectors in (-1, 1) (n_frames, event_dim)
        """
        if self.frame_norm is None:
            # `AttentionEncoder` normalizes each frame itself, and returns
            # each frame's log level, so the magnitude head (and the frame
            # selection that depends on it) sees the residual's per-frame
            # loudness directly
            x, log_level = self.encoder(spec)
            log_level = log_level[None]
        else:
            # normalize the residual to unit RMS, so the encoder sees
            # unit-scale input at every step, however much energy is left.
            # (Unnormalized, spectrogram bins average ~0.02-0.05, and the
            # positional encoding, in [-1, 1], drowns them out.)
            level = jnp.sqrt(jnp.mean(spec ** 2)) + 1e-8
            x = self.encoder(spec / level)
            x = jax.vmap(self.frame_norm, in_axes=1, out_axes=1)(x)

            # the magnitude head also sees the log of the level the input
            # normalization removed, without which it couldn't tell a loud
            # residual from a quiet one
            log_level = jnp.broadcast_to(jnp.log(level), (1, x.shape[-1]))
        logits = self.to_magnitude(jnp.concatenate([x, log_level], axis=0))[0]

        fine = jax.nn.sigmoid(self.to_fine(x)[0])

        # bounded to (-1, 1), the same range the synthetic targets' known
        # event vectors are drawn from (see `--known-events`)
        events = jnp.tanh(self.to_event(x)).T
        return logits, fine, events

    def encode(self, spec: jnp.ndarray):
        """
        Select the frame whose candidate is loudest.

        spec: (n_frames, n_coeffs), the current residual
        returns: the selected frame (int), its fine offset in (0, 1), its
            magnitude in (min_magnitude, max_magnitude), its event vector
            (event_dim,), and all the candidates, as returned by `analyze`
        """
        logits, fine, events = self.analyze(spec)
        frame = jnp.argmax(logits)
        magnitude = jnp.exp(self.log_magnitude(logits[frame]))
        return frame, fine[frame], magnitude, events[frame], (logits, fine, events)

    def render(
            self,
            frame: jnp.ndarray,
            fine: jnp.ndarray,
            magnitude: jnp.ndarray,
            event: jnp.ndarray,
            key,
            context=None) -> jnp.ndarray:
        """
        frame: int in [0, n_frames), the coarse position
        fine: scalar in [0, 1), the fine position, a fraction of a hop
        magnitude: positive scalar, the event's L2 norm
        event: (event_dim,)
        key: for the generator's noise, if it uses any
        context: whatever the generator shares between events (see its
            `prepare`), e.g., the resonance bank
        returns: (n_samples,)
        """
        samples = self.generator(event, key, context)
        samples = samples / (jnp.linalg.norm(samples) + 1e-8) * magnitude

        # fine: a circular shift of up to one hop, with a hop of zero padding
        # at the end, so it's only (near-)silence that wraps around
        padded = jnp.pad(samples, (0, self.hop))
        shifted = fft_shift(padded, fine * self.hop)

        # coarse: placed at the frame's first sample, on a canvas long enough
        # that an event starting near the end rings out into the extra room
        # (which is then cropped) rather than being moved or wrapped
        canvas = jnp.zeros(self.n_samples + shifted.shape[0])
        canvas = jax.lax.dynamic_update_slice(canvas, shifted, (frame * self.hop,))
        return canvas[:self.n_samples]


def make_level_norm(loss_scales: str, levels: int):
    """
    Returns `level_norm(spec)`: the L1 norm of a spectrogram, either as-is
    ('single'), or summed over gaussian blurs of it along time and frequency
    with std 1, 2, 4 ... frames/bins ('blur'), as in `scalar_jax.py`, so the
    energy-removal loss also sees coarse scales.
    """
    def level_norm(spec: jnp.ndarray) -> jnp.ndarray:
        total = jnp.abs(spec).sum()
        if loss_scales == 'blur':
            for i in range(levels):
                sigma = 2.0 ** i
                blurred = gaussian_blur(spec, sigma, 0, circular=False)
                blurred = gaussian_blur(blurred, sigma, 1, circular=False)
                total = total + jnp.abs(blurred).sum()
        return total
    return level_norm


def entropy_deficit(spec: jnp.ndarray) -> jnp.ndarray:
    """
    How far a spectrogram is from flat, i.e., from uniform noise, regardless
    of its scale: 1 - (entropy of the spectrogram normalized to sum to one) /
    (the maximum entropy, log of the number of cells).  0 when flat, 1 when
    all energy is in a single cell.  Negative values (over-subtraction) are
    clipped to zero, so they count as holes, not energy.
    """
    a = jnp.maximum(spec, 0.).reshape(-1)
    p = a / (a.sum() + 1e-12)
    entropy = -(p * jnp.log(p + 1e-12)).sum()
    return 1. - entropy / np.log(a.size)


def spectrogram_patches(spec: jnp.ndarray, size: Tuple[int, int]) -> jnp.ndarray:
    """
    Half-overlapping (stride size // 2 along each axis) patches of a
    spectrogram, zero-padded at the end of each axis so every cell is
    covered.

    spec: (n_frames, n_coeffs)
    size: (frames, bins), both even
    returns: (n_patches, frames * bins)
    """
    def windows(n: int, length: int) -> np.ndarray:
        stride = length // 2
        count = max(1, -(-(n - length) // stride) + 1)
        return np.arange(count)[:, None] * stride + np.arange(length)[None, :]

    frames, bins = size
    t_idx, f_idx = windows(spec.shape[0], frames), windows(spec.shape[1], bins)
    padded = jnp.pad(spec, ((0, t_idx.max() + 1 - spec.shape[0]), (0, f_idx.max() + 1 - spec.shape[1])))
    patches = padded[t_idx][:, :, f_idx]  # (n_t, frames, n_f, bins)
    return patches.transpose(0, 2, 1, 3).reshape(-1, frames * bins)


def patch_entropy_deficit(spec: jnp.ndarray, size: Tuple[int, int]) -> jnp.ndarray:
    """
    The sum, over `spectrogram_patches(spec, size)`, of each patch's
    `entropy_deficit`: each patch is normalized to sum to one on its own, so
    a quiet patch's structure counts as much as a loud one's.
    """
    a = jnp.maximum(spectrogram_patches(spec, size), 0.)
    p = a / (a.sum(axis=-1, keepdims=True) + 1e-12)
    entropy = -(p * jnp.log(p + 1e-12)).sum(axis=-1)
    return (1. - entropy / np.log(a.shape[-1])).sum()


def make_information_deficit(scope: str, patch_sizes: Tuple[Tuple[int, int], ...]):
    """
    Returns `information_deficit(spec)`, (n_scopes,): how far the
    spectrogram is from structureless noise, regardless of scale, measured
    once per scope.  The information loss divides each scope's change by
    the target's value and averages over the scopes.

    'global': one value, `entropy_deficit` of the whole spectrogram
    'patches': one value per patch size, `patch_entropy_deficit`
    """
    if scope == 'global':
        return lambda spec: entropy_deficit(spec)[None]
    return lambda spec: jnp.stack([patch_entropy_deficit(spec, size) for size in patch_sizes])


def decompose(
        model: EventAutoencoder,
        target_audio: jnp.ndarray,
        n_steps: int,
        level_norm,
        key,
        context=None,
        greedy_repr: str = 'spectrogram',
        information_deficit=None):
    """
    Greedily remove `n_steps` events from `target_audio`.

    target_audio: (n_samples,)
    key: split into one key per step, for the generator's noise
    context: from `model.generator.prepare()`
    greedy_repr: the representation the greedy (energy-removal) loss is
        computed in -- 'spectrogram' (the default) reuses
        model.spectrogram's single-resolution STFT magnitude, the same
        representation driving event selection/encoding; 'multiband' uses
        the flattened multiband spectrogram instead (see
        `flattened_multiband_spectrogram`, and its use in `parallel.py`'s
        own (commented-out) loss_func), computed from the actual
        (time-domain) residual/event audio -- an exact subtraction, unlike
        the STFT residual's magnitude-only approximation (phase is
        discarded there).  Either way, event selection/encoding
        (`model.encode`, in `step` below) and the information (entropy-
        deficit) loss are untouched -- they still see model.spectrogram.
    returns: a dict of
        frames, fines, magnitudes: (n_steps,), the selected events
        events: (n_steps, event_dim), the selected event vectors
        audio: (n_steps, n_samples)
        losses: (n_steps,), the energy-removal loss
        information_losses: (n_steps,), the information-removal loss
        candidates: each step's (logits, fines, events) for every frame,
            (n_steps, n_frames[, event_dim])
        residual: (n_frames, n_coeffs), the final residual (STFT domain --
            see `step`)
    """
    target_spec = model.spectrogram(target_audio)

    if greedy_repr == 'multiband':
        total = jax.lax.stop_gradient(
            level_norm(flattened_multiband_spectrogram(target_audio))) + 1e-8
    else:
        total = jax.lax.stop_gradient(level_norm(target_spec)) + 1e-8
    # see `make_information_deficit`; the whole spectrogram by default
    information_deficit = information_deficit or make_information_deficit('global', ())
    # floored, so a target that's nearly noise already can't blow this up
    total_deficit = jnp.maximum(jax.lax.stop_gradient(information_deficit(target_spec)), 1e-2)

    def step(carry, step_key):
        residual, audio_residual = carry
        frame, fine, magnitude, event, candidates = model.encode(residual)
        audio = model.render(frame, fine, magnitude, event, step_key, context)
        event_spec = model.spectrogram(audio)

        if greedy_repr == 'multiband':
            residual_mb = flattened_multiband_spectrogram(audio_residual)
            event_mb = flattened_multiband_spectrogram(audio)
            loss = (level_norm(residual_mb - event_mb) - level_norm(residual_mb)) / total
        else:
            loss = (level_norm(residual - event_spec) - level_norm(residual)) / total

        # likewise, negative when the residual moves toward uniform noise --
        # still STFT-domain, unaffected by the above
        information_loss = jnp.mean(
            (information_deficit(residual - event_spec) - information_deficit(residual)) / total_deficit)

        residual = jax.lax.stop_gradient(residual - event_spec)
        audio_residual = jax.lax.stop_gradient(audio_residual - audio)
        return (residual, audio_residual), dict(
            frames=frame, fines=fine, magnitudes=magnitude, events=event,
            audio=audio, losses=loss, information_losses=information_loss,
            candidates=candidates)

    # each step is rematerialized in the backward pass, so only the carry
    # (the STFT and audio residuals) is kept per step, rather than every
    # step's encoder activations, audio and spectrograms: far less memory
    # at the defaults, for roughly one extra forward pass
    (residual, audio_residual), out = jax.lax.scan(
        jax.checkpoint(step, prevent_cse=False),
        (target_spec, target_audio), jax.random.split(key, n_steps))
    return dict(**out, residual=residual)


def alignment_loss(
        model: EventAutoencoder,
        decomposition: dict,
        known_frames: jnp.ndarray,
        known_fines: jnp.ndarray,
        known_magnitudes: jnp.ndarray,
        known_events: jnp.ndarray,
        align_magnitude_weight: float,
        align_event_weight: float):
    """
    Match each step's selected event to a known one, by position, (weighted)
    log-magnitude distance and (weighted) relative event vector distance.
    Then, at each step, read the candidates at the *matched known event's
    frame* and measure how far they are from the known event.  Pulling them
    together trains the candidates where the events really are; a frame
    selected wrongly is meanwhile discouraged by the greedy loss.

    decomposition: as returned by `decompose`, with k steps
    known_*: (k,), or (k, event_dim) for the event vectors
    returns: a dict of
        fine_error: mean absolute fine offset error at the known frames, as
            a fraction of a hop
        magnitude_error: mean absolute log-magnitude error at the known
            frames, as a fraction of the magnitude range
        event_error: mean squared event vector error at the known frames,
            relative to the known vectors' mean squared norm
        position_error: mean absolute distance between the *selected*
            events' positions and their matches, a fraction of the segment
            (for monitoring only)
        hit_rate: the fraction of steps that selected the matched known
            event's frame (for monitoring only)
    """
    log_magnitude_range = np.log(model.max_magnitude / model.min_magnitude)
    scale = jax.lax.stop_gradient(jnp.mean(jnp.sum(known_events ** 2, axis=-1))) + 1e-8

    frames = decomposition['frames']
    positions = (frames + decomposition['fines']) / model.n_frames
    known_positions = (known_frames + known_fines) / model.n_frames
    log_magnitudes = jnp.log(decomposition['magnitudes'])
    known_log_magnitudes = jnp.log(known_magnitudes)
    events = decomposition['events']

    position_dist = jnp.abs(positions[:, None] - known_positions[None, :])
    magnitude_dist = jnp.abs(log_magnitudes[:, None] - known_log_magnitudes[None, :]) / log_magnitude_range
    event_dist = jnp.sqrt(jnp.sum((events[:, None, :] - known_events[None, :, :]) ** 2, axis=-1) / scale)
    assignment = greedy_match(jax.lax.stop_gradient(
        position_dist + align_magnitude_weight * magnitude_dist + align_event_weight * event_dist))

    # each step's candidates at its matched known event's frame
    target_frames = known_frames[assignment]
    steps = jnp.arange(frames.shape[0])
    logits, fines, candidate_events = decomposition['candidates']
    at_logits = logits[steps, target_frames]
    at_fines = fines[steps, target_frames]
    at_events = candidate_events[steps, target_frames]

    fine_error = jnp.mean(jnp.abs(at_fines - known_fines[assignment]))
    magnitude_error = jnp.mean(
        jnp.abs(model.log_magnitude(at_logits) - known_log_magnitudes[assignment])) / log_magnitude_range
    event_error = jnp.mean(jnp.sum((at_events - known_events[assignment]) ** 2, axis=-1)) / scale

    return dict(
        fine_error=fine_error,
        magnitude_error=magnitude_error,
        event_error=event_error,
        position_error=jax.lax.stop_gradient(jnp.mean(jnp.abs(positions - known_positions[assignment]))),
        hit_rate=jnp.mean((frames == target_frames).astype(jnp.float32)))


def freeze_decoder(model: EventAutoencoder) -> EventAutoencoder:
    """
    The same model, but with gradients stopped at the decoder's (event
    generator's) weights, so a loss computed with it can only update the
    encoder.
    """
    def stop(tree):
        return jax.tree_util.tree_map(
            lambda x: jax.lax.stop_gradient(x) if eqx.is_array(x) else x, tree)

    return eqx.tree_at(lambda m: m.generator, model, stop(model.generator))


# ---------------------------------------------------------------------------
# training

def make_compute_loss(args):
    """
    Returns `compute_loss(model, batch, key) -> (loss, aux)`, configured by
    the parsed command-line `args`.
    """
    level_norm = make_level_norm(args.loss_scales, args.loss_blur_levels)
    information_deficit = make_information_deficit(
        args.information_scope, (args.tall_patch, args.wide_patch))

    def final_error(model: EventAutoencoder, decomposition: dict, target_specs: jnp.ndarray) -> jnp.ndarray:
        """
        L1 error between each target's spectrogram and its final
        reconstruction's (all events summed), relative to the target's L1
        norm (so 1 for silence), averaged over the batch
        """
        recon_specs = jax.vmap(model.spectrogram)(decomposition['audio'].sum(axis=1))
        return jax.vmap(
            lambda t, r: level_norm(t - r) / (jax.lax.stop_gradient(level_norm(t)) + 1e-8))(
            target_specs, recon_specs).mean()

    def energy_loss(model: EventAutoencoder, decomposition: dict, target_specs: jnp.ndarray) -> jnp.ndarray:
        """
        --energy-loss 'greedy': the summed per-step energy-removal losses,
        -(fraction of energy removed); 'final': `final_error`
        """
        if args.energy_loss == 'greedy':
            return decomposition['losses'].sum(axis=-1).mean()
        return final_error(model, decomposition, target_specs)

    def compute_loss(model: EventAutoencoder, batch: jnp.ndarray, key):
        real_key, key = jax.random.split(key)
        # anything the generator shares between events (the resonance bank),
        # computed once
        context = model.generator.prepare()
        specs = jax.vmap(model.spectrogram)(batch)
        real = jax.vmap(lambda a, kk: decompose(
            model, a, args.n_steps, level_norm, kk, context, greedy_repr=args.greedy_loss_repr,
            information_deficit=information_deficit))(
            batch, jax.random.split(real_key, batch.shape[0]))
        # the per-step energy removal is always reported, even when it isn't
        # what's trained ('final')
        greedy_loss = real['losses'].sum(axis=-1).mean()
        information_loss = real['information_losses'].sum(axis=-1).mean()
        energy = energy_loss(model, real, specs)
        loss = energy + args.information_coeff * information_loss

        aux = dict(
            greedy=greedy_loss,
            final_error=energy if args.energy_loss == 'final' else jnp.zeros(()),
            information=information_loss,
            recon=real['audio'].sum(axis=1),
            residual=real['residual'],
            frames=real['frames'],
            events=real['events'],
            synthetic_greedy=jnp.zeros(()),
            fine_error=jnp.zeros(()),
            magnitude_error=jnp.zeros(()),
            event_error=jnp.zeros(()),
            position_error=jnp.zeros(()),
            hit_rate=jnp.zeros(()),
            synthetic=jnp.zeros((1, args.n_samples)),
            synthetic_recon=jnp.zeros((1, args.n_samples)))

        if args.synthetic:
            k = args.n_synthetic_events
            n = args.synthetic_batch_size
            frame_key, fine_key, magnitude_key, event_key, render_key, fake_key = jax.random.split(key, 6)
            log_magnitude_range = np.log(args.max_magnitude / args.min_magnitude)

            # known events: random frames and fine offsets, and magnitudes and
            # event vectors drawn either uniformly from their heads' ranges
            # (log-uniformly, for magnitudes), or from those the encoder just
            # selected for the real batch.  The latter lets the event vector
            # error be satisfied trivially, by collapsing every event vector to
            # the same value.
            if args.known_events == 'uniform':
                known_events = jax.random.uniform(
                    event_key, (n, k, args.event_dim), minval=-1., maxval=1.)
                known_magnitudes = args.min_magnitude * jnp.exp(
                    jax.random.uniform(magnitude_key, (n, k)) * log_magnitude_range)
            else:
                pool_events = jax.lax.stop_gradient(real['events']).reshape(-1, args.event_dim)
                pool_magnitudes = jax.lax.stop_gradient(real['magnitudes']).reshape(-1)
                indices = jax.random.randint(event_key, (n, k), 0, pool_events.shape[0])
                known_events = pool_events[indices]
                known_magnitudes = pool_magnitudes[indices]
            known_frames = jax.random.randint(frame_key, (n, k), 0, model.n_frames)
            known_fines = jax.random.uniform(fine_key, (n, k))

            synthetic = jax.vmap(jax.vmap(
                lambda f, fi, m, e, kk: model.render(f, fi, m, e, kk, context)))(
                known_frames, known_fines, known_magnitudes, known_events,
                jax.random.split(render_key, (n, k))).sum(axis=1)
            synthetic = jax.lax.stop_gradient(synthetic)

            # the synthetic targets come from the decoder itself, so by default
            # they only train the encoder: the decomposition still renders
            # events with the decoder, but no gradient reaches its weights
            s_model = model if args.synthetic_decoder_grads else freeze_decoder(model)
            s_context = context if args.synthetic_decoder_grads else jax.lax.stop_gradient(context)
            synthetic_specs = jax.vmap(model.spectrogram)(synthetic)
            fake = jax.vmap(lambda a, kk: decompose(
                s_model, a, k, level_norm, kk, s_context, greedy_repr=args.greedy_loss_repr,
                information_deficit=information_deficit))(
                synthetic, jax.random.split(fake_key, n))
            synthetic_greedy = fake['losses'].sum(axis=-1).mean()
            synthetic_information = fake['information_losses'].sum(axis=-1).mean()

            alignment = jax.vmap(
                lambda d, kf, kfi, km, ke: alignment_loss(
                    model, d, kf, kfi, km, ke,
                    args.align_magnitude_weight,
                    args.align_event_weight))(
                fake, known_frames, known_fines, known_magnitudes, known_events)
            alignment = {name: value.mean() for name, value in alignment.items()}

            loss = loss + args.synthetic_coeff * (
                energy_loss(s_model, fake, synthetic_specs)
                + args.information_coeff * synthetic_information
                + args.fine_coeff * alignment['fine_error']
                + args.magnitude_coeff * alignment['magnitude_error']
                + args.event_coeff * alignment['event_error'])

            aux.update(
                synthetic_greedy=synthetic_greedy,
                synthetic=synthetic,
                synthetic_recon=fake['audio'].sum(axis=1),
                **alignment)

        return loss, aux

    return compute_loss


def add_generator_arguments(parser: argparse.ArgumentParser):
    """
    The event generator's flags (read by `build_generator`), shared with
    other scripts that reuse these generators, e.g. `jax_refine.py`.
    """
    parser.add_argument('--parallel-integrator', choices=['sample_rate', 'control_rate'], default='sample_rate',
                        help="--generator parallel only: 'sample_rate': each node is a resonator run per sample, "
                             "driven by a learned per-node mix of impulses, noise and a bowed sawtooth (at a "
                             "learned per-node frequency); 'control_rate': the original leaky-integrated energy "
                             "envelope times a carrier, impulses only (see ParallelGenerator)")
    parser.add_argument('--event-dim', type=int, default=16)
    parser.add_argument('--generator', choices=['resonance', 'atoms', 'parallel', 'multires', 'multires-full', 'siren', 'nerf'],
                        default='resonance',
                        help="'resonance': enveloped noise -> damped harmonic oscillator resonance -> "
                             "dry/filtered mix -> room -> dry/wet mix; events are --n-samples long. "
                             "'atoms': a sparse sum of dictionary atoms, --atom-size long. "
                             "'parallel': parallel.py's whole pipeline (sparse control signals driving "
                             "layers of routed, modified damped harmonic oscillators, then a room), "
                             "configured by ParallelGenerator's constructor defaults and --parallel-integrator; "
                             "--n-samples long. "
                             "'multires': a router picks one of --n-levels octave bands (straight-through), "
                             "whose expert generates its complex FFT coefficients and a gamma envelope, "
                             "then a room -> dry/wet mix; --n-samples // 2 long. "
                             "'multires-full': every event uses all --n-levels bands, each with the same "
                             "budget of values in a constant-Q time/frequency tiling (magnitudes over noise "
                             "above --complex-levels), its own gamma envelope and a relative gain, then a "
                             "room; --n-samples // 2 long. "
                             "'siren': a SIREN evaluated per sample over a learned positional encoding shared "
                             "by all events, its weights generated from the event vector by a hypernetwork, "
                             "under a gamma envelope, then a room; --n-samples long. "
                             "'nerf': the same, but its positional encoding is a learned per-sample table "
                             "(initialized as uniform noise) and its layers are leaky ReLUs")
    parser.add_argument('--n-levels', type=int, default=6,
                        help="'multires' only: resolutions (octave bands) the router chooses between; "
                             "the smallest band is (--n-samples // 2) / 2 ** (n_levels - 1) samples")
    parser.add_argument('--complex-levels', type=int, default=1,
                        help="'multires-full' only: how many of the lowest bands generate complex values "
                             "(their own phase), rather than magnitudes over noise")
    parser.add_argument('--siren-layers', type=int, default=3,
                        help="'siren' only: sine layers in each event's generated network")
    parser.add_argument('--siren-width', type=int, default=32, help="'siren' only: the sine layers' width")
    parser.add_argument('--siren-pe-freqs', type=int, default=64,
                        help="'siren' only: learned positional-encoding frequencies, shared by every event")
    parser.add_argument('--siren-w0', type=float, default=30., help="'siren' only: the sine layers' frequency scale")
    parser.add_argument('--siren-hyper-gain', type=float, default=1.,
                        help="'siren' only: each event's generated weight delta, relative to the shared base "
                             "network's SIREN init scale")
    parser.add_argument('--gamma-envelope', action=argparse.BooleanOptionalAction, default=True,
                        help="'siren' and 'nerf' only: multiply each event's network output by its gamma "
                             "envelope (--no-gamma-envelope: don't; the room and unit norm still apply, and "
                             "the network alone shapes the event over time)")
    parser.add_argument('--nerf-layers', type=int, default=3,
                        help="'nerf' only: leaky-ReLU layers in each event's generated network")
    parser.add_argument('--nerf-width', type=int, default=32, help="'nerf' only: the leaky-ReLU layers' width")
    parser.add_argument('--nerf-pe-dim', type=int, default=64,
                        help="'nerf' only: the learned per-sample positional encoding's size (shared by every "
                             "event; --n-samples * this many parameters)")
    parser.add_argument('--nerf-negative-slope', type=float, default=0.2,
                        help="'nerf' only: the leaky ReLU's slope below zero")
    parser.add_argument('--nerf-hyper-gain', type=float, default=1.,
                        help="'nerf' only: each event's generated weight delta, relative to the shared base "
                             "network's init scale")
    parser.add_argument('--n-atoms', type=int, default=2048, help="'atoms' only: dictionary size")
    parser.add_argument('--atom-size', type=int, default=4096, help="'atoms' only: the event's length")
    parser.add_argument('--n-active-atoms', type=int, default=16,
                        help="'atoms' only: non-zero atom weights per event")
    parser.add_argument('--n-resonances', type=int, default=128,
                        help="'resonance' only: resonances in the shared, learned bank each event mixes")
    parser.add_argument('--n-oscillators', type=int, default=2,
                        help="'resonance' only: damped harmonic oscillators summed per resonance, per layer")
    parser.add_argument('--dho-layers', type=int, default=2,
                        help="'resonance' only: stacked oscillator blocks, each modulating the next's "
                             "tension, mixed (as in songsplat)")
    parser.add_argument('--envelope-frames', type=int, default=128,
                        help="'resonance' only: the noise envelope's control points")
    parser.add_argument('--envelope-size', type=int, default=8192,
                        help="'resonance' only: the noise envelope's length in samples, after "
                             "upsampling (as in iterativedecomposition.py)")
    parser.add_argument('--envelope-init', choices=['gamma', 'random'], default='gamma',
                        help="'resonance' only: 'gamma' initializes the envelope head so different event "
                             "vectors start with different gamma-shaped envelopes (shape 1-4, mean "
                             "duration 2 to --envelope-frames/4 frames); 'random': default init, "
                             "near-flat envelopes")
    parser.add_argument('--rooms-path', type=str, default=None,
                        help="'resonance', 'parallel', 'multires' and 'multires-full' only: a directory of .wav impulse responses; defaults to "
                             "IMPULSE_RESPONSE_PATH from .env")


def build_parser(training: bool = True) -> argparse.ArgumentParser:
    """
    The model and training flags.  `training=False` (as `gain_sweep.py`
    uses) leaves out `--mode`, so only the model's flags need matching.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    if training:
        parser.add_argument('--mode', choices=['train', 'overfit'], required=True)
    parser.add_argument('--batch-size', type=int, default=2, help='ignored in overfit mode')
    parser.add_argument('--n-samples', type=int, default=2 ** 17)
    parser.add_argument('--samplerate', type=int, default=22050)
    parser.add_argument('--window', type=int, default=2048, help='spectrogram window size')
    parser.add_argument('--hop', type=int, default=256, help='spectrogram hop size')
    parser.add_argument('--spectrogram-exponent', type=float, default=1.,
                        help='1: magnitude spectrogram (default, as in iterativedecomposition.py); 2: power')
    parser.add_argument('--channels', type=int, default=128, help='encoder channels')
    parser.add_argument('--encoder', choices=['conv', 'attention'], default='conv',
                        help="'conv': the anti-causal dilated conv stack; 'attention': a transformer with "
                             "scale-aware (self-conditioned AdaLN) norms and QK-norm attention, see "
                             "jax_scale_attention.py")
    parser.add_argument('--attention-layers', type=int, default=6, help="'attention' encoder only")
    parser.add_argument('--attention-heads', type=int, default=4,
                        help="'attention' encoder only; --channels / heads must be even")
    parser.add_argument('--attention-mask', choices=['anticausal', 'full'], default='anticausal',
                        help="'attention' encoder only: 'anticausal' (each frame sees itself and what "
                             "follows, like the conv encoder) or 'full'")
    parser.add_argument('--attention-levels', choices=['relative', 'absolute'], default='relative',
                        help="'attention' encoder only: 'relative' keeps the encoder's features invariant "
                             "to gain (only the magnitude head sees absolute level); 'absolute' also embeds "
                             "each frame's absolute level into the features")
    parser.add_argument('--pe-freqs', type=int, default=16, help='positional encoding frequencies')
    add_generator_arguments(parser)
    parser.add_argument('--min-magnitude', type=float, default=0.01,
                        help="smallest event magnitude (L2 norm); the magnitude head's lower bound")
    parser.add_argument('--max-magnitude', type=float, default=50.,
                        help="largest event magnitude (L2 norm); the magnitude head's upper bound. For "
                             "reference, a 4096-sample event with an RMS of 0.2 has a norm of ~13")
    parser.add_argument('--n-steps', type=int, default=32, help='events removed per segment')
    parser.add_argument('--energy-loss', choices=['greedy', 'final'], default='greedy',
                        help="'greedy': each step is rewarded for the energy it removes from the "
                             "residual; 'final': no per-step energy loss, only the L1 error between the "
                             "target's spectrogram and the final reconstruction's.  Either way, it's "
                             "paired with the per-step information loss (--information-coeff)")
    parser.add_argument('--greedy-loss-repr', choices=['spectrogram', 'multiband'], default='spectrogram',
                        help="representation the greedy (energy-removal) loss is computed in: "
                             "'spectrogram' (the default) reuses model.spectrogram's single-resolution "
                             "STFT magnitude, the same representation driving event selection; "
                             "'multiband' uses the flattened multiband spectrogram instead, computed "
                             "from the actual time-domain residual/event audio")
    parser.add_argument('--loss-scales', choices=['single', 'blur'], default='single',
                        help="'single' measures energy removal on the spectrogram as-is; 'blur' also "
                             "on time/frequency blurs of it (as in scalar_jax.py)")
    parser.add_argument('--loss-blur-levels', type=int, default=8,
                        help="'blur' only; std up to 2 ** (levels - 1) frames, a quarter of the "
                             "segment by default")
    def patch_size(text):
        frames, bins = (int(v) for v in text.split(','))
        if frames < 2 or bins < 2 or frames % 2 or bins % 2:
            raise argparse.ArgumentTypeError('patch sizes are FRAMES,BINS, both even and >= 2')
        return frames, bins

    parser.add_argument('--information-scope', choices=['patches', 'global'], default='global',
                        help="'patches': the information loss is measured on half-overlapping spectrogram "
                             "patches of two shapes (--tall-patch, --wide-patch), each patch normalized on "
                             "its own, so only its structure counts, not its level; 'global': on the whole "
                             "spectrogram at once")
    parser.add_argument('--tall-patch', type=patch_size, default=(8, 256),
                        help="'patches' only: FRAMES,BINS of the short-duration, wide-frequency patches "
                             "(default 8,256: ~93ms x ~2.8kHz at the default window, hop and samplerate)")
    parser.add_argument('--wide-patch', type=patch_size, default=(64, 32),
                        help="'patches' only: FRAMES,BINS of the long-duration, narrow-frequency patches "
                             "(default 64,32: ~0.74s x ~340Hz)")
    parser.add_argument('--information-coeff', type=float, default=0.,
                        help='weight of the information-removal loss (each step pushing the residual '
                             'spectrogram toward flat, uniform noise, regardless of scale), alongside '
                             'the energy-removal loss; 0 for energy only')
    parser.add_argument('--synthetic', action=argparse.BooleanOptionalAction, default=True,
                        help='auxiliary, self-supervised loss on synthetic targets built from known events')
    parser.add_argument('--n-synthetic-events', type=int, default=8,
                        help='known events per synthetic target, and decomposition steps run on it')
    parser.add_argument('--synthetic-batch-size', type=int, default=2)
    parser.add_argument('--known-events', choices=['uniform', 'recent'], default='uniform',
                        help="synthetic targets' event vectors and magnitudes: 'uniform' draws them "
                             "from U(-1, 1), the event head's (tanh) range, and log-uniformly from "
                             "[--min-magnitude, --max-magnitude]; 'recent' draws them from the "
                             "encoder's outputs for the current batch, which permits event vector "
                             "collapse")
    parser.add_argument('--synthetic-decoder-grads', action=argparse.BooleanOptionalAction, default=False,
                        help="let the synthetic task's greedy loss update the decoder (event generator) "
                             "too; by default, the synthetic task only updates the encoder")
    parser.add_argument('--synthetic-coeff', type=float, default=1.)
    parser.add_argument('--fine-coeff', type=float, default=1.,
                        help='weight of the fine offset error (at the known frames), measured as a '
                             'fraction of a hop')
    parser.add_argument('--magnitude-coeff', type=float, default=1.,
                        help='weight of the log-magnitude error (at the known frames), measured as a '
                             'fraction of the magnitude range')
    parser.add_argument('--event-coeff', type=float, default=1.)
    parser.add_argument('--align-magnitude-weight', type=float, default=0.1,
                        help='weight of log-magnitude distance (vs. position distance) when matching '
                             'predicted to known events')
    parser.add_argument('--align-event-weight', type=float, default=0.1,
                        help='weight of event vector distance (vs. position distance) when matching '
                             'predicted to known events')
    parser.add_argument('--n-random-events', type=int, default=8,
                        help="events in the 'random-events' render: random event vectors (uniform over "
                             "the event head's range), equal magnitudes, evenly spaced")
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--collection', type=str, default='jax_ae.sqlite',
                        help="the conjure collection's SQLite file (logged audio and spectrograms)")
    parser.add_argument('--collection-size-limit-mb', type=float, default=2048,
                        help="cap on the total size of the collection's logged values, in MB; the oldest "
                             "are evicted first.  <= 0 means no limit")
    parser.add_argument('--port', type=int, default=9997)
    parser.add_argument('--save-path', type=str, default=None,
                        help='if given, the model is saved here (eqx.tree_serialise_leaves) every '
                             '--save-every steps; see gain_sweep.py')
    parser.add_argument('--save-every', type=int, default=500)
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints/jax_ae',
                        help='checkpoints (model and optimizer state, for --resume) go in a timestamped '
                             'directory under this')
    parser.add_argument('--checkpoint-every', type=int, default=1000,
                        help='steps between checkpoints; <= 0 disables them')
    parser.add_argument('--checkpoint-keep', type=int, default=5, help='how many recent checkpoints to keep')
    parser.add_argument('--resume', type=str, default=None,
                        help='a checkpoint (.eqx, from --checkpoint-dir) to restore the model, optimizer state '
                             'and step from; the other arguments must build the same model')
    parser.add_argument('--nan-dump-dir', type=str, default='nan_dumps/jax_ae',
                        help='on a step with non-finite gradients, everything needed to replay it '
                             '(see diagnose_jax_ae_nan.py) is written to a timestamped directory under this')
    parser.add_argument('--max-nan-dumps', type=int, default=5,
                        help='dump the first bad step of each streak, up to this many per run')
    parser.add_argument('--max-bad-steps', type=int, default=100,
                        help='stop after this many consecutive non-finite steps: skipped steps leave the '
                             'model unchanged, so a long streak will not recover on its own')
    return parser


def validate_args(args):
    if args.n_samples % args.hop != 0:
        raise ValueError('--n-samples must be divisible by --hop')
    if args.generator == 'parallel' and args.n_samples % 512 != 0:
        raise ValueError("--generator parallel needs --n-samples divisible by 512 (its control rate)")
    if args.generator == 'resonance' and args.envelope_size > args.n_samples:
        raise ValueError('--envelope-size must not exceed --n-samples')
    if args.n_active_atoms > args.n_atoms:
        raise ValueError('--n-active-atoms must not exceed --n-atoms')
    if not 0 < args.min_magnitude < args.max_magnitude:
        raise ValueError('need 0 < --min-magnitude < --max-magnitude')


def build_generator(args, generator_key) -> eqx.Module:
    """
    The event generator chosen by `--generator` (see
    `add_generator_arguments`), mapping an `--event-dim` event vector (and
    a random key, and its `prepare()` context) to samples.  `args` also
    needs `n_samples` and `samplerate`.
    """
    if args.generator in ('resonance', 'parallel', 'multires', 'multires-full', 'siren', 'nerf'):
        from config.dotenv import Config
        # multires events are half the segment long, and so are its rooms
        room_size = args.n_samples // 2 if args.generator.startswith('multires') else args.n_samples
        rooms = load_rooms(args.rooms_path or Config.impulse_response_path(), args.samplerate, room_size)

    if args.generator == 'parallel':
        generator = ParallelGenerator(
            event_dim=args.event_dim,
            n_samples=args.n_samples,
            rooms=rooms,
            key=generator_key,
            integrator=getattr(args, 'parallel_integrator', 'sample_rate'))
    elif args.generator == 'multires':
        generator = MultiResolutionGenerator(
            event_dim=args.event_dim,
            n_samples=args.n_samples // 2,
            n_levels=args.n_levels,
            rooms=rooms,
            key=generator_key)
    elif args.generator == 'multires-full':
        generator = MultiResolutionFullGenerator(
            event_dim=args.event_dim,
            n_samples=args.n_samples // 2,
            n_levels=args.n_levels,
            rooms=rooms,
            complex_levels=args.complex_levels,
            key=generator_key)
    elif args.generator == 'siren':
        generator = SirenGenerator(
            event_dim=args.event_dim,
            n_samples=args.n_samples,
            rooms=rooms,
            samplerate=args.samplerate,
            key=generator_key,
            n_layers=args.siren_layers,
            width=args.siren_width,
            n_pe=args.siren_pe_freqs,
            w0=args.siren_w0,
            hyper_gain=args.siren_hyper_gain,
            use_envelope=args.gamma_envelope)
    elif args.generator == 'nerf':
        generator = NerfGenerator(
            event_dim=args.event_dim,
            n_samples=args.n_samples,
            rooms=rooms,
            key=generator_key,
            n_layers=args.nerf_layers,
            width=args.nerf_width,
            pe_dim=args.nerf_pe_dim,
            negative_slope=args.nerf_negative_slope,
            hyper_gain=args.nerf_hyper_gain,
            use_envelope=args.gamma_envelope)
    elif args.generator == 'resonance':
        generator = ResonanceGenerator(
            event_dim=args.event_dim,
            n_samples=args.n_samples,
            envelope_frames=args.envelope_frames,
            envelope_size=args.envelope_size,
            n_resonances=args.n_resonances,
            n_oscillators=args.n_oscillators,
            n_dho_layers=args.dho_layers,
            rooms=rooms,
            envelope_init=args.envelope_init,
            key=generator_key)
    else:
        generator = AtomGenerator(
            event_dim=args.event_dim,
            n_atoms=args.n_atoms,
            atom_size=args.atom_size,
            n_active_atoms=args.n_active_atoms,
            key=generator_key)
    return generator


def build_model(args, model_key, generator_key) -> EventAutoencoder:
    generator = build_generator(args, generator_key)
    return EventAutoencoder(
        n_samples=args.n_samples,
        window=args.window,
        hop=args.hop,
        spectrogram_exponent=args.spectrogram_exponent,
        channels=args.channels,
        pe_freqs=args.pe_freqs,
        event_dim=args.event_dim,
        generator=generator,
        min_magnitude=args.min_magnitude,
        max_magnitude=args.max_magnitude,
        key=model_key,
        encoder=args.encoder,
        attention_layers=args.attention_layers,
        attention_heads=args.attention_heads,
        attention_mask=args.attention_mask,
        attention_levels=args.attention_levels)


# ---------------------------------------------------------------------------
# training: skipping non-finite steps, monitoring, checkpoints

# generator diagnostics (see ParallelGenerator.diagnostics) where low, not
# high, is the warning sign: reduced over events by min, not max
DIAGNOSTIC_MINIMA = ('mass_min',)


def make_optimizer(args):
    # no gradient clipping: per-element clipping (optax.clip) turned most
    # updates into sign-only ones, gradients here being routinely >> 1
    return optax.adam(args.lr)


def tree_select(pred: jnp.ndarray, new, old):
    """new where pred, else old, leaf by leaf (non-array leaves from new)"""
    new_arrays, static = eqx.partition(new, eqx.is_array)
    old_arrays, _ = eqx.partition(old, eqx.is_array)
    return eqx.combine(jax.tree.map(lambda a, b: jnp.where(pred, a, b), new_arrays, old_arrays), static)


def gradient_statistics(grads, names: list) -> dict:
    """
    Over the finite entries: the global L2 norm, the largest |g|, and which
    leaf has the largest norm; and, per leaf, whether it's all finite.
    `names`, if empty, is filled with the leaves' paths (at trace time).
    """
    flat, _ = jax.tree_util.tree_flatten_with_path(grads)
    if not names:
        names.extend(jax.tree_util.keystr(path) for path, _ in flat)
    leaves = [g for _, g in flat]
    leaf_finite = jnp.stack([jnp.all(jnp.isfinite(g)) for g in leaves])
    clean = [jnp.where(jnp.isfinite(g), g, 0.).astype(jnp.float32) for g in leaves]
    norms = jnp.stack([jnp.sqrt(jnp.sum(c ** 2)) for c in clean])
    return dict(
        leaf_finite=leaf_finite,
        norm=jnp.sqrt(jnp.sum(norms ** 2)),
        max=jnp.stack([jnp.max(jnp.abs(c)) for c in clean]).max(),
        top=jnp.argmax(norms))


def generator_diagnostics(generator, events: jnp.ndarray) -> dict:
    """the generator's diagnostics, if it has any, reduced over (..., event_dim) events"""
    if not hasattr(generator, 'diagnostics'):
        return {}
    d = jax.vmap(generator.diagnostics)(events.reshape(-1, events.shape[-1]))
    return {k: v.min() if k in DIAGNOSTIC_MINIMA else v.max() for k, v in d.items()}


def format_diagnostics(d: dict, generator) -> str:
    """
    one line; flags (!) a tension bound past the soft ceiling (where the
    gradient fades), an FM bound over 5 decades, and a mass within 10x of
    its floor
    """
    mass_floor = 1e-5 * getattr(generator, 'mass_coeff', 1.)
    parts = []
    for k, v in d.items():
        v = float(v)
        warn = (k == 'log10_tension_bound' and v > PARALLEL_LOG_TENSION_CEILING) \
            or (k == 'fm_bound' and v > 5) \
            or (k == 'mass_min' and v < 10 * mass_floor)
        parts.append(f'{k} {v:.4g}{"!" if warn else ""}')
    return '  '.join(parts)


def save_checkpoint(stem: str, model, opt_state, meta: dict):
    """
    (model, opt_state) to stem.eqx, and meta (step, argv, ...) to stem.json.
    Each is written to a temporary file and renamed into place, the .eqx
    last, so an interrupted save never leaves a partial file, nor a .eqx
    without its .json
    """
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    with open(stem + '.json.tmp', 'w') as f:
        json.dump(meta, f, indent=2)
    eqx.tree_serialise_leaves(stem + '.eqx.tmp', (model, opt_state))
    os.replace(stem + '.json.tmp', stem + '.json')
    os.replace(stem + '.eqx.tmp', stem + '.eqx')


def load_checkpoint(path: str, model, opt_state):
    """the inverse of save_checkpoint: model and opt_state are the (same-shaped) skeletons to fill"""
    model, opt_state = eqx.tree_deserialise_leaves(path, (model, opt_state))
    stem = path[:-len('.eqx')] if path.endswith('.eqx') else path
    meta = {}
    if os.path.exists(stem + '.json'):
        with open(stem + '.json') as f:
            meta = json.load(f)
    return model, opt_state, meta


def main():
    args = build_parser().parse_args()
    validate_args(args)
    stamp = time.strftime('%Y%m%d-%H%M%S')
    checkpoint_dir = os.path.join(args.checkpoint_dir, stamp)
    dump_dir = os.path.join(args.nan_dump_dir, stamp)

    # SQLite, not LMDB: conjure's LmdbCollection is opened without locking and
    # shared, via fork, with serve_conjure's gunicorn workers, so a worker
    # reading the feed while training writes could segfault.  SqliteCollection
    # opens a connection per process (WAL mode), so that's safe
    size_limit_mb = args.collection_size_limit_mb if args.collection_size_limit_mb > 0 else None
    collection = SqliteCollection(path=args.collection, size_limit_mb=size_limit_mb)

    def audio_loggers(names):
        return loggers(
            names,
            'audio/wav',
            lambda x: encode_audio(x, samplerate=args.samplerate),
            collection)

    orig_audio, recon_audio, random_audio = audio_loggers(['orig', 'recon', 'random-events'])

    # the synthetic pair only exists when the self-supervised loss is on
    if args.synthetic:
        synthetic_audio, synthetic_recon_audio = audio_loggers(['synthetic', 'synthetic-recon'])
        synthetic_loggers = [synthetic_audio, synthetic_recon_audio]
    else:
        synthetic_loggers = []

    residual_logger, = loggers(
        ['residual'],
        SupportedContentType.Spectrogram.value,
        lambda x: x,
        collection,
        NumpySerializer(),
        NumpyDeserializer())

    serve_conjure(
        [orig_audio, recon_audio, random_audio, *synthetic_loggers, residual_logger],
        port=args.port,
        n_workers=1,
        web_components_version='0.0.102')

    model_key, generator_key, random_key = jax.random.split(jax.random.key(args.seed), 3)
    model = build_model(args, model_key, generator_key)

    # non-finite steps are skipped in train_step itself, rather than by
    # optax.apply_if_finite, which -- past its max_consecutive_errors --
    # applies them anyway, poisoning the model
    optimizer = make_optimizer(args)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    start_step = 0
    if args.resume:
        model, opt_state, meta = load_checkpoint(args.resume, model, opt_state)
        start_step = meta.get('step', -1) + 1
        print(f'resumed from {args.resume} at step {start_step}')

    compute_loss = make_compute_loss(args)

    @eqx.filter_jit
    def render_random(model, key):
        """
        Hear the generator on its own: `--n-random-events` random event
        vectors, drawn uniformly from the event head's (tanh) range, each with
        the same magnitude, starting at evenly spaced frames.
        """
        n = args.n_random_events
        event_key, noise_key = jax.random.split(key)
        events = jax.random.uniform(event_key, (n, args.event_dim), minval=-1., maxval=1.)
        frames = (jnp.arange(n) * model.n_frames) // n
        context = model.generator.prepare()
        audio = jax.vmap(lambda f, fi, m, e, kk: model.render(f, fi, m, e, kk, context))(
            frames, jnp.zeros(n), jnp.ones(n), events, jax.random.split(noise_key, n))
        return audio.sum(axis=0)

    # the gradient leaves' names, filled in when train_step is traced
    leaf_names = []

    @eqx.filter_jit
    def train_step(model, opt_state, batch, key):
        """
        One step, taken only if the loss and every gradient are finite (else
        the model and optimizer state come back unchanged).  Also returns
        gradient statistics and the generator's overflow diagnostics, for
        the events the real decomposition chose.
        """
        (loss, aux), grads = eqx.filter_value_and_grad(compute_loss, has_aux=True)(model, batch, key)
        stats = gradient_statistics(grads, leaf_names)
        taken = jnp.all(stats['leaf_finite']) & jnp.isfinite(loss)
        diagnostics = generator_diagnostics(model.generator, jax.lax.stop_gradient(aux['events']))
        updates, new_opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_array))
        model = tree_select(taken, eqx.apply_updates(model, updates), model)
        opt_state = tree_select(taken, new_opt_state, opt_state)
        return model, opt_state, loss, aux, taken, stats, diagnostics

    def checkpoint(step):
        stem = os.path.join(checkpoint_dir, f'step{step:08d}')
        save_checkpoint(stem, model, opt_state, dict(step=step, argv=sys.argv[1:]))
        save_checkpoint(os.path.join(checkpoint_dir, 'latest'), model, opt_state, dict(step=step, argv=sys.argv[1:]))
        for old in sorted(glob.glob(os.path.join(checkpoint_dir, 'step*.eqx')))[:-args.checkpoint_keep]:
            for path in (old, old[:-len('.eqx')] + '.json'):
                if os.path.exists(path):
                    os.remove(path)
        print(f'checkpoint: {stem}.eqx')
        return stem + '.eqx'

    def dump(step, batch, key, loss, stats, diagnostics, last_good):
        """everything diagnose_jax_ae_nan.py needs to replay the step exactly"""
        path = os.path.join(dump_dir, f'step{step:08d}')
        bad = [name for name, ok in zip(leaf_names, np.asarray(stats['leaf_finite'])) if not ok]
        save_checkpoint(os.path.join(path, 'state'), model, opt_state, dict(
            step=step,
            argv=sys.argv[1:],
            loss=float(loss),
            bad_leaves=bad,
            diagnostics={k: float(v) for k, v in diagnostics.items()},
            last_good_diagnostics=last_good))
        np.save(os.path.join(path, 'batch.npy'), np.asarray(batch))
        np.save(os.path.join(path, 'key.npy'), np.asarray(jax.random.key_data(key)))
        print(f'  dumped to {path}')

    def magnitude_error_db(error):
        """mean absolute log-magnitude error, from a fraction of the range, to decibels"""
        return float(error) * np.log(args.max_magnitude / args.min_magnitude) * 20 / np.log(10)

    print(f'jax backend: {jax.default_backend()}, devices: {jax.devices()}')

    stream = batch_stream(args.mode, args.batch_size, args.n_samples, args.samplerate)

    consecutive_bad, total_bad, n_dumps = 0, 0, 0
    last_checkpoint, last_good = args.resume, None

    for i, batch in zip(itertools.count(start_step), stream):
        random_key, step_key = jax.random.split(random_key)
        model, opt_state, loss, aux, taken, stats, diagnostics = train_step(model, opt_state, batch, step_key)
        diagnostics_line = (
            f'  | |g| {float(stats["norm"]):.4g}  max g {float(stats["max"]):.4g}'
            f'  top {leaf_names[int(stats["top"])]}  {format_diagnostics(diagnostics, model.generator)}')

        if not bool(taken):
            consecutive_bad += 1
            total_bad += 1
            n_bad = int((~np.asarray(stats['leaf_finite'])).sum())
            print(f'{i} Warning: non-finite loss/gradients ({consecutive_bad} in a row, {total_bad} total), '
                  f'skipping.  loss {float(loss):.4f}, {n_bad} of {len(leaf_names)} gradient leaves bad'
                  + diagnostics_line)
            if consecutive_bad == 1 and n_dumps < args.max_nan_dumps:
                dump(i, batch, step_key, loss, stats, diagnostics, last_good)
                n_dumps += 1
            if consecutive_bad >= args.max_bad_steps:
                raise SystemExit(
                    f'{consecutive_bad} consecutive non-finite steps: the model has stopped changing, so this '
                    f'will not recover on its own.  Last checkpoint: {last_checkpoint}; dumps in {dump_dir}')
            continue

        consecutive_bad = 0
        last_good = {k: float(v) for k, v in diagnostics.items()}

        if args.checkpoint_every > 0 and i > start_step and i % args.checkpoint_every == 0:
            last_checkpoint = checkpoint(i)

        if args.save_path and i > 0 and i % args.save_every == 0:
            eqx.tree_serialise_leaves(args.save_path, model)

        orig_audio(max_norm(np.asarray(batch[0])))
        recon_audio(max_norm(np.asarray(aux['recon'][0])))
        random_key, render_key = jax.random.split(random_key)
        random_audio(max_norm(np.asarray(render_random(model, render_key))))

        r = np.abs(np.asarray(aux['residual'][0]))
        residual_logger(r / (r.max() + 1e-12))

        # how many distinct frames the real decomposition selected, of
        # --n-steps; low means the events are piling up in the same places
        distinct = len(np.unique(np.asarray(aux['frames'][0])))
        line = (
            f'{i} loss {float(loss):.4f}  removed {-float(aux["greedy"]):.3f}'
            f'  info removed {-float(aux["information"]):.3f}'
            + (f'  final error {float(aux["final_error"]):.3f}' if args.energy_loss == 'final' else '')
            + f'  distinct frames {distinct}/{args.n_steps}')

        if args.generator == 'multires':
            # how many of the real decomposition's events chose each band,
            # smallest (lowest-frequency) first
            bands = np.asarray(jnp.argmax(jax.vmap(model.generator.route)(aux['events'][0]), axis=-1))
            line += f'  bands {np.bincount(bands, minlength=args.n_levels).tolist()}'
        elif args.generator == 'multires-full':
            # the real decomposition's mean relative level of each band,
            # smallest (lowest-frequency) first
            gains = jax.nn.softmax(jax.vmap(model.generator.gain_logits)(aux['events'][0]), axis=-1)
            line += f'  band gains {np.round(np.asarray(gains.mean(axis=0)), 2).tolist()}'

        if args.synthetic:
            synthetic_audio(max_norm(np.asarray(aux['synthetic'][0])))
            synthetic_recon_audio(max_norm(np.asarray(aux['synthetic_recon'][0])))
            line += (
                f'  | synthetic removed {-float(aux["synthetic_greedy"]):.3f}'
                f'  hit rate {float(aux["hit_rate"]):.2f}'
                f'  position error {float(aux["position_error"]) * args.n_samples:.0f} samples'
                f'  fine error {float(aux["fine_error"]) * args.hop:.0f} samples'
                f'  magnitude error {magnitude_error_db(aux["magnitude_error"]):.1f} dB'
                f'  event error {float(aux["event_error"]):.3f}')

        print(line + diagnostics_line)


if __name__ == '__main__':
    main()
