"""
`jax_ae.py`, with only its parallel generator, whose control signals are
continuous: 2D gaussian "splats" on the (time, control plane) grid, as in
`parallel_splat.py`, rather than hard-sparsified rasters.

The model is `jax_ae.EventAutoencoder`, unchanged: a segment is decomposed by
repeatedly encoding the residual spectrogram, choosing the loudest candidate
event, rendering it (`GaussianParallelGenerator`) and subtracting its
spectrogram.

The only loss is the greedy one: each step is rewarded for the energy it
removes from the residual spectrogram, relative to the target's.  The residual
isn't differentiated through.  Energy is measured three ways:

  * the L1 norm, at full resolution, for detail.  Summed over steps, this is
    -(fraction of energy removed)
  * plus --blur-weight times the squared L2 norm, averaged over N_BLUR_LEVELS
    progressively blurred (and shrunken) copies, in time and frequency, each
    relative to the target's (`blurred_energy_change`).  This is what tells a
    misplaced event which way to go.  Squared, because wherever an event is
    quieter than the residual, which is most places in a greedy
    decomposition, the L1 it removes is just its own, wherever it is: no
    gradient for its position, blurred or not.  The squared norm's gradient
    follows the event's overlap with the residual instead
  * plus --ratio-weight times the L1 norm at full resolution again, but with
    each cell divided by the residual's local level around it
    (`local_scale`), so it's the *ratio* of what's left nearby that counts,
    and quiet detail as much as loud

There is no information loss.

--instrument-params (off by default) adds a self-supervised task to that loss,
after `parallel_splat.py`'s self-supervised modes: a random instrument, played
by random gaussians (`random_instrument`), is rendered at the very start of an
otherwise empty segment.  The segment is encoded once, the first frame's event
vector is taken, whichever frame is loudest, and the parameters the generator
decodes from it are compared with the known ones (`instrument_params_loss`).
Only parameters are compared, never audio, so nothing estimated is rendered,
and the magnitude and fine position heads aren't trained by it.

Each event vector becomes, through a shared trunk:

  * --n-force-gaussians force gaussians, and --n-mod-gaussians gaussians for
    *each* of the tension and damping modulations.  A gaussian is

        time centre     sigmoid(.), a fraction of the control span
                        (--control-samples, from the event's start)
        channel centre  sigmoid(.), a fraction of the control plane's
                        channel axis (--n-masses channels)
        time spread     a std in samples, log-uniform in [min, max]:
                        sigmoid(.) between them in log space.  The max is
                        half the control span; the min is 1 sample for
                        forces (a strike), and CONTROL_RATE samples for mods
        channel spread  likewise, in channels: 0.5 to half the axis
        amplitude       softplus(.), >= 0

    A force's time profile has unit area, so widening it spreads the same
    total force over more time: narrow is a strike, wide a slow push, nearly
    silent as an impulse but heard through the noise and bow excitations.
    Everything else peaks at 1, so a mod's amplitude is its peak value, times
    TENSION_MOD_SCALE (positive: tension only ever tightens) or
    DAMP_MOD_SCALE (negative: decays only ever get faster).
  * the definition of each layer of --n-masses resonators
    (`jax_ae.ParallelLayerHeads`), and the room.  Mass, tension, the layer-to-layer FM and
    the room are parameterized, and start, as `parallel.py`'s: a node's pitch
    comes from its tension, the mass term being negligible.

The gaussians are evaluated directly, at every audio sample (a gaussian of std
>= 1 sample is, very nearly, band-limited), so moving one is an exact
translation, with an exact gradient, and there's no control-rate grid anywhere.
A gaussian's tail may run past the control span; it's only cut off at the
event's first sample.

    python jax_ae_parall_cont.py --mode overfit
    python jax_ae_parall_cont.py --mode train
"""
import argparse
import glob
import itertools
import os
import sys
import time
from typing import NamedTuple, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from conjure import SqliteCollection, SupportedContentType, NumpySerializer, NumpyDeserializer, loggers, serve_conjure
from conjure.logger import encode_audio

from hyper_rnn import PARALLEL_DT, batch_stream, max_norm
from jax_ae import (
    EXCITATIONS, PARALLEL_INIT_TENSION, PARALLEL_LOG_TENSION_CEILING, EventAutoencoder, ParallelLayerHeads, fft_convolve, log_space_damping,
    format_diagnostics, generator_diagnostics, gradient_statistics, linear_recurrence, load_checkpoint,
    make_optimizer, save_checkpoint, sawtooth, soft_ceiling, tree_select)

# damping is a decay per this many samples, and the noise and bow excitations
# hear a strike as a push about this long
CONTROL_RATE = 512

# as `parallel.py`'s: in log10 units of tension, and added to the per-
# CONTROL_RATE decay multiplier
TENSION_MOD_SCALE = 0.1
DAMP_MOD_SCALE = -0.3

# the gaussians' smallest spreads (stds), in samples and in channels, and the
# largest, as a fraction of the control span and of the channel axis
MIN_FORCE_TIME_SPREAD = 1.
MIN_MOD_TIME_SPREAD = float(CONTROL_RATE)
MIN_CHANNEL_SPREAD = 0.5
MAX_SPREAD = 0.5

# where the spreads start, as a fraction of the way from min to max (in log
# space), and the amplitudes
INIT_TIME_SPREAD = 0.1
INIT_CHANNEL_SPREAD = 0.3
INIT_FORCE = 0.05
INIT_MOD = 0.05

# how much higher the gains start in every layer but the last, as `parallel.py`'s
# FM_LAYER_GAIN, and for the same peak FM at init: ~0.25 (log10 tension).  It
# needs 15, but the gaussians' forces start larger than its encoder's, and at 15
# the loudest nodes' FM here starts at ~1, saturated
FM_LAYER_GAIN = 1.5

# the lowest frequency a node can ring at, as `parallel.py`'s MIN_OMEGA_HZ: 20
# Hz at 22050 Hz, in radians per PARALLEL_DT.  Where tension crosses
# (1 / 2 mass) ** 2 the frequency is otherwise 0, and its gradient infinite
MIN_OMEGA = 2 * np.pi * 20. / 22050 / PARALLEL_DT
MAX_OMEGA = 0.95 * np.pi / PARALLEL_DT


# the greedy loss's blurred levels, each half the resolution of the last along
# both axes: the blurs' stds are ~1, 2, 5, 9 and 18 frames (and bins), the last
# ~0.2 seconds at the default hop
N_BLUR_LEVELS = 5

# the ratio loss (see `local_scale`): the level is local to 2 **
# RATIO_BLUR_LEVELS frames and bins or so (a blur of std ~4.6), and is floored
# at these fractions of the target's local level (so what little is left of a
# region that's mostly explained isn't scaled all the way back up) and of the
# target's mean level (so near-silence isn't).  On a real clip, whose median
# local level was -33 dB from its mean, a global floor of -60 dB made untrained
# events cost far more for spilling into near-silence than they could ever gain,
# at a tenth of the loudness the plain L1 does; -40 dB is much milder
RATIO_BLUR_LEVELS = 3
RATIO_LOCAL_FLOOR = 0.1
RATIO_GLOBAL_FLOOR = 1e-2


class Gaussians(NamedTuple):
    """(n_gaussians,) each: centres and time spreads in samples, channel spreads in channels"""
    time_center: jnp.ndarray
    channel_center: jnp.ndarray
    time_spread: jnp.ndarray
    channel_spread: jnp.ndarray
    amplitude: jnp.ndarray


def logit(p):
    return np.log(p / (1 - p))


def log_interpolate(raw: jnp.ndarray, lo: float, hi: float) -> jnp.ndarray:
    """sigmoid(raw) of the way from lo to hi, in log space"""
    return lo * (hi / lo) ** jax.nn.sigmoid(raw)


def gaussian(x: jnp.ndarray, centers: jnp.ndarray, spreads: jnp.ndarray) -> jnp.ndarray:
    """(n,) positions -> (n_gaussians, n), each peaking at 1"""
    return jnp.exp(-0.5 * ((x - centers[:, None]) / spreads[:, None]) ** 2)


class GaussianHead(eqx.Module):
    """the trunk's features -> one group of gaussians (see the module docstring)"""
    linear: eqx.nn.Linear

    n_gaussians: int = eqx.field(static=True)
    n_channels: int = eqx.field(static=True)
    control_samples: int = eqx.field(static=True)
    min_time_spread: float = eqx.field(static=True)

    def __init__(
            self,
            width: int,
            n_gaussians: int,
            n_channels: int,
            control_samples: int,
            min_time_spread: float,
            init_amplitude: float,
            key):
        self.n_gaussians = n_gaussians
        self.n_channels = n_channels
        self.control_samples = control_samples
        self.min_time_spread = min_time_spread

        weight_key, channel_key = jax.random.split(key)
        # at init, the gaussians tile the control span, on a random
        # permutation of the same tiling of the channel axis; the event vector
        # then moves them (weights scaled up as `ParallelLayerHeads`' are)
        cells = (np.arange(n_gaussians) + 0.5) / n_gaussians
        bias = jnp.stack([
            jnp.asarray(logit(cells)),
            jax.random.permutation(channel_key, jnp.asarray(logit(cells))),
            jnp.full(n_gaussians, logit(INIT_TIME_SPREAD)),
            jnp.full(n_gaussians, logit(INIT_CHANNEL_SPREAD)),
            jnp.full(n_gaussians, np.log(np.expm1(init_amplitude)))]).astype(jnp.float32)
        linear = eqx.nn.Linear(width, bias.size, key=weight_key)
        self.linear = eqx.tree_at(
            lambda l: (l.weight, l.bias), linear, (linear.weight * 4., bias.reshape(-1)))

    @property
    def max_time_spread(self) -> float:
        return MAX_SPREAD * self.control_samples

    @property
    def max_channel_spread(self) -> float:
        return max(MIN_CHANNEL_SPREAD, MAX_SPREAD * self.n_channels)

    def __call__(self, h: jnp.ndarray) -> Gaussians:
        time_center, channel_center, time_spread, channel_spread, amplitude = \
            self.linear(h).reshape(5, self.n_gaussians)
        return Gaussians(
            time_center=jax.nn.sigmoid(time_center) * self.control_samples,
            channel_center=jax.nn.sigmoid(channel_center) * (self.n_channels - 1),
            time_spread=log_interpolate(time_spread, self.min_time_spread, self.max_time_spread),
            channel_spread=log_interpolate(channel_spread, MIN_CHANNEL_SPREAD, self.max_channel_spread),
            amplitude=jax.nn.softplus(amplitude))


class GaussianParallelGenerator(eqx.Module):
    """
    `jax_ae.ParallelGenerator` (its sample-rate integrator), with gaussian
    control signals (see the module docstring), evaluated at audio rate.  An
    event vector -> `n_samples` samples.
    """
    trunk: eqx.nn.MLP
    to_forces: GaussianHead
    to_tension_mod: GaussianHead
    to_damp_mod: GaussianHead
    layers: list
    to_room: eqx.nn.Linear
    to_room_mix: eqx.nn.Linear
    rooms: jnp.ndarray

    n_samples: int = eqx.field(static=True)
    n_masses: int = eqx.field(static=True)
    filter_size: int = eqx.field(static=True)
    mass_coeff: float = eqx.field(static=True)
    base_resonance: float = eqx.field(static=True)

    def __init__(
            self,
            event_dim: int,
            n_samples: int,
            rooms: np.ndarray,
            key,
            n_masses: int = 16,
            n_force_gaussians: int = 8,
            n_mod_gaussians: int = 4,
            control_samples: int = 8192,
            n_layers: int = 2,
            filter_size: int = 256,
            n_filter_taps: int = 64,
            mass_coeff: float = 1.,
            base_resonance: float = 0.02,
            width: int = 256):
        """
        rooms: (n_rooms, n_samples)
        n_mod_gaussians: for each of the tension and damping modulations
        The rest are as `jax_ae.ParallelGenerator`'s.
        """
        self.n_samples = n_samples
        self.n_masses = n_masses
        self.filter_size = filter_size
        self.mass_coeff = mass_coeff
        self.base_resonance = base_resonance

        keys = jax.random.split(key, 6 + n_layers)
        self.trunk = eqx.nn.MLP(
            event_dim, width, width_size=width, depth=2, final_activation=jax.nn.leaky_relu, key=keys[0])
        self.to_forces = GaussianHead(
            width, n_force_gaussians, n_masses, control_samples, MIN_FORCE_TIME_SPREAD, INIT_FORCE, keys[1])
        self.to_tension_mod = GaussianHead(
            width, n_mod_gaussians, n_masses, control_samples, MIN_MOD_TIME_SPREAD, INIT_MOD, keys[2])
        self.to_damp_mod = GaussianHead(
            width, n_mod_gaussians, n_masses, control_samples, MIN_MOD_TIME_SPREAD, INIT_MOD, keys[3])
        # every layer but the last is heard only as FM on the next
        self.layers = [
            ParallelLayerHeads(
                width, n_masses, n_filter_taps, k, gain_scale=1. if i == n_layers - 1 else FM_LAYER_GAIN)
            for i, k in enumerate(keys[6:])]
        # as `parallel.py`'s: a rectified mixture of rooms, and an
        # unconstrained dry/wet mix, starting mostly dry
        to_room = eqx.nn.Linear(width, rooms.shape[0], key=keys[4])
        self.to_room = eqx.tree_at(
            lambda l: l.bias, to_room, jax.random.uniform(jax.random.fold_in(keys[4], 1), (rooms.shape[0],)))
        self.to_room_mix = eqx.tree_at(
            lambda l: l.bias, eqx.nn.Linear(width, 2, key=keys[5]), jnp.array([1., 0.5]))
        self.rooms = jnp.asarray(rooms)

    def prepare(self):
        """nothing is shared between events (see `EventAutoencoder.render`)"""
        return None

    def parameters(self, event: jnp.ndarray) -> dict:
        """the event's gaussians, each layer's definition, and the room and dry/wet mix"""
        h = self.trunk(event)
        return dict(
            forces=self.to_forces(h),
            tension_mod=self.to_tension_mod(h),
            damp_mod=self.to_damp_mod(h),
            layers=[layer(h, self.base_resonance) for layer in self.layers],
            room=jax.nn.relu(self.to_room(h)),
            room_mix=self.to_room_mix(h))

    def channel_weights(self, g: Gaussians) -> jnp.ndarray:
        """(n_masses, n_gaussians): each gaussian's amplitude on each channel"""
        channels = jnp.arange(self.n_masses, dtype=jnp.float32)
        return (g.amplitude[:, None] * gaussian(channels, g.channel_center, g.channel_spread)).T

    def modulation(self, g: Gaussians, t: jnp.ndarray) -> jnp.ndarray:
        """(n_masses, len(t)): the (unscaled) modulation at times t, in samples"""
        return self.channel_weights(g) @ gaussian(t, g.time_center, g.time_spread)

    def force_profiles(self, g: Gaussians, t: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Each force gaussian's time profile, at times t, in samples:
          - strikes: unit area
          - envelopes: what the noise and bow are driven by.  In
            `parallel.audio_rate_envelope`, the strikes convolved with a
            triangle of half-width CONTROL_RATE and peak 1; here, with the
            gaussian of the same area and variance, so the result is just a
            wider gaussian
        returns: (n_gaussians, len(t)) each
        """
        def unit_area(spread):
            return gaussian(t, g.time_center, spread) / (spread[:, None] * np.sqrt(2 * np.pi))

        widened = jnp.sqrt(g.time_spread ** 2 + CONTROL_RATE ** 2 / 6)
        return unit_area(g.time_spread), CONTROL_RATE * unit_area(widened)

    def excitation(self, p: dict, weights: jnp.ndarray, profiles, key) -> jnp.ndarray:
        """
        Each node's audio-rate drive, a per-node mix of EXCITATIONS, scaled as
        in `jax_ae.ParallelGenerator.excitation`.

        p: the layer's definition
        weights: (n_masses, n_gaussians), each force gaussian's routed
            amplitude on each node
        profiles: from `force_profiles`
        returns: (n_masses, n_samples)
        """
        strikes, envelopes = profiles
        envelope = weights @ envelopes * np.sqrt(3. / CONTROL_RATE)
        noise = jax.random.uniform(key, envelope.shape, minval=-1., maxval=1.)
        bow = sawtooth(10. ** (p['bow_log_tension'] / 2) * PARALLEL_DT / (2 * np.pi), self.n_samples)
        mix = p['excitation_mix']
        return mix[:, :1] * (weights @ strikes) + envelope * (mix[:, 1:2] * noise + mix[:, 2:] * bow)

    def resonate(self, drive: jnp.ndarray, damping: jnp.ndarray, log_tension: jnp.ndarray, mass: jnp.ndarray):
        """
        `jax_ae.ParallelGenerator.resonate`, with damping (still a decay per
        CONTROL_RATE samples) given per sample.  All (n_masses, n_samples),
        but mass, (n_masses, 1).
        """
        alpha = -jnp.log(jnp.clip(damping, 1e-6, 1.)) / CONTROL_RATE
        x = 1. / (2 * mass)
        omega = jnp.sqrt(jnp.maximum(jnp.abs(10. ** log_tension - x ** 2), MIN_OMEGA ** 2))
        omega = jnp.minimum(omega, MAX_OMEGA)
        a = jnp.exp(jax.lax.complex(-alpha, omega * PARALLEL_DT))
        z = linear_recurrence(a, (drive / mass).astype(a.dtype))
        return z.real + (x / omega) * z.imag

    def layer(self, p: dict, force_weights, profiles, tension_mod, damp_mod, previous, key) -> jnp.ndarray:
        """
        p: the layer's definition, from `ParallelLayerHeads`
        force_weights: (n_masses, n_gaussians), before routing
        tension_mod, damp_mod: (n_masses, n_samples), scaled
        previous: the previous layer's output, (n_masses, n_samples), or None
        returns: (n_masses, n_samples)
        """
        drive = self.excitation(p, p['force_router'].T @ force_weights, profiles, key)
        damping = jnp.clip(p['damping'][:, None] + damp_mod, 0., 1.)

        log_tension = p['log_tension'][:, None] + tension_mod
        if previous is not None:
            log_tension = log_tension + p['tension_router'].T @ previous
        # capped before it's exponentiated: the FM is unbounded
        log_tension = soft_ceiling(log_tension, PARALLEL_LOG_TENSION_CEILING)

        z = self.resonate(drive, damping, log_tension, p['mass'][:, None] * self.mass_coeff)

        filters = jnp.fft.irfft(jnp.fft.rfft(p['filter_taps'], axis=-1), n=self.filter_size, axis=-1)
        filters = filters / (jnp.linalg.norm(filters, axis=-1, keepdims=True) + 1e-8)
        filtered = fft_convolve(z, filters, self.n_samples)
        z = p['filters_mix'][:, :1] * z + p['filters_mix'][:, 1:] * filtered
        return jnp.tanh(z * p['gain'][:, None]) * p['output_gain']

    def __call__(self, event: jnp.ndarray, key=None, context=None) -> jnp.ndarray:
        return self.synthesize(self.parameters(event), key)

    def synthesize(self, p: dict, key=None) -> jnp.ndarray:
        """p: an instrument and its control signals, as `parameters` returns -> (n_samples,)"""
        keys = jax.random.split(jax.random.key(0) if key is None else key, len(p['layers']))

        t = jnp.arange(self.n_samples, dtype=jnp.float32)
        force_weights = self.channel_weights(p['forces'])
        profiles = self.force_profiles(p['forces'], t)
        tension_mod = self.modulation(p['tension_mod'], t) * TENSION_MOD_SCALE
        damp_mod = self.modulation(p['damp_mod'], t) * DAMP_MOD_SCALE

        out = None
        for layer, k in zip(p['layers'], keys):
            out = self.layer(layer, force_weights, profiles, tension_mod, damp_mod, out, k)
        dry = out.sum(axis=0)

        room = p['room'] @ jax.lax.stop_gradient(self.rooms)
        # `parallel.py` convolves with orthonormal FFTs on a 2x buffer, which
        # scales the wet signal by this.  Without it, it drowns out the dry
        wet = fft_convolve(dry, room, self.n_samples) / np.sqrt(2 * self.n_samples)
        return p['room_mix'][0] * dry + p['room_mix'][1] * wet

    def control_planes(self, event: jnp.ndarray, step: int = 64) -> dict:
        """
        For display: the event's control signals every `step` samples, (time,
        n_masses) each, before scaling.  Forces are shown as the noise and
        bow's envelope, in which even a strike is wide enough to see.
        """
        p = self.parameters(event)
        t = jnp.arange(0, self.n_samples, step, dtype=jnp.float32)
        _, envelopes = self.force_profiles(p['forces'], t)
        return dict(
            forces=(self.channel_weights(p['forces']) @ envelopes).T,
            tension_mod=self.modulation(p['tension_mod'], t).T,
            damp_mod=self.modulation(p['damp_mod'], t).T)

    def diagnostics(self, event: jnp.ndarray) -> dict:
        """
        `jax_ae.ParallelGenerator.diagnostics`: overflow warning signs, from
        the event's parameters alone.  The tension modulation's bound is all
        of its gaussians landing on the same spot.
        """
        p = self.parameters(event)
        layers = p['layers']
        fm = [jnp.zeros(())] + [
            jnp.abs(a['output_gain']) * jnp.abs(b['tension_router']).sum(axis=0).max()
            for a, b in zip(layers, layers[1:])]
        tension_mod = p['tension_mod'].amplitude.sum() * TENSION_MOD_SCALE
        return dict(
            fm_bound=jnp.stack(fm).max(),
            log10_tension_bound=jnp.stack(
                [l['log_tension'].max() + tension_mod + f for l, f in zip(layers, fm)]).max(),
            mass_min=jnp.stack([l['mass'].min() for l in layers]).min() * self.mass_coeff,
            damping_max=jnp.stack([l['damping'].max() for l in layers]).max(),
            output_gain_max=jnp.stack([jnp.abs(l['output_gain']) for l in layers]).max())


# ---------------------------------------------------------------------------
# the greedy loss

def blur_and_halve(x: jnp.ndarray, axis: int) -> jnp.ndarray:
    """a binomial blur (std 1) of x along `axis`, zero-padded, keeping every other sample"""
    x = jnp.moveaxis(x, axis, 0)
    n = x.shape[0]
    padded = jnp.pad(x, [(2, 2)] + [(0, 0)] * (x.ndim - 1))
    y = sum(w / 16 * padded[i:i + n:2] for i, w in enumerate((1., 4., 6., 4., 1.)))
    return jnp.moveaxis(y, 0, axis)


def blur_pyramid(spec: jnp.ndarray, n_levels: int = N_BLUR_LEVELS) -> list:
    """(n_frames, n_coeffs) -> n_levels increasingly blurred, smaller copies (linear in spec)"""
    levels = []
    for _ in range(n_levels):
        spec = blur_and_halve(blur_and_halve(spec, 0), 1)
        levels.append(spec)
    return levels


def blurred_energy_change(residual: jnp.ndarray, event_spec: jnp.ndarray, totals: list) -> jnp.ndarray:
    """
    How much subtracting `event_spec` from `residual` changes the squared L2
    norm of each of their blurred levels, relative to `totals` (the
    target's), averaged over levels.
    """
    # |r - e|^2 - |r|^2 = e * (e - 2r), and the blur is linear, so only the
    # event's pyramid is differentiated through
    changes = [
        (e * (e - 2 * r)).sum() / total
        for r, e, total in zip(blur_pyramid(residual), blur_pyramid(event_spec), totals)]
    return jnp.stack(changes).mean()


def stretch(x: jnp.ndarray, axis: int, step: int, n: int) -> jnp.ndarray:
    """x, sampled every `step` along `axis`, linearly interpolated back to n samples"""
    position = np.arange(n) / step
    lo = np.floor(position).astype(int)
    hi = np.minimum(lo + 1, x.shape[axis] - 1)
    frac = jnp.asarray(position - lo, x.dtype).reshape([-1 if i == axis else 1 for i in range(x.ndim)])
    return jnp.take(x, lo, axis=axis) * (1 - frac) + jnp.take(x, hi, axis=axis) * frac


def local_level(spec: jnp.ndarray) -> jnp.ndarray:
    """(n_frames, n_coeffs) -> the same shape: the local (blurred) mean of |spec|"""
    def blur(x):
        x = blur_pyramid(x, RATIO_BLUR_LEVELS)[-1]
        for axis, n in enumerate(spec.shape):
            x = stretch(x, axis, 2 ** RATIO_BLUR_LEVELS, n)
        return x

    # over the blur of ones, so the zero padding doesn't lower it at the edges
    return blur(jnp.abs(spec)) / blur(jnp.ones_like(spec))


def local_scale(residual: jnp.ndarray, floor: jnp.ndarray) -> jnp.ndarray:
    """what the ratio loss divides each cell by: the residual's local level, floored (`ratio_floor`)"""
    return jax.lax.stop_gradient(jnp.maximum(local_level(residual), floor))


def ratio_floor(target_spec: jnp.ndarray) -> jnp.ndarray:
    return jnp.maximum(
        RATIO_LOCAL_FLOOR * local_level(target_spec), RATIO_GLOBAL_FLOOR * jnp.abs(target_spec).mean() + 1e-8)


def decompose(model: EventAutoencoder, target_audio: jnp.ndarray, n_steps: int, key, blurred: bool = True, ratio: bool = True) -> dict:
    """
    Greedily remove `n_steps` events from `target_audio`, (n_samples,).

    returns: a dict of
        frames: (n_steps,), the selected frames
        events: (n_steps, event_dim), the selected event vectors
        audio: (n_samples,), the sum of the events
        losses: (n_steps,), the change in the residual spectrogram's L1 norm,
            relative to the target's (negative when energy is removed)
        blurred_losses: (n_steps,), likewise, for the squared L2 norm of its
            blurred levels (`blurred_energy_change`); 0 if not `blurred`
        ratio_losses: (n_steps,), the change in the residual's L1 norm with
            each cell divided by its `local_scale`, relative to the
            target's; 0 if not `ratio`.  Each step has its own scale, so
            these can add up to less than -1
        residual: (n_frames, n_coeffs), the final residual spectrogram
    """
    target_spec = model.spectrogram(target_audio)
    total = jnp.abs(target_spec).sum() + 1e-8
    blurred_totals = [(level ** 2).sum() + 1e-8 for level in blur_pyramid(target_spec)] if blurred else []
    if ratio:
        floor = ratio_floor(target_spec)
        ratio_total = (jnp.abs(target_spec) / local_scale(target_spec, floor)).sum() + 1e-8

    def step(carry, step_key):
        residual, recon = carry
        frame, fine, magnitude, event, _ = model.encode(residual)
        audio = model.render(frame, fine, magnitude, event, step_key)
        event_spec = model.spectrogram(audio)
        new_residual = residual - event_spec
        loss = (jnp.abs(new_residual).sum() - jnp.abs(residual).sum()) / total
        blurred_loss = blurred_energy_change(residual, event_spec, blurred_totals) if blurred else jnp.zeros(())
        ratio_loss = jnp.zeros(())
        if ratio:
            change = jnp.abs(new_residual) - jnp.abs(residual)
            ratio_loss = (change / local_scale(residual, floor)).sum() / ratio_total
        carry = jax.lax.stop_gradient((new_residual, recon + audio))
        return carry, dict(
            frames=frame, events=event, losses=loss, blurred_losses=blurred_loss, ratio_losses=ratio_loss)

    # each step is rematerialized in the backward pass, so only the carry is
    # kept per step
    (residual, recon), out = jax.lax.scan(
        jax.checkpoint(step, prevent_cse=False),
        (target_spec, jnp.zeros_like(target_audio)), jax.random.split(key, n_steps))
    return dict(**out, audio=recon, residual=residual)


def compute_loss(
        model: EventAutoencoder, batch: jnp.ndarray, key, n_steps: int, blur_weight: float, ratio_weight: float):
    """batch: (batch, n_samples) -> (loss, the batch's decompositions)"""
    out = jax.vmap(lambda a, k: decompose(
        model, a, n_steps, k, blurred=blur_weight > 0, ratio=ratio_weight > 0))(
        batch, jax.random.split(key, batch.shape[0]))
    losses = out['losses'] + blur_weight * out['blurred_losses'] + ratio_weight * out['ratio_losses']
    return losses.sum(axis=-1).mean(), out


# ---------------------------------------------------------------------------
# --instrument-params: recovering a known, random instrument's parameters

# what the known instruments are drawn from: `parallel.py`'s SYNTHETIC_*_RANGEs
# (see there; copied, since importing it builds models on the GPU), with
# tension from its TENSION_EXPONENT_RANGE, PARALLEL_INIT_TENSION here
KNOWN_LOG10_MASS = (-2., 0.5)
KNOWN_RAW_DAMPING = (-5., 3.)
KNOWN_FILTERS_MIX = (-1., 1.)
KNOWN_LOG10_GAIN = (-1., 1.3)
KNOWN_LOG10_OUTPUT_GAIN = (-1., 0.2)
KNOWN_LOG10_ROUTER_SPREAD = (-3., -0.5)
KNOWN_EXCITATION_LOGIT = (-5., 5.)
KNOWN_ROOM_EXPONENT = 8
# and `parallel_splat.py`'s, for the gaussians.  Their time spreads cover all
# the heads can make
KNOWN_AMPLITUDE = (0.1, 1.)
KNOWN_MAX_CHANNEL_SPREAD = 2.

# `gaussian_cloud_loss`: what a spread being at its max rather than its min
# costs, relative to being a whole axis away in time or channel
SPREAD_WEIGHT = 0.1


def random_gaussians(key, head: GaussianHead) -> Gaussians:
    """
    Known gaussians, as many as `head` makes, but only a random number of them
    (at least 1) audible: the rest have an amplitude of 0.
    """
    n = head.n_gaussians
    keys = jax.random.split(key, 6)

    def uniform(k, lo=0., hi=1.):
        return jax.random.uniform(k, (n,), minval=lo, maxval=hi)

    max_channel_spread = min(KNOWN_MAX_CHANNEL_SPREAD, head.max_channel_spread)
    n_audible = jax.random.randint(keys[5], (), 1, n + 1)
    return Gaussians(
        time_center=uniform(keys[0]) * head.control_samples,
        channel_center=uniform(keys[1]) * (head.n_channels - 1),
        time_spread=head.min_time_spread * (head.max_time_spread / head.min_time_spread) ** uniform(keys[2]),
        channel_spread=MIN_CHANNEL_SPREAD * (max_channel_spread / MIN_CHANNEL_SPREAD) ** uniform(keys[3]),
        amplitude=uniform(keys[4], *KNOWN_AMPLITUDE) * (jnp.arange(n) < n_audible))


def random_instrument(key, generator: GaussianParallelGenerator) -> dict:
    """
    A random instrument, and the control signals playing it, laid out as
    `generator.parameters`' are; after `parallel.random_synthetic_instrument`.

    Its nodes are in order of the last (audible) layer's pitch, so that the
    channel axis means something, and there's one right answer.  Like
    `parallel.py`'s, it has a single excitation mix and bow, for every node of
    every layer.
    """
    n = generator.n_masses
    n_layers = len(generator.layers)
    n_taps = generator.layers[0].n_filter_taps
    keys = iter(jax.random.split(key, 9 + 16 * n_layers))

    def uniform(lo_hi, *shape):
        return jax.random.uniform(next(keys), shape, minval=lo_hi[0], maxval=lo_hi[1])

    def per_node(lo_hi):
        """uniform within a random sub-range of lo_hi, so instruments differ as wholes"""
        start, end = uniform(lo_hi, 2)
        return start + (end - start) * uniform((0., 1.), n)

    def router():
        return jnp.eye(n) + 10 ** uniform(KNOWN_LOG10_ROUTER_SPREAD) * uniform((-1., 1.), n, n)

    excitation_mix = jax.nn.softmax(uniform(KNOWN_EXCITATION_LOGIT, len(EXCITATIONS)))
    bow_log_tension = uniform(PARALLEL_INIT_TENSION)

    def layer(is_last):
        log_tension = per_node(PARALLEL_INIT_TENSION)
        return dict(
            mass=1e-5 + 10 ** per_node(KNOWN_LOG10_MASS),
            # every other parameter is drawn independently of the tension, so
            # sorting it alone is the same as reordering the nodes
            log_tension=jnp.sort(log_tension) if is_last else log_tension,
            damping=log_space_damping(per_node(KNOWN_RAW_DAMPING), generator.base_resonance),
            gain=10 ** per_node(KNOWN_LOG10_GAIN),
            output_gain=10 ** uniform(KNOWN_LOG10_OUTPUT_GAIN),
            filter_taps=uniform((-1., 1.), n, n_taps),
            filters_mix=uniform(KNOWN_FILTERS_MIX, n, 2),
            force_router=router(),
            tension_router=router(),
            excitation_mix=jnp.broadcast_to(excitation_mix, (n, len(EXCITATIONS))),
            bow_log_tension=jnp.broadcast_to(bow_log_tension, (n,)))

    return dict(
        forces=random_gaussians(next(keys), generator.to_forces),
        tension_mod=random_gaussians(next(keys), generator.to_tension_mod),
        damp_mod=random_gaussians(next(keys), generator.to_damp_mod),
        layers=[layer(i == n_layers - 1) for i in range(n_layers)],
        room=uniform((0., 1.), generator.rooms.shape[0]) ** KNOWN_ROOM_EXPONENT,
        # the dry weight's sign is a convention: flipping both is inaudible
        room_mix=jnp.stack([uniform((0., 1.)), uniform((-1., 1.))]))


def gaussian_cloud_loss(known: Gaussians, est: Gaussians, head: GaussianHead) -> jnp.ndarray:
    """
    `parallel_splat.event_cloud_loss`: every known gaussian is paired with a
    different estimated one, whichever way costs least in total (the Hungarian
    algorithm), where a pair costs

        known amplitude * (distance in time, channel and spreads)
            + |known amplitude - estimated amplitude|

    so one paired with a silent known gaussian only has to be silent.
    Relative to the known gaussians' total amplitude: silence costs 1.
    """
    def coords(g: Gaussians) -> jnp.ndarray:
        """(n_gaussians, 4), each a fraction of its range, times its weight"""
        def spread(x, lo, hi):
            return SPREAD_WEIGHT * jnp.log(x / lo) / max(np.log(hi / lo), 1e-8)

        return jnp.stack([
            g.time_center / head.control_samples,
            g.channel_center / max(head.n_channels - 1, 1),
            spread(g.time_spread, head.min_time_spread, head.max_time_spread),
            spread(g.channel_spread, MIN_CHANNEL_SPREAD, head.max_channel_spread)], axis=-1)

    distance = jnp.abs(coords(known)[:, None] - coords(est)[None]).sum(axis=-1)
    cost = known.amplitude[:, None] * distance + jnp.abs(known.amplitude[:, None] - est.amplitude[None])
    rows, columns = optax.assignment.hungarian_algorithm(
        jnp.nan_to_num(jax.lax.stop_gradient(cost), nan=1e6, posinf=1e6))
    return cost[rows, columns].sum() / known.amplitude.sum()


def compare_instruments(known: dict, est: dict, generator: GaussianParallelGenerator) -> dict:
    """
    How far est's parameters are from known's, both as `generator.parameters`
    returns: a dict of scalars, each a mean (over nodes, layers), so about 1
    or less once in the neighbourhood, however many nodes there are.  After
    `parallel_splat.synthetic_example_loss`, nodes are compared in place; but
    routers by their singular values, as `parallel.instrument_param_loss`
    does.  Those don't change when channels or nodes are reordered, which can
    leave an instrument sounding the same.  They don't say which node a route
    leads to, though: only the reconstruction loss does.

    Left out, since they make no difference to the sound: the first layer's
    tension router (nothing is routed through it), and the last layer's output
    gain and the room mix's overall scale (events are normalized).
    """
    def l1(a, b):
        return jnp.abs(a - b)

    def heard_filters(layer):
        """(n_masses, filter bins): each node's filter as it's heard, unit norm, times its wet weight"""
        taps = jnp.fft.irfft(jnp.fft.rfft(layer['filter_taps'], axis=-1), n=generator.filter_size, axis=-1)
        return taps / jnp.sqrt((taps ** 2).sum(axis=-1, keepdims=True) + 1e-8) * layer['filters_mix'][:, 1:]

    def unit(x):
        return x / jnp.sqrt((x ** 2).sum() + 1e-8)

    def singular_values(router):
        return jnp.linalg.svd(router, compute_uv=False)

    def router_distance(name):
        return lambda k, e: l1(singular_values(k[name]), singular_values(e[name])).mean()

    pairs = list(zip(known['layers'], est['layers']))

    def over_layers(f, layer_pairs=pairs):
        return jnp.stack([f(k, e) for k, e in layer_pairs]).mean()

    terms = dict(
        # in decades: 0.1 is ~2 semitones
        tension=over_layers(lambda k, e: l1(k['log_tension'], e['log_tension']).mean()),
        # likewise, of the fraction *lost* per frame, i.e. of the ring's length
        damping=over_layers(
            lambda k, e: l1(jnp.log10(1 - k['damping'] + 1e-8), jnp.log10(1 - e['damping'] + 1e-8)).mean()),
        mass=over_layers(lambda k, e: l1(k['mass'], e['mass']).mean()),
        # linear when small, logarithmic when large, as saturation is
        gain=over_layers(lambda k, e: l1(jnp.arcsinh(k['gain']), jnp.arcsinh(e['gain'])).mean()),
        filters=over_layers(
            lambda k, e: l1(k['filters_mix'][:, 0], e['filters_mix'][:, 0]).mean()
            + jnp.sqrt(((heard_filters(k) - heard_filters(e)) ** 2).sum(axis=-1) + 1e-8).mean()),
        force_router=over_layers(router_distance('force_router')),
        excitation=over_layers(
            lambda k, e: l1(k['excitation_mix'], e['excitation_mix']).sum(axis=-1).mean()
            + l1(k['bow_log_tension'], e['bow_log_tension']).mean()),
        room=l1(known['room'], est['room']).mean() + l1(unit(known['room_mix']), unit(est['room_mix'])).mean(),
        forces=gaussian_cloud_loss(known['forces'], est['forces'], generator.to_forces),
        tension_mod=gaussian_cloud_loss(known['tension_mod'], est['tension_mod'], generator.to_tension_mod),
        damp_mod=gaussian_cloud_loss(known['damp_mod'], est['damp_mod'], generator.to_damp_mod))
    if len(pairs) > 1:
        terms['fm'] = over_layers(router_distance('tension_router'), pairs[1:]) \
            + over_layers(lambda k, e: l1(k['output_gain'], e['output_gain']), pairs[:-1])
    return terms


def instrument_params_loss(model: EventAutoencoder, key, batch_size: int):
    """
    The --instrument-params task (see the module docstring), on `batch_size`
    random instruments.

    returns: (the sum of `compare_instruments`' terms, averaged over the
        batch), and a dict of
        terms: each of them
        audio: (batch, n_samples), the known instruments, peak-normalized
        events: (batch, event_dim), the first frames' event vectors
    """
    def example(k):
        instrument_key, noise_key = jax.random.split(k)
        known = random_instrument(instrument_key, model.generator)
        audio = model.generator.synthesize(known, noise_key)
        audio = jax.lax.stop_gradient(audio / (jnp.abs(audio).max() + 1e-8))
        _, _, events = model.analyze(model.spectrogram(audio))
        terms = compare_instruments(known, model.generator.parameters(events[0]), model.generator)
        return terms, audio, events[0]

    terms, audio, events = jax.vmap(example)(jax.random.split(key, batch_size))
    terms = {name: value.mean() for name, value in terms.items()}
    return sum(terms.values()), dict(terms=terms, audio=audio, events=events)


# ---------------------------------------------------------------------------
# training

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=['train', 'overfit'], required=True)

    generator = parser.add_argument_group('generator')
    generator.add_argument('--n-masses', type=int, default=8,
                           help="masses (resonators) per layer of each event, and so the control plane's channels")
    generator.add_argument('--n-force-gaussians', type=int, default=8,
                           help="gaussians making up each event's control signal (forces)")
    generator.add_argument('--n-mod-gaussians', type=int, default=4,
                           help="gaussians making up each event's tension modulation, and as many again for its "
                                "damping modulation")
    generator.add_argument('--control-samples', type=int, default=8192,
                           help="the gaussians' centres lie within this many samples of the event's start, and "
                                "their time spreads (stds) go up to half of it")
    generator.add_argument('--event-dim', type=int, default=16)
    generator.add_argument('--rooms-path', type=str, default=None,
                           help='directory of impulse responses; defaults to IMPULSE_RESPONSE_PATH')

    encoder = parser.add_argument_group('encoder (as in jax_ae.py)')
    encoder.add_argument('--window', type=int, default=2048, help='spectrogram window size')
    encoder.add_argument('--hop', type=int, default=256, help='spectrogram hop size')
    encoder.add_argument('--spectrogram-exponent', type=float, default=1.)
    encoder.add_argument('--channels', type=int, default=128)
    encoder.add_argument('--encoder', choices=['conv', 'attention'], default='conv')
    encoder.add_argument('--attention-layers', type=int, default=6)
    encoder.add_argument('--attention-heads', type=int, default=4)
    encoder.add_argument('--attention-mask', choices=['anticausal', 'full'], default='anticausal')
    encoder.add_argument('--attention-levels', choices=['relative', 'absolute'], default='relative')
    encoder.add_argument('--pe-freqs', type=int, default=16, help='positional encoding frequencies')
    encoder.add_argument('--min-magnitude', type=float, default=0.01, help='smallest event magnitude (L2 norm)')
    encoder.add_argument('--max-magnitude', type=float, default=50., help='largest event magnitude (L2 norm)')

    training = parser.add_argument_group('training')
    training.add_argument('--batch-size', type=int, default=2, help='ignored in overfit mode, but for --instrument-params')
    training.add_argument('--n-samples', type=int, default=2 ** 17)
    training.add_argument('--samplerate', type=int, default=22050)
    training.add_argument('--n-steps', type=int, default=32, help='events removed per segment')
    training.add_argument('--blur-weight', type=float, default=1.,
                          help='weight of the energy removed from blurred copies of the residual (squared L2), '
                               'relative to that removed at full resolution (L1); 0 to leave it out')
    training.add_argument('--ratio-weight', type=float, default=0.3,
                          help="weight of the energy removed relative to the residual's local level, so quiet "
                               'detail counts as much as loud; 0 to leave it out')
    training.add_argument('--instrument-params', action='store_true',
                          help='also train on recovering the parameters of random, known instruments, --batch-size '
                               "of them per step, each alone at the start of a segment, from the first frame's event")
    training.add_argument('--instrument-params-weight', type=float, default=1.,
                          help="--instrument-params' weight, relative to the reconstruction loss")
    training.add_argument('--n-random-events', type=int, default=8,
                          help="events in the 'random-events' render: random event vectors, evenly spaced")
    training.add_argument('--lr', type=float, default=1e-4)
    training.add_argument('--seed', type=int, default=0)
    training.add_argument('--max-bad-steps', type=int, default=100,
                          help='stop after this many consecutive non-finite (and so skipped) steps')
    training.add_argument('--collection', type=str, default='jax_ae_parall_cont.sqlite')
    training.add_argument('--collection-size-limit-mb', type=float, default=2048, help='<= 0 means no limit')
    training.add_argument('--port', type=int, default=9989)
    training.add_argument('--checkpoint-dir', type=str, default='checkpoints/jax_ae_parall_cont')
    training.add_argument('--checkpoint-every', type=int, default=1000, help='<= 0 disables checkpoints')
    training.add_argument('--checkpoint-keep', type=int, default=5, help='how many recent checkpoints to keep')
    training.add_argument('--resume', type=str, default=None,
                          help='a checkpoint (.eqx) to continue from; the other arguments must build the same model')
    return parser


def validate_args(args):
    if args.n_samples % args.hop != 0:
        raise ValueError('--n-samples must be divisible by --hop')
    if min(args.n_masses, args.n_force_gaussians, args.n_mod_gaussians) < 1:
        raise ValueError('--n-masses, --n-force-gaussians and --n-mod-gaussians must be at least 1')
    if not 2 * MIN_MOD_TIME_SPREAD <= args.control_samples <= args.n_samples:
        raise ValueError(f'--control-samples must be from {2 * int(MIN_MOD_TIME_SPREAD)} to --n-samples')
    if args.blur_weight < 0 or args.ratio_weight < 0:
        raise ValueError('--blur-weight and --ratio-weight must not be negative')
    if args.instrument_params_weight < 0:
        raise ValueError('--instrument-params-weight must not be negative')
    if not 0 < args.min_magnitude < args.max_magnitude:
        raise ValueError('need 0 < --min-magnitude < --max-magnitude')


def load_raw_rooms(path: str, samplerate: int, size: int) -> np.ndarray:
    """(n_rooms, size): the impulse responses in `path`, at their own levels, as `parallel.py`'s NeuralReverb"""
    from librosa import load

    paths = sorted(glob.glob(os.path.join(path, '*.wav')))
    if not paths:
        raise ValueError(f'no .wav impulse responses found in {path}')
    rooms = [load(p, sr=samplerate)[0][:size] for p in paths]
    print(f'loaded {len(rooms)} impulse responses from {path}')
    return np.stack([np.pad(room, (0, size - len(room))) for room in rooms]).astype(np.float32)


def build_model(args, model_key, generator_key) -> EventAutoencoder:
    from config.dotenv import Config
    generator = GaussianParallelGenerator(
        event_dim=args.event_dim,
        n_samples=args.n_samples,
        rooms=load_raw_rooms(args.rooms_path or Config.impulse_response_path(), args.samplerate, args.n_samples),
        key=generator_key,
        n_masses=args.n_masses,
        n_force_gaussians=args.n_force_gaussians,
        n_mod_gaussians=args.n_mod_gaussians,
        control_samples=args.control_samples)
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


def main():
    args = build_parser().parse_args()
    validate_args(args)
    checkpoint_dir = os.path.join(args.checkpoint_dir, time.strftime('%Y%m%d-%H%M%S'))

    size_limit_mb = args.collection_size_limit_mb if args.collection_size_limit_mb > 0 else None
    collection = SqliteCollection(path=args.collection, size_limit_mb=size_limit_mb)

    # conjure: no underscores in names, and no name a prefix of another
    audio_loggers = loggers(
        ['orig', 'recon', 'random-events'],
        'audio/wav',
        lambda x: encode_audio(x, samplerate=args.samplerate),
        collection)
    orig_audio, recon_audio, random_audio = audio_loggers
    if args.instrument_params:
        known_audio, estimated_audio = instrument_loggers = loggers(
            ['known-instrument', 'estimated-instrument'],
            'audio/wav',
            lambda x: encode_audio(x, samplerate=args.samplerate),
            collection)
    else:
        instrument_loggers = []
    image_loggers = loggers(
        ['residual', 'forces', 'tensionmod', 'dampmod'],
        SupportedContentType.Spectrogram.value,
        lambda x: x,
        collection,
        NumpySerializer(),
        NumpyDeserializer())
    residual_logger, *control_loggers = image_loggers

    serve_conjure(
        [*audio_loggers, *instrument_loggers, *image_loggers],
        port=args.port,
        n_workers=1,
        web_components_version='0.0.102')

    model_key, generator_key, random_key = jax.random.split(jax.random.key(args.seed), 3)
    model = build_model(args, model_key, generator_key)
    optimizer = make_optimizer(args)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    start_step = 0
    if args.resume:
        model, opt_state, meta = load_checkpoint(args.resume, model, opt_state)
        start_step = meta.get('step', -1) + 1
        print(f'resumed from {args.resume} at step {start_step}')

    # the gradient leaves' names, filled in when train_step is traced
    leaf_names = []

    def total_loss(model, batch, key):
        loss, aux = compute_loss(model, batch, key, args.n_steps, args.blur_weight, args.ratio_weight)
        if args.instrument_params:
            params_loss, aux['instrument'] = instrument_params_loss(
                model, jax.random.fold_in(key, 1), args.batch_size)
            loss = loss + args.instrument_params_weight * params_loss
        return loss, aux

    @eqx.filter_jit
    def train_step(model, opt_state, batch, key):
        """one step, taken only if the loss and every gradient are finite"""
        (loss, aux), grads = eqx.filter_value_and_grad(total_loss, has_aux=True)(model, batch, key)
        stats = gradient_statistics(grads, leaf_names)
        taken = jnp.all(stats['leaf_finite']) & jnp.isfinite(loss)
        diagnostics = generator_diagnostics(model.generator, aux['events'])
        updates, new_opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_array))
        model = tree_select(taken, eqx.apply_updates(model, updates), model)
        opt_state = tree_select(taken, new_opt_state, opt_state)
        return model, opt_state, loss, aux, taken, stats, diagnostics

    @eqx.filter_jit
    def render_random(model, key):
        """the generator on its own: random event vectors, equally loud, evenly spaced"""
        n = args.n_random_events
        event_key, noise_key = jax.random.split(key)
        events = jax.random.uniform(event_key, (n, args.event_dim), minval=-1., maxval=1.)
        frames = (jnp.arange(n) * model.n_frames) // n
        return jax.vmap(model.render)(
            frames, jnp.zeros(n), jnp.ones(n), events, jax.random.split(noise_key, n)).sum(axis=0)

    @eqx.filter_jit
    def render_event(model, event, key):
        return model.generator(event, key)

    @eqx.filter_jit
    def control_planes(model, event):
        return model.generator.control_planes(event)

    def checkpoint(step):
        stem = os.path.join(checkpoint_dir, f'step{step:08d}')
        save_checkpoint(stem, model, opt_state, dict(step=step, argv=sys.argv[1:]))
        for old in sorted(glob.glob(os.path.join(checkpoint_dir, 'step*.eqx')))[:-max(args.checkpoint_keep, 1)]:
            for path in (old, old[:-len('.eqx')] + '.json'):
                if os.path.exists(path):
                    os.remove(path)
        print(f'checkpoint: {stem}.eqx')

    print(f'jax backend: {jax.default_backend()}, devices: {jax.devices()}')

    consecutive_bad = 0
    stream = batch_stream(args.mode, args.batch_size, args.n_samples, args.samplerate)

    for i, batch in zip(itertools.count(start_step), stream):
        random_key, step_key, render_key = jax.random.split(random_key, 3)
        model, opt_state, loss, aux, taken, stats, diagnostics = train_step(model, opt_state, batch, step_key)
        diagnostics_line = (
            f'  | |g| {float(stats["norm"]):.4g}  max g {float(stats["max"]):.4g}'
            f'  top {leaf_names[int(stats["top"])]}  {format_diagnostics(diagnostics, model.generator)}')

        if not bool(taken):
            consecutive_bad += 1
            print(f'{i} Warning: non-finite loss/gradients ({consecutive_bad} in a row), skipping' + diagnostics_line)
            if consecutive_bad >= args.max_bad_steps:
                raise SystemExit(f'{consecutive_bad} consecutive non-finite steps: this will not recover on its own')
            continue
        consecutive_bad = 0

        if args.checkpoint_every > 0 and i > start_step and i % args.checkpoint_every == 0:
            checkpoint(i)

        orig_audio(max_norm(np.asarray(batch[0])))
        recon_audio(max_norm(np.asarray(aux['audio'][0])))
        random_audio(max_norm(np.asarray(render_random(model, render_key))))

        r = np.abs(np.asarray(aux['residual'][0]))
        residual_logger(r / (r.max() + 1e-12))

        # the first event chosen, over the control span
        planes = control_planes(model, aux['events'][0, 0])
        for logger, name in zip(control_loggers, ('forces', 'tension_mod', 'damp_mod')):
            plane = np.asarray(planes[name])[:args.control_samples // 64]
            logger(plane / (plane.max() + 1e-12))

        instrument_line = ''
        if args.instrument_params:
            instrument = aux['instrument']
            known_audio(np.asarray(instrument['audio'][0]))
            estimated_audio(max_norm(np.asarray(render_event(model, instrument['events'][0], render_key))))
            terms = {name: float(value) for name, value in instrument['terms'].items()}
            instrument_line = f'  | instrument params {sum(terms.values()):.3f} (' \
                + ', '.join(f'{name} {value:.2f}' for name, value in terms.items()) + ')'

        distinct = len(np.unique(np.asarray(aux['frames'][0])))
        removed, blurred_removed, ratio_removed = (
            -float(aux[k].sum(axis=-1).mean()) for k in ('losses', 'blurred_losses', 'ratio_losses'))
        print(f'{i} loss {float(loss):.4f}  removed {removed:.3f}'
              + (f'  blurred removed {blurred_removed:.3f}' if args.blur_weight > 0 else '')
              + (f'  ratio removed {ratio_removed:.3f}' if args.ratio_weight > 0 else '')
              + f'  distinct frames {distinct}/{args.n_steps}' + instrument_line + diagnostics_line)


if __name__ == '__main__':
    main()
