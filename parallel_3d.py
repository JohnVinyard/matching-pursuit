"""
A clone of `parallel.py`'s "overfit_direct" path (`Layer`/`LayerController`/
`execute_parallel_layer`, no encoder/hypernetwork -- a bank of directly-
optimized damped-harmonic-oscillator "nodes" fit to one real audio clip),
generalized so each node's displacement/energy is a 3D (x, y, z) trajectory
instead of a 1D scalar.

Control signals (forces/tension_mod/damp_mod), tensions, damping (the
leaky-integrator energy-decay rate), and the force/tension routing matrices
all gain an independent axis per dimension (N_AXES = 3, no cross-axis
mixing -- each axis keeps its own `n_nodes x n_nodes` router). Mass and gain
stay single scalars per node, shared across all 3 axes.

Since the training target is still ordinary mono audio (`overfit_model`
fits against one real clip, same as `parallel.py --mode overfit_direct`), a
new learned parameter, `mics`, projects each node's 3D displacement back
down to the single scalar signal the rest of the pipeline expects: one
learned (x, y, z) "pickup direction" per node, unit-normed and dotted
against that node's 3D displacement over time. Everything from that
projection onward (per-node low-pass filter, tanh gain, output gain, node
summation, room reverb, wet/dry mix, loss) is byte-for-byte the same 1D
logic `parallel.py` uses.

The live `10 ** t` tension dictionary (`USE_TENSION_DICTIONARY` in
parallel.py) is dropped here -- it exists to serve the hypernetwork/encoder
paths this file doesn't include. `Layer3D`'s direct `t_raw` parameter
already uses the bounded-init fix (`uniform_(*tension_exponent_range)`)
that path was given.
"""
import math
from argparse import ArgumentParser
from dataclasses import dataclass
from typing import Tuple, List, Iterable

import torch
from torch import nn
from torch.optim import Optimizer

import conjure
from conjure import SupportedContentType, NumpySerializer, NumpyDeserializer, IdentitySerializer, IdentityDeserializer
from conjure.logger import encode_audio

from config.dotenv import Config
from modules import sparsify, interpolate_last_axis, max_norm
from modules.decompose import fft_resample
from modules.multibanddict import flattened_multiband_spectrogram
from modules.normalization import unit_norm
from modules.reverb import NeuralReverb
from modules.transfer import fft_convolve
from modules.upsample import ensure_last_axis_length
from sample_rate_dho import impulse_excitation, linear_recurrence, noise_excitation, sawtooth_excitation
from util import device, count_parameters
from util.overfit import overfit_model


LEARNING_RATE = 1e-4

TENSION_EXPONENT_RANGE = (4.0, 9.0)

# if False, damp_mod and tension_mod are ignored in execute_parallel_layer_3d
# (as if neither were ever passed in), regardless of what any caller
# generates for them. Does not affect tension_modifier, the layer-to-layer
# FM routing.
APPLY_DAMP_AND_TENSION_MOD = True

# matches parallel.py's TENSION_MOD_SCALE/DAMP_MOD_SCALE: tension_mod/
# damp_mod are raw, hard-sparsified parameters with no inherent bound, and
# tension_mod in particular feeds a live `10 ** log_modifier` in
# execute_parallel_layer_3d, so an unscaled value could push tension to
# numerically extreme values. This keeps the same small, already-
# established scale.
TENSION_MOD_SCALE = 0.001
DAMP_MOD_SCALE = 0.001

N_NODES = 32

# sparse
SPARSIFY = False
SPARSITY_LOSS_COEFF = 1
N_TO_KEEP = 128

FILTER_SIZE = 256

# number of directly-defined/learned filter taps -- the actual filter
# (FILTER_SIZE long) is reached via FFT upsampling (see compute_filters),
# never learned directly at full size (see parallel.py for the full
# rationale). Filters stay a single, shared-across-axes per-node property,
# applied after the 3D displacement is projected back to 1D by `mics`.
N_FILTER_TAPS = 64

# clamp the oscillator's angular frequency below Nyquist in
# damped_harmonic_oscillator -- see parallel.py for the full rationale.
CLAMP_OMEGA_TO_NYQUIST = True

# the new spatial dimension every node's displacement/energy/tension/
# damping/routing gains (x, y, z) -- mass and gain stay single scalars per
# node, shared across all N_AXES axes.
N_AXES = 3

# the lowest frequency a node can ring at, in Hz at MIN_OMEGA_SAMPLERATE --
# see parallel.py's identical constants for the full rationale: omega hits
# exactly 0 wherever tension == (damping / (2 * mass)) ** 2 -- which
# audio-rate FM, sweeping tension every sample, crosses easily -- and there
# both the oscillator output and sqrt's gradient go NaN. Flooring omega
# (see compute_omega) keeps both finite.
MIN_OMEGA_HZ = 20.
MIN_OMEGA_SAMPLERATE = 22050

# where the oscillators integrate their excitation -- see parallel.py's
# identical flag for the full rationale:
#   'control_rate' -- `sequential` leaky-integrates the forces into an
#                     envelope at control rate, linearly interpolated to
#                     audio rate and multiplied by a sinusoid
#                     (damped_harmonic_oscillator). Anything in the drive
#                     faster than the control rate is lost.
#   'sample_rate'  -- every node, per axis, is a true resonator, run at
#                     audio rate as a parallel scan
#                     (sample_rate_oscillator_3d): damping and tension
#                     (including routed, audio-rate FM) apply per sample,
#                     and the drive is a learned mix of audio-rate
#                     excitations (see EXCITATIONS).
INTEGRATOR = 'control_rate'

# 'sample_rate' only: the excitations the (routed) control-rate forces can
# drive each node with -- see parallel.py's identical flag for the full
# rationale. parallel.py uses ONE blend/bow-frequency for the whole
# instrument (to match the web demo's single, global excitation mode).
# There's no web demo here, and every other physical property in this file
# is already independent per axis with no cross-axis mixing, so each AXIS
# instead gets its own independent blend and bow frequency, shared across
# nodes (not per-node, for the same reason parallel.py isn't: one blend per
# node would be a much larger, likely under-constrained, parameter space).
EXCITATIONS = ('impulse', 'noise', 'bow')

# --excitation: None (the default) learns the mixture (per axis) as
# described above; one of EXCITATIONS instead pins every axis to that one
# excitation (a one-hot mix), to hear each in isolation. The bow frequency
# is still learned either way.
FIXED_EXCITATION = None

# see parallel.py's FM_LAYER_GAIN_DIRECT for the full rationale: layers
# before the last are heard only as FM on the next layer's tension, and with
# --integrator sample_rate their gradients are orders of magnitude smaller
# than the last layer's, so they start this much louder (tanh still bounds
# their output downstream, so the most FM a layer can apply is unchanged).
# 1 turns it off. Inherited unchanged from parallel.py's direct-parameter
# value; the 3-axis generalization may need its own retuning.
FM_LAYER_GAIN_DIRECT = 150.


def resolve_excitation_mix(mix: torch.Tensor) -> torch.Tensor:
    """
    Identical to parallel.py's resolve_excitation_mix: `mix` (softmax
    weights, last dim len(EXCITATIONS)), or, with FIXED_EXCITATION set, a
    one-hot mix of the same shape selecting it (cutting the learned weights
    out of the graph entirely). Works unchanged whether `mix` carries the
    extra N_AXES dim or not.
    """
    if FIXED_EXCITATION is None:
        return mix
    one_hot = torch.zeros_like(mix).detach()
    one_hot[..., EXCITATIONS.index(FIXED_EXCITATION)] = 1
    return one_hot


def compute_tension(t: torch.Tensor) -> torch.Tensor:
    return 10**t


def compute_mass(m_raw: torch.Tensor) -> torch.Tensor:
    """
    Same formula parallel.py's Layer/InstrumentHyperNetwork share.
    """
    return 1e-5 + torch.abs(m_raw)


def compute_filters(filter_taps: torch.Tensor, filter_size: int) -> torch.Tensor:
    """
    Upsamples a small number of directly-defined/learned filter taps
    (N_FILTER_TAPS long) to the full filter_size via FFT-domain zero-padding
    (fft_resample, is_lowest_band=True), instead of learning filter_size
    taps directly -- guaranteed low-pass regardless of how training moves
    the taps. Same as parallel.py's compute_filters.
    """
    return fft_resample(filter_taps, desired_size=filter_size, is_lowest_band=True)


@dataclass
class HyperParameters:
    n_samples: int
    n_frames: int
    base_resonance: float
    mass_coeff: float


@dataclass
class StaticTensors:
    """
    Tensors that are static and do not require any gradients throughout
    the entire experiment. `damping` here is the oscillator equation's own
    fixed (never learned) damping coefficient -- always 1 -- not the
    learned per-node/per-axis energy-decay rate (see
    InstrumentDefinitionTensors3D.damping for that).
    """
    time: torch.Tensor
    damping: torch.Tensor
    initial_displacement: torch.Tensor


@dataclass
class InstrumentDefinitionTensors3D:
    """
    Tensors representing the physical properties of a subset of a physical
    object -- the 3D generalization of parallel.py's
    InstrumentDefinitionTensors. mass/gains/output_gain stay single scalars
    per node, shared across all N_AXES axes; tension/damping/force_router/
    tension_router each gain an N_AXES axis (independent per axis, no
    cross-axis mixing); mics is new (see execute_parallel_layer_3d).
    """
    mass: torch.Tensor
    tension: torch.Tensor
    filters: torch.Tensor
    filters_mix: torch.Tensor
    force_router: torch.Tensor
    tension_router: torch.Tensor
    damping: torch.Tensor
    mics: torch.Tensor
    gains: torch.Tensor
    output_gain: torch.Tensor
    # see EXCITATIONS: one independent blend/bow-frequency per axis, shared
    # across nodes (not per-node, not instrument-wide across axes). Only
    # heard with INTEGRATOR == 'sample_rate'.
    # softmax weights over EXCITATIONS, (batch, 1, N_AXES, 3)
    excitation_mix: torch.Tensor = None
    # the bow frequency per axis, as a real-space tension (omega ** 2, in
    # the same units as `tension`), (batch, 1, N_AXES, 1)
    bow_tension: torch.Tensor = None


@torch.jit.script
def compute_omega(
        tension: torch.Tensor,
        x: torch.Tensor,
        dt: torch.Tensor,
        min_omega_per_sample: float,
        clamp_to_nyquist: bool) -> torch.Tensor:
    """
    Identical to parallel.py's compute_omega -- a node's angular frequency,
    sqrt(|tension - x ** 2|), floored at min_omega_per_sample / dt (see
    MIN_OMEGA_HZ) and, if clamp_to_nyquist, capped below Nyquist. Purely
    elementwise, so it works unchanged whether the trailing dims represent a
    single axis or (N_AXES, n_samples). Shared by both integrators; the
    settings are arguments because it's scripted (no module globals).
    """
    min_omega = min_omega_per_sample / dt
    omega = torch.sqrt(torch.maximum(torch.abs(tension - (x ** 2)), min_omega ** 2))
    if clamp_to_nyquist:
        omega = torch.minimum(omega, 0.95 * math.pi / dt)
    return omega


def min_omega_per_sample() -> float:
    """MIN_OMEGA_HZ in radians per sample, for compute_omega"""
    return 2 * math.pi * MIN_OMEGA_HZ / MIN_OMEGA_SAMPLERATE


@torch.jit.script
def damped_harmonic_oscillator(
        energy: torch.Tensor,
        time: torch.Tensor,
        mass: torch.Tensor,
        damping: torch.Tensor,
        tension: torch.Tensor,
        initial_displacement: torch.Tensor,
        clamp_to_nyquist: bool,
        min_omega_per_sample: float
) -> torch.Tensor:
    """
    Identical to parallel.py's damped_harmonic_oscillator -- purely
    elementwise/broadcasting ops with no rank-specific indexing, so it works
    unchanged whether the trailing dims represent a single axis or
    (N_AXES, n_samples).
    """
    x = (damping / (2 * mass))

    omega = compute_omega(tension, x, time[1] - time[0], min_omega_per_sample, clamp_to_nyquist)

    phi = torch.atan2(
        (x * initial_displacement),
        (initial_displacement * omega)
    )
    a = initial_displacement / torch.cos(phi)

    z = a * energy * torch.cos(omega * time - phi)
    return z


def sample_rate_oscillator_3d(
        hyper: HyperParameters,
        static: StaticTensors,
        forces: torch.Tensor,
        damping: torch.Tensor,
        mass: torch.Tensor,
        tension: torch.Tensor,
        excitation_mix: torch.Tensor = None,
        bow_tension: torch.Tensor = None) -> torch.Tensor:
    """
    The 3D generalization of parallel.py's sample_rate_oscillator -- see
    that docstring for the full physical rationale (each node is a complex
    one-pole filter/phasor, run as a parallel scan over sample_rate_dho's
    linear_recurrence). Every argument gains the N_AXES axis; N_AXES
    independent resonators run per node, with no cross-axis mixing anywhere
    in this function either.

    forces: (batch, n_nodes, N_AXES, n_frames), already routed
    damping: (batch, n_nodes, N_AXES, n_frames), the per-control-frame decay
        multiplier `sequential` applies
    mass: (batch, n_nodes, 1, 1)
    tension: (batch, n_nodes, N_AXES, 1) or (..., n_samples), modifiers
        (tension_mod, routed FM) already applied
    excitation_mix: (batch, 1, N_AXES, 3), softmax weights over EXCITATIONS
        -- one blend per axis, shared across nodes (see EXCITATIONS)
    bow_tension: (batch, 1, N_AXES, 1), the bow frequency, likewise one per axis
    With neither given (e.g. a Layer3D run on its own), strikes only.
    returns: (batch, n_nodes, N_AXES, n_samples)
    """
    n = hyper.n_samples
    control_rate = n // hyper.n_frames
    dt = static.time[1] - static.time[0]

    strike = impulse_excitation(forces, n)
    if excitation_mix is None:
        drive = strike
    else:
        # a strike puts force ** 2 of energy into a frame; unit-variance
        # noise under the same (interpolated) force puts ~control_rate *
        # force ** 2, and a unit sawtooth (variance 1/3) a third of that.
        # Scale both down to the strike's, so excitation_mix's weights
        # compare like-for-like (see parallel.py's identical comment)
        sustain_scale = 1 / math.sqrt(control_rate)
        breath = noise_excitation(forces, n) * sustain_scale
        # the bow's frequency, in the same units as the nodes' (radians per
        # synthetic time unit, uncapped by mass), to cycles per sample.
        # sawtooth_excitation integrates phase (in float64) and caps the
        # rate at Nyquist; passing sample_rate=1 means "per sample"
        bow_cycles = torch.sqrt(bow_tension) * dt / (2 * math.pi)
        bow_cycles = bow_cycles.expand(forces.shape[0], forces.shape[1], N_AXES, 1)
        bow = sawtooth_excitation(forces, bow_cycles, sample_rate=1, n=n) * (math.sqrt(3) * sustain_scale)
        drive = torch.einsum(
            'bcatm,bcam->bcat', torch.stack([strike, breath, bow], dim=-1), excitation_mix)
    drive = drive / mass

    alpha = -torch.log(torch.clamp(damping, 1e-6, 1.)) / control_rate
    alpha = interpolate_last_axis(alpha, desired_size=n)

    x = static.damping / (2 * mass)
    omega = compute_omega(tension, x, dt, min_omega_per_sample(), CLAMP_OMEGA_TO_NYQUIST)

    alpha, omega_per_sample = torch.broadcast_tensors(alpha, omega * dt)
    z = linear_recurrence(torch.complex(-alpha, omega_per_sample), drive)
    return z.real + (x / omega) * z.imag


@torch.jit.script
def sequential(forces: torch.Tensor, damping: torch.Tensor) -> torch.Tensor:
    """
    Identical to parallel.py's sequential (the leaky integrator): out[i] =
    (forces[i] + out[i - 1]) * damping[i], along the last axis. Already
    shape-agnostic over any number of leading dims, so it works unchanged on
    the new (batch, n_nodes, N_AXES, n_frames) tensors.
    """
    output = torch.zeros_like(forces)
    for i in range(forces.shape[-1]):
        if i == 0:
            output[..., i] = forces[..., i]
        else:
            output[..., i] = (
                forces[..., i] + output[..., i - 1]) * damping[..., i]
    return output


def l0_norm(x: torch.Tensor):
    mask = (x > 0).float()

    forward = mask
    backward = x

    y = backward + (forward - backward).detach()

    return y.sum()


def loss_func(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = flattened_multiband_spectrogram(
        a, {'xs': (64, 16)}, smallest_band_size=512)
    b = flattened_multiband_spectrogram(
        b, {'xs': (64, 16)}, smallest_band_size=512)

    base_loss = torch.abs(a - b).sum()
    return base_loss


def execute_parallel_layer_3d(
        hyper: HyperParameters,
        static: StaticTensors,
        instrument: InstrumentDefinitionTensors3D,
        forces: torch.Tensor,
        tension_modifier: torch.Tensor = None,
        damp_mod: torch.Tensor = None,
        tension_mod: torch.Tensor = None) -> [torch.Tensor, torch.Tensor]:
    """
    The 3D generalization of parallel.py's execute_parallel_layer.

    forces: (batch, n_nodes, N_AXES, n_frames)
    damp_mod/tension_mod: (batch, n_nodes, N_AXES, n_frames) or None
    tension_modifier: (batch, n_nodes, n_samples) or None -- the *previous*
        layer's rendered (already mic-projected, 1D) output; see below for
        how it's broadcast across axes before routing
    """

    if not APPLY_DAMP_AND_TENSION_MOD:
        damp_mod = None
        tension_mod = None

    # route forces per-axis: each axis has its own n_nodes x n_nodes router
    # (instrument.force_router: (batch, n_nodes, n_nodes, N_AXES)), no
    # cross-axis mixing
    forces = torch.einsum('bcat,bcda->bdat', forces, instrument.force_router)

    # instrument.damping: (batch, n_nodes, N_AXES) -- per-axis energy-decay
    # rate, used as-is (no sigmoid squash), exactly like parallel.py's Layer
    d = instrument.damping[..., None].repeat(1, 1, 1, hyper.n_frames)
    if damp_mod is not None:
        d = torch.clamp(d + damp_mod, 0, 1)

    # mass stays a single scalar per node (not 3D): unsqueeze a size-1 axis
    # so it broadcasts across the new N_AXES dim
    mass = instrument.mass[..., None] * hyper.mass_coeff

    if INTEGRATOR == 'control_rate':
        energy = sequential(forces / mass, d)
        energy = interpolate_last_axis(energy, desired_size=hyper.n_samples)

    # instrument.tension: (batch, n_nodes, N_AXES) -- one independent
    # tension (and so pitch) per axis. Modifiers still accumulate in
    # log-space, as in parallel.py.
    tension = instrument.tension[..., None]
    log_modifier = None

    if tension_modifier is not None:
        # the previous layer's rendered output is already a single 1D
        # per-node-per-sample signal (it went through this same mic
        # projection on its own way out) -- broadcast it identically across
        # all N_AXES (via an explicit .expand(), rather than relying on
        # einsum's own implicit broadcasting for a repeated subscript) before
        # applying the (per-axis) tension_router, rather than needing its
        # own axis dimension
        tension_modifier = tension_modifier[:, :, None, :].expand(-1, -1, N_AXES, -1)
        tension_modifier = torch.einsum(
            'bcat,bcda->bdat', tension_modifier, instrument.tension_router)
        log_modifier = tension_modifier

    if tension_mod is not None:
        tm = interpolate_last_axis(tension_mod, desired_size=hyper.n_samples)
        log_modifier = tm if log_modifier is None else log_modifier + tm

    if log_modifier is not None:
        tension = tension * compute_tension(log_modifier)

    if INTEGRATOR == 'sample_rate':
        x3d = sample_rate_oscillator_3d(
            hyper=hyper,
            static=static,
            forces=forces,
            damping=d,
            mass=mass,
            tension=tension,
            excitation_mix=instrument.excitation_mix,
            bow_tension=instrument.bow_tension,
        )
    else:
        x3d = damped_harmonic_oscillator(
            energy=energy,
            time=static.time,
            mass=mass,
            damping=static.damping,
            tension=tension,
            initial_displacement=static.initial_displacement,
            clamp_to_nyquist=CLAMP_OMEGA_TO_NYQUIST,
            min_omega_per_sample=min_omega_per_sample(),
        )

    # project each node's 3D (x, y, z) displacement back down to the single
    # scalar "pickup" signal the rest of this pipeline expects, via the new,
    # learned (and unit-normed, so it's a pure direction) `mics` parameter.
    # From here on, this is identical to parallel.py's execute_parallel_layer.
    x = torch.einsum('bcat,bca->bct', x3d, unit_norm(instrument.mics))

    filt = fft_convolve(x, ensure_last_axis_length(
        unit_norm(instrument.filters), desired_size=hyper.n_samples))
    x = torch.stack([x, filt], dim=-1)

    x = torch.einsum('bctm,bcm->bct', x, instrument.filters_mix)

    x = torch.tanh(x * instrument.gains[..., None])

    # final, scalar (per batch item, not per node) gain stage, applied last
    x = x * instrument.output_gain[..., None]

    return x, forces


class Layer3D(nn.Module):
    def __init__(
            self,
            n_nodes: int,
            n_samples: int,
            control_rate: int,
            filter_size: int,
            n_filter_taps: int = N_FILTER_TAPS,
            tension_exponent_range: Tuple[float, float] = TENSION_EXPONENT_RANGE):

        super().__init__()
        self.n_nodes = n_nodes
        self.n_samples = n_samples
        self.control_rate = control_rate
        self.n_frames = n_samples // control_rate
        self.filter_size = filter_size
        self.n_filter_taps = n_filter_taps

        # static hyperparameter stuff
        self.mass_coeff = 1

        # the oscillator equation's own fixed (never learned) damping/
        # initial-displacement inputs -- see damped_harmonic_oscillator.
        # Filled with the same constant on every one of the N_AXES axes.
        d = torch.zeros(1, self.n_nodes, N_AXES, 1).fill_(1)
        self.register_buffer('d', d)

        _id = torch.zeros(1, self.n_nodes, N_AXES, 1).fill_(1)
        self.register_buffer('_id', _id)

        t = torch.linspace(0, 10, self.n_samples)
        self.register_buffer('t', t)

        # init directly into the physically-plausible tension range,
        # rather than near t_raw=0 i.e. tension=1 -- compute_tension's live
        # `10 ** t` has a self-amplifying gradient, so starting every
        # node/axis many orders of magnitude below where it needs to end up
        # means training has to climb out of that regime before it can even
        # begin to fit a real tension value. One independent tension (and
        # so pitch) per axis, not shared across axes.
        self.t_raw = nn.Parameter(torch.zeros(
            1, self.n_nodes, N_AXES).uniform_(*tension_exponent_range))

        self.m_raw = nn.Parameter(torch.zeros(
            1, self.n_nodes, 1).uniform_(-1, 1))

        # energy-envelope decay rate -- one independent value per axis
        self.damp = nn.Parameter(torch.zeros(
            1, self.n_nodes, N_AXES).uniform_(1e-12, 0.9999))

        self.filt_taps = nn.Parameter(torch.zeros(
            1, self.n_nodes, self.n_filter_taps).uniform_(-0.01, 0.01))
        self.filt_mix = nn.Parameter(torch.zeros(
            1, self.n_nodes, 2).uniform_(-0.01, 0.01))

        # one learned (x, y, z) pickup direction per node, unit-normed at
        # point of use (see execute_parallel_layer_3d) -- projects each
        # node's 3D displacement back down to the single scalar signal the
        # rest of the pipeline (filters, gain, reverb) expects
        self.mics = nn.Parameter(torch.zeros(
            1, self.n_nodes, N_AXES).uniform_(-1, 1))

        # per-axis independent routing: an n_nodes x n_nodes matrix per
        # axis (no cross-axis mixing), each one starting (almost) as the
        # identity, exactly like parallel.py's Layer
        eye = torch.eye(self.n_nodes, self.n_nodes)[:, :, None].repeat(1, 1, N_AXES)
        self.force_router = nn.Parameter(torch.zeros(
            1, self.n_nodes, self.n_nodes, N_AXES).uniform_(-0.01, 0.01) + eye)
        self.tension_router = nn.Parameter(torch.zeros(
            1, self.n_nodes, self.n_nodes, N_AXES).uniform_(-0.01, 0.01) + eye)

        self.gain = nn.Parameter(torch.zeros(1, self.n_nodes).uniform_(0.5, 1.5))
        self.output_gain = nn.Parameter(torch.zeros(1, 1).uniform_(0.5, 1.5))

        self.base_resonance = 0.02
        self.max_resonance = 0.999
        self.diff = (1 - self.base_resonance)

    def total_mass_cost(self):
        return (torch.sigmoid(self.m_raw) * self.mass_coeff).sum()

    def total_tension_cost(self):
        return torch.abs(self.t_raw).sum()

    def total_damp_cost(self):
        damp = self.base_resonance + (torch.sigmoid(self.damp) * self.diff)
        return damp.sum()

    def forward(
            self,
            forces: torch.Tensor,
            tension_modifier: torch.Tensor = None,
            damp_mod: torch.Tensor = None,
            tension_mod: torch.Tensor = None,
            excitation_mix: torch.Tensor = None,
            bow_tension: torch.Tensor = None) -> torch.Tensor:
        """
        excitation_mix: (1, 1, N_AXES, len(EXCITATIONS)) softmax weights, and
        bow_tension: (1, 1, N_AXES, 1), the instrument-wide (per axis)
            excitation shared by every layer
            (LayerController3D.excitation_logits/bow_t_raw); only heard with
            INTEGRATOR == 'sample_rate'
        """

        hyper = HyperParameters(
            n_samples=self.n_samples,
            n_frames=self.n_frames,
            base_resonance=self.base_resonance,
            mass_coeff=self.mass_coeff
        )

        static = StaticTensors(
            time=self.t,
            damping=self.d,
            initial_displacement=self._id
        )

        t = compute_tension(self.t_raw)
        mass = compute_mass(self.m_raw)
        filt = compute_filters(self.filt_taps, self.filter_size)

        instrument = InstrumentDefinitionTensors3D(
            mass=mass,
            tension=t,
            filters=filt,
            filters_mix=self.filt_mix,
            force_router=self.force_router,
            tension_router=self.tension_router,
            damping=self.damp,
            mics=self.mics,
            gains=self.gain,
            output_gain=self.output_gain,
            excitation_mix=excitation_mix,
            bow_tension=bow_tension,
        )

        x, _ = execute_parallel_layer_3d(
            hyper=hyper,
            static=static,
            instrument=instrument,
            forces=forces,
            tension_modifier=tension_modifier,
            damp_mod=damp_mod,
            tension_mod=tension_mod,
        )
        return x


class LayerController3D(nn.Module):
    def __init__(
            self,
            n_layers: int,
            n_nodes: int,
            n_samples: int,
            control_rate: int,
            n_to_keep: int = 1024,
            filter_size: int = 32,
            n_filter_taps: int = 8):

        super().__init__()
        self.n_layers = n_layers
        self.n_nodes = n_nodes
        self.n_samples = n_samples
        self.control_rate = control_rate
        self.n_frames = n_samples // control_rate
        self.n_to_keep = n_to_keep
        self.filter_size = filter_size
        self.n_filter_taps = n_filter_taps

        self.verb = NeuralReverb.from_directory(
            Config.impulse_response_path(), samplerate=22050, n_samples=n_samples)
        self.room_mix = nn.Parameter(torch.zeros(
            1, self.verb.n_rooms).uniform_(-1, 1))
        self.wet_dry_mix = nn.Parameter(torch.zeros(2).uniform_(-0.01, 0.01))

        # the control plane: forces, tension_mod, damp_mod all gain an
        # N_AXES axis, same as every per-node physical property above
        self.forces = nn.Parameter(torch.zeros(
            1, n_nodes, N_AXES, self.n_frames).uniform_(-0.01, 0.01))
        self.damp_mod = nn.Parameter(torch.zeros(
            1, n_nodes, N_AXES, self.n_frames).uniform_(-1, 1))
        self.tension_mod = nn.Parameter(torch.zeros(
            1, n_nodes, N_AXES, self.n_frames).uniform_(-1, 1))

        self.layers: Iterable[Layer3D] = nn.ModuleList([
            Layer3D(
                n_nodes,
                n_samples,
                control_rate,
                filter_size,
                n_filter_taps=n_filter_taps)
            for _ in range(self.n_layers)
        ])
        # only the last layer is mixed into the output; the rest are heard
        # as FM, so start them louder (see FM_LAYER_GAIN_DIRECT)
        if INTEGRATOR == 'sample_rate':
            with torch.no_grad():
                for layer in self.layers[:-1]:
                    layer.gain.mul_(FM_LAYER_GAIN_DIRECT)

        self.mix = nn.Parameter(torch.zeros(
            self.n_layers).uniform_(-0.01, 0.01))

        # one excitation blend and bow frequency per axis, shared by every
        # layer (see EXCITATIONS): logits, starting as an even blend, and a
        # log10 tension somewhere in the nodes' range
        self.excitation_logits = nn.Parameter(torch.zeros(1, 1, N_AXES, len(EXCITATIONS)))
        self.bow_t_raw = nn.Parameter(torch.zeros(
            1, 1, N_AXES, 1).uniform_(*TENSION_EXPONENT_RANGE))

    def excitation_mix(self) -> torch.Tensor:
        """
        (1, 1, N_AXES, len(EXCITATIONS)) excitation weights: the learned
        softmax, or one-hot when pinned with --excitation (see
        FIXED_EXCITATION)
        """
        return resolve_excitation_mix(torch.softmax(self.excitation_logits, dim=-1))

    @property
    def total_params(self):
        return \
            64 + 16 + 16 \
            + sum([count_parameters(x) for x in self.layers]) \
            + self.room_mix.numel() \
            + self.wet_dry_mix.numel() \
            + self.mix.numel()

    def total_mass_cost(self):
        return sum([l.total_mass_cost() for l in self.layers])

    def total_tension_cost(self):
        return sum([l.total_tension_cost() for l in self.layers])

    def total_damp_cost(self):
        return sum([l.total_damp_cost() for l in self.layers])

    def materialize_damping_mod(self):
        dm = self.damp_mod * DAMP_MOD_SCALE
        dm = sparsify(dm, n_to_keep=16, salience=torch.abs(dm))
        return dm

    def materialize_tension_mod(self):
        tm = self.tension_mod * TENSION_MOD_SCALE
        tm = sparsify(tm, n_to_keep=16, salience=torch.abs(tm))
        return tm

    def materialize_forces(
            self,
            forces: torch.Tensor = None,
            do_upsample: bool = True,
            n_to_keep: int = None) -> torch.Tensor:

        if forces is not None:
            f = forces
        else:
            f = self.forces

        f = torch.abs(f)
        f = f - f.mean()
        f = torch.relu(f)

        f = sparsify(f, n_to_keep=n_to_keep or self.n_to_keep)
        return f

    def compression_ratio(self):
        params_per_event = 3
        params = count_parameters(self.layers) + \
            (self.n_to_keep * params_per_event)

        return params / self.n_samples

    def random_forward(self, sum_output: bool = True, n_to_keep: int = None) -> Tuple[torch.Tensor, torch.Tensor]:
        try:
            f = torch.zeros_like(self.forces).uniform_(
                0, self.forces.max().item()) ** 2
            f = sparsify(f, n_to_keep=n_to_keep)
        except:
            f = torch.zeros_like(self.forces).uniform_(0, 1)

        return self.forward(sum_output=sum_output, forces=f, n_to_keep=n_to_keep)

    def forward(
            self,
            sum_output: bool = True,
            forces: torch.Tensor = None,
            n_to_keep: int = None) -> Tuple[torch.Tensor, torch.Tensor]:

        if forces is not None:
            sparse_forces = self.materialize_forces(
                forces, n_to_keep=n_to_keep)
        else:
            sparse_forces = self.materialize_forces(
                self.forces, n_to_keep=n_to_keep)

        dm = self.materialize_damping_mod()
        tension_mod = self.materialize_tension_mod()

        excitation_mix = self.excitation_mix()
        bow_tension = compute_tension(self.bow_t_raw)

        tm = None
        outputs = []
        for i, layer in enumerate(self.layers):

            tm = layer.forward(
                forces=sparse_forces,
                tension_modifier=tm,
                damp_mod=dm,
                tension_mod=tension_mod,
                excitation_mix=excitation_mix,
                bow_tension=bow_tension,
            )
            outputs.append(tm)

        # apply conv reverb
        wet = self.verb.forward(tm, self.room_mix)

        # wet/dry reverb mix
        x = torch.stack([tm, wet], dim=-1)
        x = x * self.wet_dry_mix
        tm = torch.sum(x, dim=-1)

        if sum_output:
            tm = torch.sum(tm, dim=1, keepdim=True)

        return tm, sparse_forces


def overfit_osc_3d(n_nodes: int, n_samples: int, n_layers: int, n_to_keep: int):

    control_rate = 512

    controller = LayerController3D(
        n_layers=n_layers,
        n_nodes=n_nodes,
        n_samples=n_samples,
        control_rate=control_rate,
        n_to_keep=n_to_keep
    ).to(device)

    def logger_factory(collection):

        frce, = conjure.loggers(
            ['forces'],
            SupportedContentType.Spectrogram.value,
            lambda x: x.data.cpu().numpy()[0],
            collection,
            NumpySerializer(),
            NumpyDeserializer()
        )

        rnd,  = conjure.loggers(
            ['random'],
            SupportedContentType.Audio.value,
            encode_audio,
            collection,
            IdentitySerializer(),
            IdentityDeserializer())

        return [frce, rnd]

    def training_loop_hook(
            iteration: int,
            loggers: List[conjure.Conjure],
            model: LayerController3D,
            optim: Optimizer,
            _: torch.Tensor):

        print('N PARAMS', model.total_params)

        rnd_logger = loggers[-1]
        frce_logger = loggers[-2]

        with torch.no_grad():
            rnd, _ = model.random_forward(n_to_keep=4)
            rnd_logger(max_norm(rnd))
            f = model.materialize_forces(do_upsample=False)
            # (1, n_nodes, N_AXES, n_frames) -> (1, n_nodes * N_AXES,
            # n_frames) for the generic Spectrogram logger, which expects a
            # 2D image per batch item -- each node's 3 axes become 3
            # adjacent rows
            f = f.reshape(f.shape[0], -1, f.shape[-1])
            f = f / (f.max() + 1e-12)
            frce_logger(f)

            if INTEGRATOR == 'sample_rate':
                # the learned attack/excitation mixture per axis (softmax of
                # excitation_logits, in EXCITATIONS order: impulse, noise, bow)
                mix = model.excitation_mix().detach().reshape(N_AXES, -1).cpu()
                print(f'excitation_mix (impulse, noise, bow) per axis: {mix.tolist()}')

    def model_eval(model: LayerController3D, _, target: torch.Tensor):

        recon, control_signal = model.forward()

        # if we are "hard" sparsifying, then don't bother with sparsity loss
        sparsity_coeff = 0 if SPARSIFY else 1
        loss = loss_func(target, recon) + (l0_norm(control_signal) * SPARSITY_LOSS_COEFF * sparsity_coeff)
        return recon, loss

    overfit_model(
        n_samples=n_samples,
        model=controller,
        loss_func=loss_func,
        model_eval=model_eval,
        collection_name='parallel_3d',
        logger_factory=logger_factory,
        training_loop_hook=training_loop_hook,
        learning_rate=LEARNING_RATE,
        port=9996
    )


if __name__ == '__main__':

    parser = ArgumentParser()
    parser.add_argument(
        '--integrator', choices=['control_rate', 'sample_rate'], default=INTEGRATOR,
        help='where the oscillators integrate their excitation (see INTEGRATOR)')
    parser.add_argument(
        '--excitation', choices=EXCITATIONS, default=None,
        help='--integrator sample_rate only: pin every axis\' excitation mix to this one '
             'excitation (one-hot) instead of learning it; the bow frequency is still learned '
             '(see FIXED_EXCITATION)')
    args = parser.parse_args()

    # module scope, so this rebinds the global every function reads
    INTEGRATOR = args.integrator
    FIXED_EXCITATION = args.excitation
    if FIXED_EXCITATION is not None and INTEGRATOR != 'sample_rate':
        print(f'warning: --excitation {FIXED_EXCITATION} has no effect without --integrator sample_rate')

    overfit_osc_3d(
        n_nodes=N_NODES,
        n_samples=2 ** 17,
        n_layers=2,
        n_to_keep=N_TO_KEEP)
