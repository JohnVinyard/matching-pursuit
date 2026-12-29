import base64
import glob
import math
import os
import time
import struct
from builtins import enumerate
from dataclasses import dataclass, fields as dataclass_fields, replace
from typing import Iterable, Tuple, Callable, List, Union
from urllib.parse import urlunparse, quote

from conjure import SqliteCollection, SupportedContentType, NumpySerializer, NumpyDeserializer, IdentitySerializer, IdentityDeserializer, loggers, serve_conjure
import numpy as np
from torch import nn

import torch
from torch.nn import functional as F
from random import randint

import conjure
from conjure.logger import encode_audio
from torch.optim import Adam, Optimizer
from config.dotenv import Config
from data.audioiter import AudioIterator
from modules import sparsify, interpolate_last_axis, max_norm
from modules.activation import unit_sine
from modules.anticausal import AntiCausalAnalysis
from modules.decompose import fft_resample
from modules.multibanddict import flattened_multiband_spectrogram, multiband_spectrogram
from modules.normalization import unit_norm
from modules.reverb import NeuralReverb
from modules.transfer import fft_convolve
from modules.upsample import ensure_last_axis_length
from spiking import SpikingModel
from util import device, count_parameters
from util.overfit import overfit_model
from torch.nn.utils.clip_grad import clip_grad_value_, clip_grad_norm_
from torch.nn.utils.weight_norm import weight_norm
from argparse import ArgumentParser

from matplotlib import pyplot as plt
from scipy.optimize import linear_sum_assignment

from util.weight_init import make_initializer
from modules.mp_pointcloud_loss import MPPointCloudLoss, MultibandMatchingPursuit
from modules.texture_loss import TextureLoss
from modules.patch_loss import PatchLoss
from modules.psychoacoustic_loss import PsychoacousticLoss
from sample_rate_dho import impulse_excitation, linear_recurrence, noise_excitation, sawtooth_excitation

Solution = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


WEB_COMPONENTS_VERSION = '0.0.102'

MASS_COEFF = 1
BASE_RESONANCE = 0.02
FORWARD_FORCE = False
CHANNELS = 256

LEARNING_RATE = 1e-4

TENSION_EXPONENT_RANGE = (4.0, 9.0)

# if True, mix together all layers' outputs (scaled by LAYER_MIX, a learned
# per-layer weight) before reverb, instead of using only the last layer's
# output
SUM_LAYER_OUTPUTS = False

# if False (--no-reverb), the wet branch at the end of the chain is dropped:
# no room impulse response convolution, so the output is the (summed) DHO
# output times the dry/wet mix's *dry* weight (and final_gain), exactly as
# with reverb, minus the wet term.  Keeping the learned dry gain means the
# only difference is the rooms, not the output level.  Applies in every
# mode, including the synthetic targets of the self-supervised modes (whose
# parameter loss then also ignores the room terms, and the wet weight).  For
# checking how much the model leans on the rooms' own resonances rather than
# the DHO model.  The reverb modules and room heads are still built (and
# saved), just unused.
USE_REVERB = True

# if True, tension is a combination of fixed tension_dictionary atoms (see
# make_tension_dictionary/compute_tension_from_dictionary); if False, tension
# is produced directly as `compute_tension(raw_scalar)` (10 ** t), the way it
# worked before the dictionary was introduced
USE_TENSION_DICTIONARY = False

# if False, damp_mod and tension_mod are ignored in execute_parallel_layer
# (as if neither were ever passed in), regardless of what any caller
# generates for them. Since all three modes (train, overfit, overfit_direct)
# funnel through execute_parallel_layer, this one flag disables both for all
# of them. Does not affect tension_modifier, the layer-to-layer FM routing.
APPLY_DAMP_AND_TENSION_MOD = True

# InstrumentAutoencoder's self.tension/self.damp heads (ControlSignalCreator
# instances) produce raw, unscaled (post-relu, hard-sparsified) activations
# with no inherent bound.  LayerController.materialize_tension_mod/
# materialize_damping_mod and random_synthetic_control_signals's known
# tension_mod/damp_mod use these same scales, which means: (1) the
# estimated tension_mod/damp_mod self_supervised/self_supervised_only
# compare against known_tension_mod/known_damp_mod (via instrument_param_loss)
# land in the same regime those known values do, instead of being off by
# ~1000x; and (2) execute_parallel_layer's
# `tension = tension * compute_tension(log_modifier)` sees a small,
# physically-reasonable per-step nudge, rather than an unscaled, order-1
# log_modifier that compute_tension's live `10 ** x` would turn into a full
# order-of-magnitude (or worse) multiplicative shock each step.
#
# tension_mod is in decades of tension, i.e. half that of frequency: 0.1 is ~2
# semitones for an activation of 1.  Over 116 synthetic examples (known mods,
# otherwise as random_synthetic_control_signals draws them), the median
# relative change to the spectrogram is 0.5% at 0.001 (~2 cents, the scale
# until 2026-12-26: next to nothing to recover it from), 4% at 0.01, 10% at
# 0.1 and 12% at 0.3.  Checkpoints from before then expect 0.001.
TENSION_MOD_SCALE = 0.1
# damp_mod is added to each node's per-frame decay multiplier.  This is
# negative, and activations are rectified, so the mod can only ever make a
# decay faster, muting a ringing node.  With a positive scale it could only
# lengthen one, and would run into the multiplier's ceiling of 1.  Measured as
# above: 0.01% at 0.001 (the scale until 2026-12-26), 0.4% at 0.3, but 0.8% at
# -0.1 and 2.4% at -0.3.
DAMP_MOD_SCALE = -0.3

# which analysis/encoder architecture InstrumentAutoencoder uses, one of:
#   'unet'        -- UNetAnalysis: the instrument latent comes from the
#                     U-Net's pooled bottleneck (replacing the separate
#                     latents/latents_attn attention-pooling heads), and
#                     cs/tension_mod/damp_mod are derived (via the existing
#                     ControlSignalCreator heads) from the U-Net's final,
#                     full-size decoder output.
#   'conv'        -- Analysis: a dilated AntiCausalAnalysis conv stack (no
#                     self-attention, despite the old flag name USE_UNET_
#                     ENCODER=False implying otherwise); the instrument
#                     latent is pooled from its output via the latents/
#                     latents_attn attention-pooling heads.
#   'transformer' -- TransformerAnalysis: a PyTorch port of
#                     jax_scale_attention.AttentionEncoder -- self-attention
#                     with no plain norm at all, only ScaleAwareNorm
#                     (self-conditioned AdaLN) and QK-norm attention (see
#                     that file's module docstring). Structured like 'conv':
#                     pooled via the same latents/latents_attn heads.
#   'mp'          -- MPAnalysis: matching pursuit, with the frozen
#                     dictionaries at MP_DICT_PATH (--mp-dict-path), turns
#                     the audio into a set of events (a "point cloud"), and
#                     a transformer over those events produces the per-frame
#                     feature map; see jax_mp_set_vae.py for the same idea.
#                     Structured like 'conv': pooled via the same
#                     latents/latents_attn heads.
# 'conv', 'transformer' and 'mp' are otherwise drop-in replacements for each
# other and for 'unet'.  Set by --encoder.
ENCODER_ARCH = 'conv'

# ENCODER_ARCH 'mp' only (see MPAnalysis)
MP_ENCODER_N_LAYERS = 4
MP_ENCODER_N_HEADS = 4
# each frame (and event) only attends to events starting at or after its
# own start, as TRANSFORMER_ANTICAUSAL does for frames.  (Matching pursuit's
# choices are made over the whole clip, so this limits where information
# flows through the network, not what the events themselves depend on.)
MP_ENCODER_ANTICAUSAL = True
# sinusoidal time features, periods of 1 down to 2 ** -(n - 1) clips
MP_ENCODER_TIME_FREQS = 12
# initial value of MPAnalysis's (learned) output gain.  Its features end in a
# LayerNorm (rms 1), ~130x the scale of Analysis's at init (rms ~0.0076), and
# the heads downstream (and INIT_OPERATING_POINT) were tuned on the latter
MP_ENCODER_OUTPUT_GAIN = 0.01

TRANSFORMER_N_LAYERS = 6
TRANSFORMER_N_HEADS = 4
# 'anticausal' (each frame sees itself and what follows, matching Analysis/
# UNetAnalysis's own causality convention) or False (full, unmasked attention)
TRANSFORMER_ANTICAUSAL = True
# 'relative' (absolute level enters nowhere but the returned log_level, so
# features are invariant to a global gain) or 'absolute' (also conditions on
# each frame's absolute level, giving up that invariance)
TRANSFORMER_LEVEL_MODE = 'relative'

# if True (and ENCODER_ARCH is 'conv', 'transformer' or 'mp', so the latents_attn
# attention-pooling head is in use), unit_norm the attention-pooling weights
# (attn) over the time axis before pooling (latents = torch.mean(l * attn,
# dim=-1)) -- keeps the pooled instrument latent's scale independent of
# however large/small latents_attn's raw ControlSignalCreator output happens
# to be, rather than growing or shrinking with it. No effect when
# ENCODER_ARCH is 'unet', since that path has no attn/latents_attn at all.
USE_ATTENTION_NORM = True

N_NODES = 64

# analysis arch
DO_NORM = False


# sparse
SPARSIFY = False
SOFT_SPARSE = False
SPARSITY_LOSS_COEFF = 10
N_TO_KEEP = 128

# soft sparsity (SPARSIFY = False only).  SPARSITY_PENALTY picks the penalty
# on the control signal:
#   'hoyer' -- scale-invariant (L1 / L2 - 1) / (sqrt(N) - 1) per example, in
#              [0, 1]: 0 for a single active element, 1 for a flat signal.
#              Rewards concentrating the same energy in fewer elements, but
#              not shrinking everything, so the level is left to the recon
#              loss and can't be traded into force_router / gains.  On a
#              different scale than 'l0': retune SPARSITY_LOSS_COEFF.
#   'l0'    -- the original: counts active elements, but its gradient is a
#              constant (L1-like) downward push on every element.
SPARSITY_PENALTY = 'hoyer'
# the control head's rectifier (SPARSIFY = False only): a hard relu forward,
# but backward as a leaky relu with this slope, so units that have gone
# negative still get the reconstruction gradient and can come back.  0 is a
# plain relu; None disables rectification (signed control signal, as before).
STE_RELU_SLOPE = 0.05

# diagnostic-only, imperfect by design: when True, max_norm is applied to
# recon/synth/synth_recon (but not the real/synthetic *targets* they're
# compared against for the loss, apart from synthetic_audio itself, which
# also gets max_norm'd here since -- unlike the real AudioIterator batch,
# which already comes in max_norm'd -- it's never normalized at
# synthesis time) immediately before computing loss_func, so the
# reconstruction loss only ever sees peak-normalized signals on both sides.
# If this noticeably shrinks the loss (or stabilizes/improves training),
# that's a sign the model was mostly struggling to match overall loudness,
# rather than shape/structure.
MAX_NORM_BEFORE_LOSS = False

# weight on the auxiliary "information" loss (see information_loss), which
# asks the target/recon spectrogram residual to have less energy, and more so
# the more structured (less like uniform noise) it is.  It's relative to the
# target's energy, so ~1 at silence, while dense_loss is a sum (~1e4): this
# needs to be large to matter.  0 disables it entirely.
INFORMATION_COEFF = 0
# what the residual's energy costs when it's perfectly noise-like, relative
# to the 1 more it costs when it's perfectly structured (all in one cell).
# 0: noise-like residuals are free; large: just a relative L1 loss
INFORMATION_NOISE_COST = 0.1

FILTER_SIZE = 256

# number of directly-defined/learned filter taps -- the actual filter
# (FILTER_SIZE long) is reached via FFT upsampling (see compute_filters),
# never learned directly at full size. Since FFT upsampling only ever
# populates the lowest N_FILTER_TAPS // 2 + 1 frequency bins and leaves the
# rest structurally at zero, it's impossible for the resulting filter to
# contain energy above that cutoff -- i.e. it is guaranteed low-pass,
# matching how low-pass response dominates passive physical systems -- while
# also cutting the number of parameters way down from FILTER_SIZE.
N_FILTER_TAPS = 64

# clamp the oscillator's angular frequency below Nyquist in
# damped_harmonic_oscillator (ported from jax_ae.py's own version of this
# function). Without it, tension (and so omega) is otherwise unbounded
# above, and an oscillator running above Nyquist doesn't just sound
# implausibly high-pitched -- it aliases, folding back down into the
# audible range, which is a worse failure mode than simply capping the
# frequency.
CLAMP_OMEGA_TO_NYQUIST = True

# the lowest frequency a node can ring at, in Hz at 22050 Hz (the rate the
# web demo and share links assume).  omega = sqrt(|tension - x ** 2|), with
# x = damping / (2 * mass), is exactly 0 wherever tension == x ** 2 -- which
# FM, sweeping tension every sample, crosses easily once a small mass makes
# x ** 2 ~ tension -- and there both the output's x / omega term and sqrt's
# gradient are infinite, so the forward pass and every gradient go NaN.
# Flooring omega here keeps both finite (x / omega <= x / floor) and, being
# a clamp, just zeroes omega's gradient below it.  20 Hz is below anything
# audible as pitch, so it shouldn't change how working nodes sound.
MIN_OMEGA_HZ = 20.

# overflow guard for tension (and the bow's tension): every `10 ** t` goes
# through soft_ceiling first, which caps the exponent smoothly at
# TENSION_CEILING_MARGIN decades above the tension whose frequency is
# Nyquist (see tension_ceiling).  compute_omega already caps frequency at
# Nyquist (and sawtooth_excitation the bow's), so anything over Nyquist
# sounds the same -- a margin of 3 decades also keeps tension >> the x ** 2
# term in compute_omega (x <= 1 / (2 * 1e-5), the mass floor), so the forward
# pass is unchanged wherever it wasn't already overflowing, while
# float32's 10 ** 38.5 stays out of reach: without it, layer-to-layer FM
# (tension *= 10 ** routed previous-layer output) overflows once a layer's
# output_gain drifts to ~40, which NaNs the backward pass while the loss
# still looks fine.  SHARPNESS: how quickly the cap takes over -- the exponent
# is lowered by log(1 + e ** (-SHARPNESS * decades below the ceiling)) /
# SHARPNESS: ~1e-11 decades 3 below (exactly 0 in float32 for tensions in
# TENSION_EXPONENT_RANGE), ~0.09 at the ceiling; above it, the gradient fades
# by e ** -SHARPNESS per decade
TENSION_CEILING_MARGIN = 3.
TENSION_CEILING_SHARPNESS = 8.
MIN_OMEGA_SAMPLERATE = 22050

# where the oscillators' excitation is integrated (--integrator):
#   'control_rate' -- `sequential` leaky-integrates the forces into an
#                     envelope at control rate, which is linearly
#                     interpolated to audio rate and multiplied by a
#                     sinusoid (damped_harmonic_oscillator).  Anything in
#                     the drive faster than the control rate is lost.
#   'sample_rate'  -- each node is a true resonator, run at audio rate as a
#                     parallel scan (see sample_rate_oscillator and
#                     sample_rate_dho.py): damping and tension (including
#                     the routed, audio-rate FM) apply per sample, and the
#                     drive is a learned mix of audio-rate excitations (see
#                     EXCITATIONS).
#                     Same parameters, same output form, so the two can be
#                     A/B'd directly.
INTEGRATOR = 'sample_rate'

# 'sample_rate' only: the excitations the (routed) control-rate forces can
# drive each node with.  Which one -- or what blend -- is no longer a CLI
# choice: it's part of the instrument, learned like every other instrument
# parameter.  Both the blend and the bow frequency are ONE value for the
# whole instrument, shared by every node of every layer
# (InstrumentAutoencoder.excitation_mix / to_bow_tension, from the latent;
# LayerController.excitation_logits / bow_t_raw in overfit_direct), to
# match the web demo, which has a single, global excitation mode and a
# single bow (pulse) rate, and couldn't emulate per-node ones.
# instrument.excitation_mix holds the softmax weights over:
#   'impulse' -- a strike at the start of each control frame (struck/plucked)
#   'noise'   -- white noise under the same forces, linearly interpolated
#                (blown, the forces as breath pressure).  The resonator
#                band-limits it around each node's (modulated) frequency.
#   'bow'     -- a sawtooth (stick-slip) at the instrument's bow frequency
#                (instrument.bow_tension), under the same forces as bow
#                pressure (bowed/scraped).  Its harmonics excite whichever
#                nodes they land near.
# Noise and bow are scaled so one control frame of either carries the same
# energy as one strike of the same force (see sample_rate_oscillator), so
# the softmax weights trade off like-for-like.  With --integrator
# control_rate none of this is heard: that path only integrates an envelope.
# Share links (v3) carry both, and the web demo's 'resonator' engine
# reproduces all three excitations: a press strikes, holding drives noise
# and bow (see encode_share_state_url).
EXCITATIONS = ('impulse', 'noise', 'bow')

# --excitation: None (the default) learns the mixture as described above;
# one of EXCITATIONS instead pins it to that one excitation (a one-hot mix),
# to hear each in isolation.  The bow frequency is still learned either way,
# and share links carry the pinned mix.
FIXED_EXCITATION = None


def resolve_excitation_mix(mix: torch.Tensor) -> torch.Tensor:
    """
    `mix` (softmax weights, last dim len(EXCITATIONS)), or, with
    FIXED_EXCITATION set, a one-hot mix of the same shape selecting it
    (cutting the learned weights out of the graph entirely)
    """
    if FIXED_EXCITATION is None:
        return mix
    one_hot = torch.zeros_like(mix).detach()
    one_hot[..., EXCITATIONS.index(FIXED_EXCITATION)] = 1
    return one_hot

# if True, InstrumentAutoencoder starts each hypernetwork head at a plausible
# operating point (see InstrumentHyperNetwork.init_operating_point), by
# setting its bias, rather than at ~0.  At init the encoder's latent is
# tiny (rms ~1e-4), so every head outputs ~its bias, and init_func zeroes
# them all: gains, output gains, filter/noise/bow mixes, routers, wet/dry and
# mass all start at ~1e-5, the output at ~1e-19, and most gradients below
# Adam's eps (1e-8), where Adam's steps shrink to nothing -- layer 0's
# exactly zero.  (to_tension's bias was already set this way.)
INIT_OPERATING_POINT = True

# Every layer but the last is heard only as FM on the next layer's tension
# (unless SUM_LAYER_OUTPUTS), through tanh(x * gains) * output_gain and an
# identity tension_router.  At init the drive is small (the untrained
# encoder's forces peak ~0.005, Layer's directly-optimized ones ~0.01), so
# with gains ~1 that output -- the FM depth, in log10 units of tension --
# peaks at only ~0.02-0.08, and with --integrator sample_rate those layers'
# gradients are 1e3-1e5x smaller than the last layer's.  So, with that
# integrator, their gains start FM_LAYER_GAIN times higher, U(0.5, 1.5) *
# FM_LAYER_GAIN: at 15, peak FM is ~0.25 log10.  Not with control_rate:
# there FM moves omega * t directly, so the earlier layers' tension
# gradients are already larger than the last layer's, and the boost made a
# 40-step check train worse (51% of the starting loss vs 32%).  The tanh still bounds the output, so the most FM
# a layer can apply (~output_gain, i.e. ~1 log10) is unchanged.  1 turns it
# off.  (jax_ae.ParallelGenerator's equivalent fix sets its tension router
# and output gain instead: there those, not the drive, were the small terms.)
FM_LAYER_GAIN = 15.
# the same, for overfit_direct's Layers, whose initial drive is ~10x
# smaller still (FM peak ~0.002 at gains ~1): 150 puts it at ~0.27 log10
FM_LAYER_GAIN_DIRECT = 150.


# if True, compute_damping's sigmoid interpolates log(1 - damping), the (log)
# fraction of amplitude lost per control frame, rather than damping itself.  With
# 512-sample frames, 0.99 -> 0.999 is a ~2s -> ~20s decay, but only 1% of the
# linear range: a raw value of 0 gives 0.51, and 0.99 and 0.999 sit out at
# ~4.6 and ~7.1, a long way to travel at LEARNING_RATE.  In log space 0 gives
# 0.986, and 0.95, 0.99 and 0.999 are at ~-0.6, ~0.15 and ~1.4.  The range
# is the same either way, but a raw value doesn't mean the same damping, so
# checkpoints trained with one setting need that same setting.
LOG_SPACE_DAMPING = True
# the longest resonance is this fraction of (1 - base_resonance) below 1
MIN_DAMPING_LOSS = 2e-4


def compute_damping(x: torch.Tensor, base_resonance: float) -> torch.Tensor:
    """
    unbounded x -> the per-control-frame decay multiplier, increasing in x,
    from base_resonance to 1 - (1 - base_resonance) * MIN_DAMPING_LOSS (see
    LOG_SPACE_DAMPING)
    """
    diff = 1 - base_resonance
    u = torch.sigmoid(x)
    if LOG_SPACE_DAMPING:
        return 1 - diff * torch.exp(u * math.log(MIN_DAMPING_LOSS))
    return base_resonance + u * diff * (1 - MIN_DAMPING_LOSS)


def compute_tension(t: torch.Tensor) -> torch.Tensor:
    return 10**t


def synthetic_dt(n_samples: int) -> float:
    """
    the synthetic time step per sample: every model's `time` buffer is
    torch.linspace(0, 10, n_samples)
    """
    return 10 / (n_samples - 1)


def tension_ceiling(dt: float, nyquist_fraction: float = 0.95) -> float:
    """
    the soft_ceiling for log10 tension: TENSION_CEILING_MARGIN decades above
    the tension whose omega (sqrt(tension), radians per synthetic time unit)
    is nyquist_fraction of Nyquist (pi / dt) -- 0.95 for nodes, as
    compute_omega; 1.0 for the bow, as sawtooth_excitation
    """
    return 2 * math.log10(nyquist_fraction * math.pi / dt) + TENSION_CEILING_MARGIN


def ceiling_overshoot(x: torch.Tensor, ceiling: float, sharpness: float = TENSION_CEILING_SHARPNESS) -> torch.Tensor:
    """
    softplus(sharpness * (x - ceiling)) / sharpness: ~0 well below the
    ceiling (underflowing to exactly 0 relative to x), ~x - ceiling above
    """
    return F.softplus(x - ceiling, beta=sharpness)


def soft_ceiling(x: torch.Tensor, ceiling: float, sharpness: float = TENSION_CEILING_SHARPNESS) -> torch.Tensor:
    """
    a smooth min(x, ceiling): x well below (exactly, in floating point --
    unlike the equivalent ceiling - softplus(ceiling - x), which rounds x),
    -> ceiling above, with a gradient that fades (as sigmoid(sharpness *
    (ceiling - x))) rather than vanishing outright
    """
    return x - ceiling_overshoot(x, ceiling, sharpness)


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
    the entire experiment.
    """
    time: torch.Tensor
    damping: torch.Tensor
    initial_displacement: torch.Tensor


@dataclass
class PerformanceTensors:
    """
    Tensors that represent actions from something with agency, like a human
    performer
    """
    forces: torch.Tensor
    damp_mod: torch.Tensor
    tension_mod: torch.Tensor


@dataclass
class InstrumentDefinitionTensors:
    """
    Tensors representing the physical properties of a subset of a physical
    object
    """
    mass: torch.Tensor
    tension: torch.Tensor
    filters: torch.Tensor
    filters_mix: torch.Tensor
    force_router: torch.Tensor
    tension_router: torch.Tensor
    damping: torch.Tensor
    gains: torch.Tensor
    output_gain: torch.Tensor
    # see EXCITATIONS.  Both are one value for the whole instrument, shared
    # across layers, so they're set by whoever owns the whole instrument
    # (InstrumentAutoencoder, LayerController), not by each layer's
    # hypernetwork:
    # softmax weights over EXCITATIONS, (batch, 1, 3)
    excitation_mix: torch.Tensor = None
    # the bow frequency, as a real-space tension (omega ** 2, in the same
    # units as `tension`), (batch, 1, 1)
    bow_tension: torch.Tensor = None

    def display_shapes(self):
        print(f'''
            {self.mass.shape}
            {self.tension.shape}
            {self.filters.shape}
            {self.filters_mix.shape}
            {self.force_router.shape}
            {self.tension_router.shape}
            {self.damping.shape}
            {self.excitation_mix.shape}
            {self.bow_tension.shape}
            {self.output_gain.shape}
        ''')


class ParameterGenerator(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
            
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.scale = nn.Parameter(torch.zeros(1).fill_(1))

        ln1 = weight_norm(nn.Linear(in_channels, out_channels))
        self.ln1 = ln1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ln1(x)
        return x * self.scale


class Analysis(nn.Module):
    def __init__(self, n_samples: int, frame_size: int, channels: int):
        super().__init__()
        self.n_samples = n_samples
        self.frame_size = frame_size
        self.window_size = self.frame_size * 4
        self.channels = channels
        self.n_coeffs = self.window_size // 2 + 1

        
        self.network = AntiCausalAnalysis(
            self.n_coeffs,
            channels,
            kernel_size=2,
            dilations=[1, 2, 4, 8, 16, 32, 1],
            do_norm=DO_NORM,
            pos_encodings=False,
            with_activation_norm=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        spec = stft(x, ws=self.window_size, step=self.frame_size, pad=True).view(
            batch, -1, self.n_coeffs).permute(0, 2, 1)


        x = self.network(spec)
        return x


class UNetAnalysis(nn.Module):
    """
    Alternate encoder to Analysis (see ENCODER_ARCH): a 1D U-Net over
    the same STFT-magnitude representation Analysis consumes. Exposes two
    outputs instead of one: a pooled bottleneck (the instrument latent,
    replacing the separate latents/latents_attn attention-pooling heads)
    and a full-size decoder output (the same role Analysis's own output
    plays -- still run through the existing ControlSignalCreator heads for
    cs/tension_mod/damp_mod).
    """

    def __init__(self, n_samples: int, frame_size: int, channels: int, depth: int = 4):
        super().__init__()
        self.n_samples = n_samples
        self.frame_size = frame_size
        self.window_size = self.frame_size * 4
        self.channels = channels
        self.n_coeffs = self.window_size // 2 + 1
        self.depth = depth

        self.proj = weight_norm(nn.Conv1d(self.n_coeffs, channels, 1, 1, 0))

        self.down = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, 4, stride=2, padding=1))
            for _ in range(depth)
        ])
        self.upsample = nn.ModuleList([
            weight_norm(nn.ConvTranspose1d(channels, channels, 4, stride=2, padding=1))
            for _ in range(depth)
        ])
        self.up_proj = nn.ModuleList([
            weight_norm(nn.Conv1d(channels * 2, channels, 3, 1, 1))
            for _ in range(depth)
        ])

        # gated by DO_NORM (see forward) -- matches AntiCausalBlock's own
        # do_norm-gated BatchNorm1d convention, so the one flag controls
        # normalization in both encoders
        self.down_norms = nn.ModuleList([nn.BatchNorm1d(channels) for _ in range(depth)])
        self.up_norms = nn.ModuleList([nn.BatchNorm1d(channels) for _ in range(depth)])

        # the "final dense full-sized output layer" -- cs/tension_mod/damp_mod
        # are derived from this, via the existing ControlSignalCreator heads
        self.final = weight_norm(nn.Conv1d(channels, channels, 1, 1, 0))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch = x.shape[0]
        spec = stft(x, ws=self.window_size, step=self.frame_size, pad=True).view(
            batch, -1, self.n_coeffs).permute(0, 2, 1)

        x = self.proj(spec)

        skips = []
        for down, norm in zip(self.down, self.down_norms):
            skips.append(x)
            x = F.silu(down(x))
            if DO_NORM:
                x = norm(x)

        # pooled bottleneck -> the instrument latent
        bottleneck = torch.mean(x, dim=-1)

        for upsample, up_proj, norm, skip in zip(self.upsample, self.up_proj, self.up_norms, reversed(skips)):
            x = F.silu(upsample(x))
            # strided conv/deconv lengths don't always divide n_frames
            # exactly; align defensively rather than assume exact arithmetic
            x = ensure_last_axis_length(x, desired_size=skip.shape[-1])
            x = torch.cat([x, skip], dim=1)
            x = F.silu(up_proj(x))
            if DO_NORM:
                x = norm(x)

        x = self.final(x)

        return bottleneck, x


# --- TransformerAnalysis: PyTorch port of jax_scale_attention.py --------
#
# See that file's module docstring for the full rationale. In short: a
# self-attention encoder for real-valued, wide-dynamic-range input, whose
# only normalization is ScaleAwareNorm -- a self-conditioned AdaLN where
# each token is RMS-normalized and the log of the RMS it divided out is
# Fourier-embedded and used (with an optional conditioning vector) to
# predict the normalized token's scale/shift -- and QK-norm attention,
# where queries/keys are RMS-normalized per head (with a learned gain), so
# attention logits stay bounded regardless of the stream's scale.

# frames are floored this far (in energy; -80 dB) below the loudest frame
# they can see; see TransformerAnalysis.forward
RELATIVE_FLOOR = 1e-8


def fourier_embed(s: torch.Tensor, lo: float, hi: float, n_freqs: int) -> torch.Tensor:
    """
    Embed `s` (any shape), clipped to [lo, hi] and rescaled to [-1, 1], as
    (..., 2 * n_freqs + 1): itself, then sines and cosines at octave-spaced
    frequencies (the finest resolving ~(hi - lo) / 2 ** (n_freqs + 1)).
    """
    u = (torch.clamp(s, lo, hi) - (hi + lo) / 2) / ((hi - lo) / 2)
    freqs = (2.0 ** torch.arange(n_freqs, device=s.device, dtype=s.dtype)) * math.pi
    angles = u[..., None] * freqs
    return torch.cat([u[..., None], torch.sin(angles), torch.cos(angles)], dim=-1)


def rms(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.sqrt(torch.mean(x ** 2, dim=-1) + eps)


def rotary(x: torch.Tensor, base: float = 10000.) -> torch.Tensor:
    """
    Rotary position embedding, over the second-to-last axis (the token/time
    axis). x: (..., n_tokens, n_heads, head_dim), head_dim even.
    """
    n, h, d = x.shape[-3:]
    freqs = base ** (-torch.arange(0, d, 2, device=x.device, dtype=x.dtype) / d)
    angles = torch.arange(n, device=x.device, dtype=x.dtype)[:, None] * freqs[None, :]
    cos, sin = torch.cos(angles)[:, None, :], torch.sin(angles)[:, None, :]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).reshape(x.shape)


class ScaleAwareNorm(nn.Module):
    """
    Self-conditioned AdaLN. For one token x (..., dim):

        r = rms(x)
        gamma, beta = to_mod([fourier(log r), cond])
        returns (x / r) * (1 + gamma) + beta

    `to_mod` is zero-initialized, so this starts out as a plain RMSNorm.
    """

    def __init__(self, dim: int, cond_dim: int, n_freqs: int = 6, lo: float = -8., hi: float = 8.):
        """lo, hi: the range of log rms the embedding resolves (clipped outside)"""
        super().__init__()
        self.n_freqs, self.lo, self.hi = n_freqs, lo, hi
        self.to_mod = nn.Linear(2 * n_freqs + 1 + cond_dim, 2 * dim)
        nn.init.zeros_(self.to_mod.weight)
        nn.init.zeros_(self.to_mod.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """x: (..., dim); cond: (..., cond_dim), may be empty on the last axis"""
        r = rms(x)
        emb = fourier_embed(torch.log(r), self.lo, self.hi, self.n_freqs)
        gamma, beta = self.to_mod(torch.cat([emb, cond], dim=-1)).chunk(2, dim=-1)
        return (x / r[..., None]) * (1 + gamma) + beta


class QKNormAttention(nn.Module):
    """
    Multi-head self-attention with QK-norm: queries and keys are
    RMS-normalized per head (with a learned gain), so the attention logits
    are bounded by a learned per-head temperature, whatever the scale of
    the tokens. Values are not normalized, so they can still carry
    magnitude.
    """

    def __init__(self, dim: int, n_heads: int, pair_dim: int):
        super().__init__()
        if dim % n_heads != 0 or (dim // n_heads) % 2 != 0:
            raise ValueError('dim must split into n_heads heads of even size')
        head_dim = dim // n_heads
        self.n_heads = n_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.q_gain = nn.Parameter(torch.ones(head_dim))
        self.k_gain = nn.Parameter(torch.ones(head_dim))
        # unit-RMS q and k have a dot product of up to head_dim, so start at
        # the usual 1 / sqrt(head_dim) scaling
        self.log_temperature = nn.Parameter(torch.full((n_heads,), -0.5 * math.log(head_dim)))
        # per-head attention bias from the pairwise level-difference
        # embedding; zero at init
        self.level_bias = nn.Parameter(torch.zeros(n_heads, pair_dim))

    def forward(self, x: torch.Tensor, mask: torch.Tensor, pair: torch.Tensor) -> torch.Tensor:
        """
        x: (b, n_tokens, dim)
        mask: (n_tokens, n_tokens), True where query i may attend to key j
        pair: (b, n_tokens, n_tokens, pair_dim), embedded level differences
        """
        b, n, dim = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (t.view(b, n, self.n_heads, -1) for t in (q, k, v))

        q = rotary(q / rms(q)[..., None] * self.q_gain)
        k = rotary(k / rms(k)[..., None] * self.k_gain)

        logits = torch.einsum('bihd,bjhd->bhij', q, k) * torch.exp(self.log_temperature)[None, :, None, None]
        logits = logits + torch.einsum('bijf,hf->bhij', pair, self.level_bias)
        logits = logits.masked_fill(~mask[None, None], float('-inf'))
        weights = torch.softmax(logits, dim=-1)
        y = torch.einsum('bhij,bjhd->bihd', weights, v).reshape(b, n, dim)
        return self.out(y)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, cond_dim: int, pair_dim: int):
        super().__init__()
        self.norm1 = ScaleAwareNorm(dim, cond_dim)
        self.attention = QKNormAttention(dim, n_heads, pair_dim)
        self.norm2 = ScaleAwareNorm(dim, cond_dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(
            self, x: torch.Tensor, cond: torch.Tensor,
            mask: torch.Tensor, pair: torch.Tensor) -> torch.Tensor:
        """x: (b, n_tokens, dim), the residual stream; cond: (b, n_tokens, cond_dim)"""
        x = x + self.attention(self.norm1(x, cond), mask, pair)
        return x + self.mlp(self.norm2(x, cond))


class TransformerAnalysis(nn.Module):
    """
    Alternate encoder to Analysis/UNetAnalysis (see ENCODER_ARCH): a PyTorch
    port of jax_scale_attention.AttentionEncoder. Structured like Analysis
    (not UNetAnalysis): returns a per-frame feature map, pooled into the
    instrument latent by the existing latents/latents_attn attention-pooling
    heads (see InstrumentAutoencoder), rather than exposing its own pooled
    bottleneck. Also returns each frame's absolute log level (clipped to
    [level_lo, level_hi]), unused by InstrumentAutoencoder today but kept
    for parity with the jax original and potential future use (e.g. a
    magnitude/loudness head that needs the level the per-frame RMS
    normalization below removes).
    """

    def __init__(
            self, n_samples: int, frame_size: int, channels: int,
            n_layers: int = 6, n_heads: int = 4, anticausal: bool = True,
            level_mode: str = 'relative', n_level_freqs: int = 6,
            level_lo: float = -14., level_hi: float = 6.):
        super().__init__()
        if level_mode not in ('relative', 'absolute'):
            raise ValueError(f'unknown level_mode {level_mode}')
        self.n_samples = n_samples
        self.frame_size = frame_size
        self.window_size = frame_size * 4
        self.channels = channels
        self.n_coeffs = self.window_size // 2 + 1
        self.anticausal = anticausal
        self.level_mode = level_mode
        self.n_level_freqs = n_level_freqs
        self.level_lo, self.level_hi = level_lo, level_hi

        embed_dim = 2 * n_level_freqs + 1
        cond_dim = embed_dim * (2 if level_mode == 'absolute' else 1)
        self.in_proj = nn.Linear(self.n_coeffs, channels)
        self.level_proj = nn.Linear(cond_dim, channels)
        self.blocks = nn.ModuleList([
            TransformerBlock(channels, n_heads, cond_dim, embed_dim)
            for _ in range(n_layers)
        ])
        self.final_norm = ScaleAwareNorm(channels, cond_dim)

    def _embed(self, s: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
        return fourier_embed(s, lo, hi, self.n_level_freqs)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (batch, 1, n_samples), unnormalized
        returns: features (batch, channels, n_frames), and each frame's
            absolute log level (batch, n_frames), clipped to [level_lo, level_hi]
        """
        batch = x.shape[0]
        spec = stft(x, ws=self.window_size, step=self.frame_size, pad=True).view(
            batch, -1, self.n_coeffs)
        n = spec.shape[1]
        energy = torch.mean(spec ** 2, dim=-1)

        if self.anticausal:
            # each frame sees itself and what follows, as in Analysis/UNetAnalysis
            mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=x.device))
            peak, _ = torch.cummax(energy.flip(-1), dim=-1)
            peak = peak.flip(-1)
            # the mean energy of each frame's visible context: it and what follows
            cum = torch.cumsum(energy.flip(-1), dim=-1).flip(-1)
            counts = torch.arange(n, 0, -1, device=x.device, dtype=energy.dtype)
            visible = cum / counts
        else:
            mask = torch.ones(n, n, dtype=torch.bool, device=x.device)
            peak = energy.max(dim=-1, keepdim=True).values.expand(-1, n)
            visible = energy.mean(dim=-1, keepdim=True).expand(-1, n)

        # floor each frame's energy RELATIVE_FLOOR below the loudest frame it
        # can see, rather than at an absolute value, so the floor scales with
        # gain and relative levels (silence included) are exactly
        # gain-invariant, and depend on nothing a frame can't see
        floor = peak * RELATIVE_FLOOR + 1e-30
        energy = energy + floor
        log_level = 0.5 * torch.log(energy)
        log_visible = 0.5 * torch.log(visible + floor)
        rel_lo = 0.5 * math.log(RELATIVE_FLOOR) - 1

        # each frame's level relative to its visible context (at most
        # log(n) / 2: the context includes the frame itself)
        cond = self._embed(log_level - log_visible, rel_lo, 0.5 * math.log(n))
        if self.level_mode == 'absolute':
            cond = torch.cat([self._embed(log_level, self.level_lo, self.level_hi), cond], dim=-1)
        # pairwise level differences, key j minus query i
        pair = self._embed(log_level[:, None, :] - log_level[:, :, None], rel_lo, -rel_lo)

        h = self.in_proj(spec / torch.sqrt(energy)[..., None]) + self.level_proj(cond)

        for block in self.blocks:
            h = block(h, cond, mask, pair)

        h = self.final_norm(h, cond)
        return h.permute(0, 2, 1), torch.clamp(log_level, self.level_lo, self.level_hi)


# --- MPAnalysis: matching pursuit events -> transformer -> frames -------

class EventAttentionBlock(nn.Module):
    """
    Pre-LN (cross- or self-) attention, then an MLP.  Keys always include a
    learned "null" token, so a query whose mask hides every event (e.g.
    the last frames, when anticausal, or a silent clip) still attends to
    something.
    """

    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError('dim must be divisible by n_heads')
        self.n_heads = n_heads
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.null = nn.Parameter(torch.zeros(1, 1, dim))
        self.to_q = nn.Linear(dim, dim)
        self.to_kv = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, dim)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, q: torch.Tensor, kv: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        q: (b, n_q, dim), the residual stream; kv: (b, n_kv, dim)
        mask: (b, n_q, n_kv), True where query i may attend to key j
        """
        b, n_q, dim = q.shape
        hkv = torch.cat([self.null.expand(b, -1, -1), self.norm_kv(kv)], dim=1)
        mask = torch.cat([torch.ones(b, n_q, 1, dtype=torch.bool, device=q.device), mask], dim=-1)

        heads = lambda t: t.view(b, t.shape[1], self.n_heads, -1).transpose(1, 2)
        k, v = self.to_kv(hkv).chunk(2, dim=-1)
        y = F.scaled_dot_product_attention(
            heads(self.to_q(self.norm_q(q))), heads(k), heads(v), attn_mask=mask[:, None])
        q = q + self.out(y.transpose(1, 2).reshape(b, n_q, dim))
        return q + self.mlp(self.norm_mlp(q))


def time_features(t: torch.Tensor, n_freqs: int) -> torch.Tensor:
    """t: (...,), in clips -> (..., 2 * n_freqs), sinusoids with periods 1, 1/2, ... 2 ** -(n_freqs - 1)"""
    angles = 2 * math.pi * t[..., None] * (2. ** torch.arange(n_freqs, device=t.device, dtype=t.dtype))
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class MPAnalysis(nn.Module):
    """
    Alternate encoder (see ENCODER_ARCH): the input is sparse-coded with
    multiband matching pursuit, using the frozen dictionaries at
    MP_DICT_PATH (no gradients; it's preprocessing), and every event
    becomes a token:

          embedding of (band, atom index)
        + projection of Fourier features of the event's start time (as a
          fraction of the clip, so comparable across bands)
        + projection of (log |amplitude|, sign(amplitude))

    A transformer over the events (no sequence order; time is only known
    through the features), then one query per frame, built from the same
    time features of the frame's start, cross-attends to the events.
    Returns a per-frame feature map, like Analysis, pooled into the
    instrument latent by InstrumentAutoencoder's latents/latents_attn heads.
    Events that removed nothing (|amp| ~ 0) are masked out.
    """

    def __init__(
            self, n_samples: int, frame_size: int, channels: int, dict_path: str,
            n_layers: int = 4, n_heads: int = 4, anticausal: bool = True, n_time_freqs: int = 12,
            output_gain: float = 0.01):
        super().__init__()
        self.n_samples = n_samples
        self.n_frames = n_samples // frame_size
        self.anticausal = anticausal
        self.n_time_freqs = n_time_freqs

        # a plain object, not a module: the dictionaries are frozen, live on
        # `device`, and are re-read from dict_path rather than checkpointed
        self.mp = MultibandMatchingPursuit(dict_path, n_samples, device)
        print(f'MPAnalysis: {dict_path}, {len(self.mp.bands)} bands, {self.mp.n_steps} events per band '
              f'({len(self.mp.bands) * self.mp.n_steps} per clip), {self.n_frames} frames')

        self.atom_embedding = nn.Embedding(len(self.mp.bands) * self.mp.n_atoms, channels)
        self.time_proj = nn.Linear(2 * n_time_freqs, channels)
        self.amp_proj = nn.Linear(2, channels)
        self.blocks = nn.ModuleList([EventAttentionBlock(channels, n_heads) for _ in range(n_layers)])
        self.query = nn.Parameter(torch.zeros(1, 1, channels))
        self.cross = EventAttentionBlock(channels, n_heads)
        self.out_norm = nn.LayerNorm(channels)
        self.output_gain = nn.Parameter(torch.full((1,), output_gain))

    @torch.no_grad()
    def events(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: (batch, 1, n_samples)
        returns: token ids, start times (in clips) and amplitudes, each (batch, n_bands * n_steps)
        """
        ids, times, amps = [], [], []
        for k, (band, xb) in enumerate(zip(self.mp.bands, self.mp.decompose(x.detach()))):
            a, p, amp = self.mp.encode(k, xb, paired=False)
            ids.append(a + k * self.mp.n_atoms)
            times.append(p.float() / band.size)
            amps.append(amp)
        return torch.cat(ids, dim=1), torch.cat(times, dim=1), torch.cat(amps, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, 1, n_samples) -> features (batch, channels, n_frames)"""
        batch = x.shape[0]
        ids, times, amps = self.events(x)
        valid = torch.abs(amps) > 1e-8

        # log |amp| is roughly in [-14, 2]; the scale just keeps it near unit range
        amp_feat = torch.stack([torch.log(torch.abs(amps) + 1e-6) / 4., torch.sign(amps)], dim=-1)
        h = self.atom_embedding(ids) \
            + self.time_proj(time_features(times, self.n_time_freqs)) \
            + self.amp_proj(amp_feat)

        mask = valid[:, None, :].expand(-1, h.shape[1], -1)
        if self.anticausal:
            mask = mask & (times[:, None, :] >= times[:, :, None])
        for block in self.blocks:
            h = block(h, h, mask)

        frame_times = torch.arange(self.n_frames, device=x.device, dtype=times.dtype) / self.n_frames
        q = self.query + self.time_proj(time_features(frame_times, self.n_time_freqs))[None]
        q = q.expand(batch, -1, -1)
        mask = valid[:, None, :].expand(-1, self.n_frames, -1)
        if self.anticausal:
            mask = mask & (times[:, None, :] >= frame_times[None, :, None])
        q = self.cross(q, h, mask)

        return (self.out_norm(q) * self.output_gain).permute(0, 2, 1)


def make_tension_dictionary(
        size: int,
        exponent_range: Tuple[float, float],
        seed: int) -> torch.Tensor:
    """
    Fixed, seeded dictionary of candidate (already real-space, i.e.
    already-exponentiated) tension values -- see the comment in
    InstrumentHyperNetwork.__init__ for the full rationale.
    """
    gen = torch.Generator().manual_seed(seed)
    exponents = torch.empty(size).uniform_(*exponent_range, generator=gen)
    return 10 ** exponents


def compute_mass(m_raw: torch.Tensor) -> torch.Tensor:  
    """
    Shared by InstrumentHyperNetwork (hypernetwork-generated m_raw) and Layer
    (directly-optimized m_raw), so the two stay in sync as this formula keeps
    getting tuned, rather than silently drifting apart.
    """
    return 1e-5 + torch.abs(m_raw)


def compute_tension_from_dictionary(
        t_logits: torch.Tensor,
        tension_dictionary: torch.Tensor) -> torch.Tensor:
    """
    Combines fixed dictionary atoms (see make_tension_dictionary) using
    per-node weights, instead of pushing a single scalar through a live
    `10 ** t`. Shared by InstrumentHyperNetwork and Layer; see
    USE_TENSION_DICTIONARY for the alternative, direct-tension path (just
    `compute_tension` applied to a single raw per-node parameter).
    """
    t_weights = torch.softmax(t_logits, dim=-1)
    return torch.einsum('bnk,k->bn', t_weights, tension_dictionary).unsqueeze(-1)


def compute_filters(filter_taps: torch.Tensor, filter_size: int) -> torch.Tensor:
    """
    Upsamples a small number of directly-defined/learned filter taps
    (N_FILTER_TAPS long) to the full filter_size via FFT-domain zero-padding
    (fft_resample, is_lowest_band=True), instead of learning filter_size
    taps directly. The frequency bins above the taps' own Nyquist are never
    populated -- not just zero-initialized, structurally zero -- so the
    resulting filter is guaranteed low-pass regardless of how training moves
    the taps. Shared by InstrumentHyperNetwork, Layer, and
    random_synthetic_instrument, so all three stay in sync.
    """
    return fft_resample(filter_taps, desired_size=filter_size, is_lowest_band=True)


class InstrumentHyperNetwork(nn.Module):
    def __init__(
            self,
            latent_dim: int,
            n_nodes: int,
            filter_size: int,
            n_filter_taps: int = N_FILTER_TAPS,
            tension_dict_size: int = 1024,
            tension_exponent_range: Tuple[float, float] = TENSION_EXPONENT_RANGE,
            tension_dict_seed: int = 0,
            max_log10_tension: float = None):
        super().__init__()
        # see soft_ceiling/tension_ceiling; None, no ceiling
        self.max_log10_tension = max_log10_tension
        self.latent_dim = latent_dim
        self.n_nodes = n_nodes
        self.router_size = self.n_nodes ** 2
        self.filter_size = filter_size
        self.n_filter_taps = n_filter_taps
        self.tension_dict_size = tension_dict_size

        # see make_tension_dictionary/compute_tension_from_dictionary above:
        # a live exponential (`10 ** t`) has a self-referential gradient
        # (d(10^t)/dt = ln(10) * 10^t -- the gradient magnitude *is* the
        # current output, so it grows as t grows, causing runaway parameter
        # updates); combining fixed dictionary atoms instead replaces that
        # with a small number of *fixed*, per-atom gradients (d(tension)/dw_k
        # = D_k, constant across training), trading a dynamic, self-
        # amplifying instability for the ordinary kind of per-parameter scale
        # heterogeneity that Adam already handles well. USE_TENSION_DICTIONARY
        # switches between this and the simpler, direct `10 ** t` path.
        if USE_TENSION_DICTIONARY:
            self.register_buffer(
                'tension_dictionary',
                make_tension_dictionary(tension_dict_size, tension_exponent_range, tension_dict_seed))
            self.to_tension = ParameterGenerator(latent_dim, n_nodes * tension_dict_size)
        else:
            self.to_tension = ParameterGenerator(latent_dim, n_nodes)

        self.to_masses = ParameterGenerator(latent_dim, n_nodes)
        self.damping = ParameterGenerator(latent_dim, n_nodes)

        self.gain = ParameterGenerator(latent_dim, n_nodes)
        # a single scalar gain (per batch item, not per node), applied as
        # the final multiplicative stage before a layer's output
        self.output_gain = ParameterGenerator(latent_dim, 1)

        self.filters = ParameterGenerator(latent_dim, n_nodes * n_filter_taps)
        self.filters_mix = ParameterGenerator(latent_dim, n_nodes * 2)

        self.force_router = ParameterGenerator(latent_dim, self.router_size)
        self.tension_router = ParameterGenerator(latent_dim, self.router_size)

        # the excitation blend and bow frequency are per instrument, not per
        # layer, so they live on InstrumentAutoencoder (see EXCITATIONS)

    @torch.no_grad()
    def init_operating_point(self):
        """
        Start each head at the same kind of instrument `Layer`'s directly-
        optimized parameters start from, via its bias (at init, each head's
        output is ~its bias; see INIT_OPERATING_POINT):
          - mass: |m_raw| ~ U(0, 1), as Layer, so 1 / (2 * mass) no longer
            dwarfs sqrt(tension) and the drive isn't divided by ~1e-5
          - gains, output_gain: U(0.5, 1.5), as Layer
          - force_router, tension_router: identity, as Layer
          - filters_mix: (dry 1, filtered 0) -- the one departure: Layer
            uses U(-0.01, 0.01), which would scale every layer's output by
            ~1e-2 again
        to_tension is set by InstrumentAutoencoder, as before.
        """
        n = self.n_nodes
        eye = torch.eye(n, device=self.gain.ln1.bias.device).flatten()
        self.to_masses.ln1.bias.uniform_(-1, 1)
        self.gain.ln1.bias.uniform_(0.5, 1.5)
        self.output_gain.ln1.bias.uniform_(0.5, 1.5)
        self.force_router.ln1.bias.copy_(eye)
        self.tension_router.ln1.bias.copy_(eye)
        self.filters_mix.ln1.bias.view(n, 2).copy_(
            torch.tensor([1., 0.], device=eye.device).expand(n, 2))

    def forward(self, latent: torch.Tensor) -> InstrumentDefinitionTensors:
        batch, latent_dim = latent.shape

        g = self.gain.forward(latent)
        og = self.output_gain.forward(latent)

        if USE_TENSION_DICTIONARY:
            t_logits = self.to_tension(latent).view(batch, self.n_nodes, self.tension_dict_size)
            t = compute_tension_from_dictionary(t_logits, self.tension_dictionary)
        else:
            t_raw = self.to_tension(latent).view(batch, self.n_nodes, 1)
            if self.max_log10_tension is not None:
                t_raw = soft_ceiling(t_raw, self.max_log10_tension)
            t = compute_tension(t_raw)

        m_raw = self.to_masses(latent).view(batch, self.n_nodes, 1)
        mass = compute_mass(m_raw)

        d = self.damping(latent).view(batch, self.n_nodes, 1)

        filt_taps = self.filters(latent).view(batch, self.n_nodes, self.n_filter_taps)
        filt = compute_filters(filt_taps, self.filter_size)
        mx = self.filters_mix(latent).view(batch, self.n_nodes, 2)

        fr = self.force_router(latent).view(batch, self.n_nodes, self.n_nodes)
        tr = self.tension_router(latent).view(
            batch, self.n_nodes, self.n_nodes)


        return InstrumentDefinitionTensors(
            mass=mass,
            tension=t,
            damping=d,
            filters=filt,
            filters_mix=mx,
            force_router=fr,
            tension_router=tr,
            gains=g,
            output_gain=og,
        )


def ste_relu(x: torch.Tensor, slope: float) -> torch.Tensor:
    """
    relu forward, leaky relu (with `slope`) backward: the output is exactly
    sparse, but negative inputs still get (scaled) gradient
    """
    hard = torch.relu(x)
    if slope == 0:
        return hard
    leaky = F.leaky_relu(x, slope)
    return leaky + (hard - leaky).detach()


def keep_most_salient(x: torch.Tensor, salience: torch.Tensor, n_to_keep: int) -> torch.Tensor:
    """
    x, (batch, channels, time), zero except where salience is among the
    n_to_keep largest of its batch item.  Unlike sparsify(x, salience=...),
    the kept values are x's own, not multiplied by salience.
    """
    flat = x.flatten(1)
    indices = torch.topk(salience.flatten(1), n_to_keep, dim=-1).indices
    return torch.zeros_like(flat).scatter(1, indices, flat.gather(1, indices)).view_as(x)


class ControlSignalCreator(nn.Module):

    def __init__(
            self,
            in_channels: int,
            control_channels: int,
            n_to_keep: int,
            sparsify: bool = True,
            rectify_slope: float = None):
        super().__init__()
        self.in_channels = in_channels
        self.control_channels = control_channels
        self.n_to_keep = n_to_keep
        # see STE_RELU_SLOPE; None leaves the output signed
        self.rectify_slope = rectify_slope

        network = weight_norm(nn.Conv1d(
            in_channels, control_channels, kernel_size=8, stride=1, padding=0))
        self.network = network 
        self.sparsify = sparsify

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (0, 7))
        x = self.network(x)

        # x = torch.abs(x)
        # x = x - x.mean(dim=(1, 2), keepdim=True)
        # x = torch.relu(x)

        if self.rectify_slope is not None:
            x = ste_relu(x, self.rectify_slope)

        if self.sparsify:
            x = sparsify(x, n_to_keep=self.n_to_keep, soft=SOFT_SPARSE)
        return x


init_func = make_initializer(0.04)


class InstrumentAutoencoder(nn.Module):

    def __init__(
            self,
            n_samples: int,
            n_nodes: int,
            control_rate: int,
            n_layers: int,
            channels: int,
            filter_size: int,
            n_to_keep: int,
            n_filter_taps: int = N_FILTER_TAPS,
            base_resonance: float = 0.5,
            tension_dict_size: int = 1024,
            tension_exponent_range: Tuple[float, float] = TENSION_EXPONENT_RANGE,
            tension_dict_seed: int = 0):

        super().__init__()
        self.n_nodes = n_nodes
        self.n_samples = n_samples
        self.control_rate = control_rate
        self.n_frames = n_samples // control_rate
        self.n_layers = n_layers
        self.channels = channels
        self.n_nodes = n_nodes
        self.filter_size = filter_size
        self.n_filter_taps = n_filter_taps
        self.n_to_keep = n_to_keep

        self.hyper_params = HyperParameters(
            n_samples=n_samples,
            n_frames=self.n_frames,
            base_resonance=base_resonance,
            mass_coeff=MASS_COEFF
        )

        d = torch.zeros(1, self.n_nodes, 1).fill_(1)
        self.register_buffer('d', d)

        _id = torch.zeros(1, self.n_nodes, 1).fill_(1)
        self.register_buffer('_id', _id)

        t = torch.linspace(0, 10, self.n_samples)
        self.register_buffer('t', t)

        influence_decay = torch.linspace(1, 0, self.n_frames) ** 2
        self.influence_decay = nn.Parameter(influence_decay)

        if ENCODER_ARCH == 'unet':
            self.analysis = UNetAnalysis(n_samples, control_rate, channels)
        elif ENCODER_ARCH == 'transformer':
            self.analysis = TransformerAnalysis(
                n_samples, control_rate, channels,
                n_layers=TRANSFORMER_N_LAYERS,
                n_heads=TRANSFORMER_N_HEADS,
                anticausal=TRANSFORMER_ANTICAUSAL,
                level_mode=TRANSFORMER_LEVEL_MODE)
        elif ENCODER_ARCH == 'mp':
            if MP_DICT_PATH is None:
                raise ValueError("ENCODER_ARCH 'mp' requires --mp-dict-path")
            self.analysis = MPAnalysis(
                n_samples, control_rate, channels, MP_DICT_PATH,
                n_layers=MP_ENCODER_N_LAYERS,
                n_heads=MP_ENCODER_N_HEADS,
                anticausal=MP_ENCODER_ANTICAUSAL,
                n_time_freqs=MP_ENCODER_TIME_FREQS,
                output_gain=MP_ENCODER_OUTPUT_GAIN)
        else:
            self.analysis = Analysis(n_samples, control_rate, channels)

        # self.to_inp_weights = ParameterGenerator(channels, channels**2)
        # self.to_hidden_weights = ParameterGenerator(channels, channels**2)
        # self.to_output_weights = ParameterGenerator(channels, channels**2)

        self.hyper_networks = nn.ModuleList([
            InstrumentHyperNetwork(
                channels, n_nodes, filter_size,
                n_filter_taps=n_filter_taps,
                tension_dict_size=tension_dict_size,
                tension_exponent_range=tension_exponent_range,
                # distinct seed per layer, so each layer's dictionary is an
                # independent draw rather than every layer sharing identical
                # atoms
                tension_dict_seed=tension_dict_seed + i,
                max_log10_tension=tension_ceiling(synthetic_dt(n_samples)))
            for i in range(n_layers)
        ])

        if ENCODER_ARCH != 'unet':
            # with UNetAnalysis, the pooled bottleneck is the instrument
            # latent directly -- no separate attention-pooling heads needed.
            # 'conv', 'transformer' and 'mp' all instead return a per-frame
            # feature map, pooled here.
            self.latents = ControlSignalCreator(
                channels, channels, n_to_keep=n_to_keep, sparsify=False)

            self.latents_attn = ControlSignalCreator(
                channels, channels, n_to_keep=n_to_keep, sparsify=False)

        self.control = ControlSignalCreator(
            channels, n_nodes, n_to_keep=n_to_keep, sparsify=SPARSIFY,
            rectify_slope=None if SPARSIFY else STE_RELU_SLOPE)
        self.tension = ControlSignalCreator(
            channels, n_nodes, n_to_keep=16, sparsify=True)
        # rectified, so damp_mod can only shorten decays (see DAMP_MOD_SCALE)
        self.damp = ControlSignalCreator(
            channels, n_nodes, n_to_keep=16, sparsify=True, rectify_slope=STE_RELU_SLOPE)

        self.verb = NeuralReverb.from_directory(
            Config.impulse_response_path(), samplerate=22050, n_samples=n_samples)

        self.room_mix = ParameterGenerator(channels, self.verb.n_rooms)
        self.wet_dry = ParameterGenerator(channels, 2)

        # one excitation blend and one bow frequency (a direct `10 ** t`
        # tension) for the whole instrument (see EXCITATIONS)
        self.excitation_mix = ParameterGenerator(channels, len(EXCITATIONS))
        self.to_bow_tension = ParameterGenerator(channels, 1)

        # used only when SUM_LAYER_OUTPUTS is True, to scale/mix each layer's
        # own output into the final signal, instead of using only the last
        # layer's output
        self.layer_mix = nn.Parameter(torch.zeros(n_layers).uniform_(-0.01, 0.01))

        # a single scalar gain, shared across every hyper_networks layer
        # instance (unlike each InstrumentDefinitionTensors.output_gain,
        # applied node-wise inside execute_parallel_layer before the layers
        # are mixed/summed), applied once as the very last step before the
        # final audio is returned
        self.final_gain = nn.Parameter(torch.zeros(1).uniform_(0.5, 1.5))

        self.apply(init_func)

        if not USE_TENSION_DICTIONARY:
            # init_func (above) just zeroed every head's bias, including
            # to_tension's -- re-spread each node's starting tension across
            # the full physically-plausible range (matching Layer's direct
            # t_raw init and random_synthetic_instrument's known-tension
            # generation) instead of leaving every node at bias=0, i.e.
            # tension=compute_tension(0)=1, many orders of magnitude below
            # where the self-supervised task needs it to end up. Note this
            # sets the *bias* of to_tension's underlying linear layer, so
            # the actual initial tension per node is this plus a
            # latent-dependent term (weight @ latent); it isn't a hard
            # guarantee the way the dictionary path's softmax combination is
            for hyper in self.hyper_networks:
                with torch.no_grad():
                    hyper.to_tension.ln1.bias.uniform_(*tension_exponent_range)

        # likewise, start the instrument's bow frequency somewhere in the
        # same range as node tensions, so the bow's harmonics can land on
        # nodes from the start (see EXCITATIONS)
        with torch.no_grad():
            self.to_bow_tension.ln1.bias.uniform_(*tension_exponent_range)

        if INIT_OPERATING_POINT:
            for hyper in self.hyper_networks:
                hyper.init_operating_point()
            with torch.no_grad():
                if INTEGRATOR == 'sample_rate' and not SUM_LAYER_OUTPUTS:
                    for hyper in self.hyper_networks[:-1]:
                        hyper.gain.ln1.bias.uniform_(0.5 * FM_LAYER_GAIN, 1.5 * FM_LAYER_GAIN)
                # rooms: U(0, 1) (through a relu); the dry path fully on,
                # and some reverb
                self.room_mix.ln1.bias.uniform_(0, 1)
                self.wet_dry.ln1.bias.copy_(torch.tensor([1., 0.5]))
                # an even blend of EXCITATIONS
                self.excitation_mix.ln1.bias.zero_()

    def compute_excitation(self, latents: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        (batch, latent_dim) -> the instrument-wide excitation (see
        EXCITATIONS): softmax weights, (batch, 1, len(EXCITATIONS)), and bow
        tension, (batch, 1, 1)
        """
        mix = resolve_excitation_mix(torch.softmax(self.excitation_mix(latents), dim=-1)[:, None, :])
        bow_t = self.to_bow_tension(latents)
        # before the ceiling, so it shows how far past it the head has drifted
        record_diagnostic('log10_bow_tension', bow_t)
        bow_t = soft_ceiling(bow_t, tension_ceiling(synthetic_dt(self.n_samples), nyquist_fraction=1.))
        bow_tension = compute_tension(bow_t)[:, None, :]
        return mix, bow_tension

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if ENCODER_ARCH == 'unet':
            latents, x = self.analysis(x)
        else:
            if ENCODER_ARCH == 'transformer':
                x, _log_level = self.analysis(x)
            else:
                x = self.analysis(x)

            l = self.latents(x)
            attn = self.latents_attn(x)
            if USE_ATTENTION_NORM:
                attn = unit_norm(attn, dim=-1)

            # for now, just choose the very first latent.  This could
            # be an average
            latents = torch.mean(l * attn, dim=-1)
            # latents = l[:, :, 0]

        cs = self.control(x)

        # print(l.shape, latents.shape, cs.shape)

        # iw = self.to_hidden_weights(latents).view(-1, self.channels, self.channels)
        # hw = self.to_hidden_weights(latents).view(-1, self.channels, self.channels)
        # ow = self.to_hidden_weights(latents).view(-1, self.channels, self.channels)

        # tm = execute_rnn(hw, iw, ow, cs)
        # mixed = tm

        # print(tm.shape)

        t = self.tension(x) * TENSION_MOD_SCALE
        d = self.damp(x) * DAMP_MOD_SCALE

        tm = None
        layer_outputs = []

        static = StaticTensors(
            time=self.t,
            damping=self.d,
            initial_displacement=self._id
        )

        excitation_mix, bow_tension = self.compute_excitation(latents)

        resonances = []

        for layer in self.hyper_networks:

            params: InstrumentDefinitionTensors = layer.forward(latents)
            params.excitation_mix = excitation_mix
            params.bow_tension = bow_tension
            params.damping = compute_damping(params.damping, self.hyper_params.base_resonance)
            resonances.append(params.damping)
            # params.mass = 1e-5 + F.softplus(params.mass)
            # params.mass = torch.abs(params.mass)

            if FORWARD_FORCE:
                tm, cs = execute_parallel_layer(
                    instrument=params,
                    hyper=self.hyper_params,
                    static=static,
                    forces=cs,
                    damp_mod=d,
                    tension_mod=t,
                    tension_modifier=tm
                )
            else:
                tm, _cs = execute_parallel_layer(
                    instrument=params,
                    hyper=self.hyper_params,
                    static=static,
                    forces=cs,
                    damp_mod=d,
                    tension_mod=t,
                    tension_modifier=tm
                )

            # tm still chains into the next layer's tension_modifier either
            # way -- this only affects what ends up in the final mix below
            layer_outputs.append(tm)

        if SUM_LAYER_OUTPUTS:
            stacked = torch.stack(layer_outputs, dim=-1)
            tm = torch.einsum('bctl,l->bct', stacked, self.layer_mix)
        else:
            tm = layer_outputs[-1]

        tm = torch.sum(tm, dim=1, keepdim=True)

        if USE_REVERB:
            rooms = torch.relu(self.room_mix.forward(latents))
            mx = self.wet_dry.forward(latents)

            wet = self.verb.forward(tm, rooms)

            stacked = torch.stack([tm, wet], dim=-1)

            mixed = torch.einsum('bctm,bm->bct', stacked, mx)
        else:
            mixed = tm * self.wet_dry.forward(latents)[:, 0, None, None]

        mixed = mixed * self.final_gain

        # the last forward pass's per-node resonance (before damp_mod), all
        # layers, (batch, n_layers * n_nodes, 1), for logging only -- see
        # resonance_stats
        self.last_resonances = torch.cat(resonances, dim=1).detach()

        return cs, mixed

    def estimate_params(
            self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[InstrumentDefinitionTensors],
               torch.Tensor, torch.Tensor]:
        """
        Mirrors the encoding portion of forward() (analysis -> latents ->
        cs/tension_mod/damp_mod -> per-layer hypernetwork params -> room_mix/
        wet_dry), but stops before execute_parallel_layer/reverb/mixing and
        returns the raw estimated pieces instead. Used by self_supervised to
        compare estimated vs. known parameters for synthetic examples -- not
        called by forward(), and does not change forward()'s behavior.
        """
        if ENCODER_ARCH == 'unet':
            latents, x = self.analysis(x)
        else:
            if ENCODER_ARCH == 'transformer':
                x, _log_level = self.analysis(x)
            else:
                x = self.analysis(x)
            l = self.latents(x)
            attn = self.latents_attn(x)
            if USE_ATTENTION_NORM:
                attn = unit_norm(attn, dim=-1)
            latents = torch.mean(l * attn, dim=-1)

        cs = self.control(x)
        t = self.tension(x) * TENSION_MOD_SCALE
        d = self.damp(x) * DAMP_MOD_SCALE

        excitation_mix, bow_tension = self.compute_excitation(latents)
        params_list = []
        for layer in self.hyper_networks:
            params: InstrumentDefinitionTensors = layer.forward(latents)
            params.excitation_mix = excitation_mix
            params.bow_tension = bow_tension
            params.damping = compute_damping(params.damping, self.hyper_params.base_resonance)
            params_list.append(params)

        rooms = torch.relu(self.room_mix.forward(latents))
        mx = self.wet_dry.forward(latents)

        return cs, t, d, params_list, rooms, mx

    def random_forward(self, x: torch.Tensor, n_to_keep: int = None) -> torch.Tensor:
        """
        Mirrors LayerController.random_forward: holds the current (estimated
        from x) instrument definition/tension/damping/rooms/wet-dry mix
        fixed, but drives it with a fresh, highly-sparse random control
        signal instead of the encoder-derived one -- a sanity check on
        whether the learned instrument sounds plausible independent of the
        specific input it was estimated from.
        """
        cs, t, d, params_list, rooms, mx = self.estimate_params(x)

        forces = torch.zeros_like(cs).uniform_(0, 1)
        forces = sparsify(forces, n_to_keep=n_to_keep)

        static = StaticTensors(
            time=self.t,
            damping=self.d,
            initial_displacement=self._id
        )

        tm = None
        layer_outputs = []
        for params in params_list:
            tm, _ = execute_parallel_layer(
                instrument=params,
                hyper=self.hyper_params,
                static=static,
                forces=forces,
                damp_mod=d,
                tension_mod=t,
                tension_modifier=tm
            )
            layer_outputs.append(tm)

        if SUM_LAYER_OUTPUTS:
            stacked = torch.stack(layer_outputs, dim=-1)
            tm = torch.einsum('bctl,l->bct', stacked, self.layer_mix)
        else:
            tm = layer_outputs[-1]

        tm = torch.sum(tm, dim=1, keepdim=True)

        if USE_REVERB:
            wet = self.verb.forward(tm, rooms)
            stacked = torch.stack([tm, wet], dim=-1)
            mixed = torch.einsum('bctm,bm->bct', stacked, mx)
        else:
            mixed = tm * mx[:, 0, None, None]
        mixed = mixed * self.final_gain

        return mixed


# "warning signs" for overflow, recorded on the model's own forward passes
# (anything computed with grad enabled; the no-grad synthesis of known
# synthetic examples isn't recorded), reset by TrainingGuard every step.
# Each is a running max over layers/calls within the step, kept as a tensor
# so recording doesn't force a GPU sync.  log10_tension and
# log10_bow_tension are recorded before soft_ceiling, so they show how far
# past the ceiling (where gradients fade) the heads have drifted.
# Lower-is-worse quantities are recorded negated (see
# FORWARD_DIAGNOSTIC_NEGATED).
FORWARD_DIAGNOSTICS: dict = {}
FORWARD_DIAGNOSTIC_NEGATED = {'mass_min'}


def record_diagnostic(name: str, x: torch.Tensor, reference: torch.Tensor = None):
    """
    keep the running max of x (or of -x, for FORWARD_DIAGNOSTIC_NEGATED names);
    a no-op unless `reference` (default: x) is part of a graph being trained
    """
    reference = x if reference is None else reference
    if not (torch.is_grad_enabled() and reference.requires_grad):
        return
    v = x.detach().float().max() if name not in FORWARD_DIAGNOSTIC_NEGATED else (-x.detach().float()).max()
    prev = FORWARD_DIAGNOSTICS.get(name)
    FORWARD_DIAGNOSTICS[name] = v if prev is None else torch.maximum(prev, v)


def read_forward_diagnostics() -> dict:
    """FORWARD_DIAGNOSTICS as floats (un-negated), then cleared"""
    out = {k: (-v.item() if k in FORWARD_DIAGNOSTIC_NEGATED else v.item())
           for k, v in FORWARD_DIAGNOSTICS.items()}
    FORWARD_DIAGNOSTICS.clear()
    return out


def execute_parallel_layer(
        hyper: HyperParameters,
        static: StaticTensors,
        instrument: InstrumentDefinitionTensors,
        forces: torch.Tensor,
        tension_modifier: torch.Tensor = None,
        damp_mod: torch.Tensor = None,
        tension_mod: torch.Tensor = None) -> [torch.Tensor, torch.Tensor]:

    # print(instrument.display_shapes())

    if not APPLY_DAMP_AND_TENSION_MOD:
        damp_mod = None
        tension_mod = None

    forces = torch.einsum('bct,bcd->bdt', forces, instrument.force_router)

    d = instrument.damping.repeat(1, 1, hyper.n_frames)
    if damp_mod is not None:
        d = torch.clamp(d + damp_mod, 0, 1)

    # damp = torch.abs(d)

    # damp = interpolate_last_axis(damp, desired_size=hyper.n_samples)

    mass = instrument.mass * hyper.mass_coeff   
    record_diagnostic('mass_min', mass)
    record_diagnostic('damping_max', d)

    if INTEGRATOR == 'control_rate':
        energy = sequential(forces / mass, d)
        energy = interpolate_last_axis(energy, desired_size=hyper.n_samples)

    # the problem with this idea is that the spectrum here is not
    # variable over time
    # noisy_energy = torch.zeros_like(energy).uniform_(-1, 1)
    # noisy_energy = noisy_energy * energy
    # energy = torch.stack([energy, noisy_energy], dim=-1)
    # energy = torch.einsum('bctm,bcm->bct', energy, instrument.noise_mix)

    # instrument.tension is real-space. Modifiers accumulate in log-space (an
    # additive shift in log-space is a scale-invariant, proportional effect
    # in real space regardless of the base tension's magnitude), added to
    # the base's log10, and the total is capped by soft_ceiling *before*
    # it's exponentiated, so the result can't overflow however large the
    # (unbounded) layer-to-layer FM gets -- see TENSION_CEILING_MARGIN
    tension = instrument.tension
    log_modifier = None

    if tension_modifier is not None:
        tension_modifier = torch.einsum(
            'bct,bcd->bdt', tension_modifier, instrument.tension_router)
        log_modifier = tension_modifier

    if tension_mod is not None:
        tm = interpolate_last_axis(tension_mod, desired_size=hyper.n_samples)
        log_modifier = tm if log_modifier is None else log_modifier + tm

    if log_modifier is None:
        # the base alone is already under the ceiling (InstrumentHyperNetwork)
        record_diagnostic('log10_tension', torch.log10(tension), reference=tension)
    else:
        record_diagnostic('fm_exponent', log_modifier.abs(), reference=tension)
        log_tension = torch.log10(tension) + log_modifier
        # before the ceiling, so it shows how far past it things have drifted
        record_diagnostic('log10_tension', log_tension, reference=tension)
        # == 10 ** soft_ceiling(log_tension), but written as a correction to
        # the modifier's exponent, so the base tension is used as-is rather
        # than round-tripped through log10 (float32 rounding there is a ~1e-6
        # detune: inaudible, but it drifts the phase over a few seconds)
        overshoot = ceiling_overshoot(log_tension, tension_ceiling(synthetic_dt(hyper.n_samples)))
        tension = tension * compute_tension(log_modifier - overshoot)

    if INTEGRATOR == 'sample_rate':
        x = sample_rate_oscillator(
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
        x = damped_harmonic_oscillator(
            energy=energy,
            time=static.time,
            mass=mass,
            damping=static.damping,
            tension=tension,
            initial_displacement=static.initial_displacement,
            clamp_to_nyquist=CLAMP_OMEGA_TO_NYQUIST,
            min_omega_per_sample=min_omega_per_sample(),
        )

    filt = fft_convolve(x, ensure_last_axis_length(
        unit_norm(instrument.filters), desired_size=hyper.n_samples))
    x = torch.stack([x, filt], dim=-1)

    x = torch.einsum('bctm,bcm->bct', x, instrument.filters_mix)

    x = torch.tanh(x * instrument.gains[..., None])

    # final, scalar (per batch item, not per node) gain stage, applied last
    x = x * instrument.output_gain[..., None]

    return x, forces


def l0_norm(x: torch.Tensor):
    mask = (x > np.random.random() * 1e-4).float()

    forward = mask
    backward = x

    y = backward + (forward - backward).detach()

    return y.sum()


def hoyer_penalty(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Scale-invariant sparsity penalty, averaged over the batch: per example,
    (L1 / L2 - 1) / (sqrt(N) - 1), in [0, 1] -- 0 when one element holds all
    the energy, 1 when it's spread evenly.  See SPARSITY_PENALTY.
    """
    x = x.reshape(x.shape[0], -1)
    n = x.shape[-1]
    ratio = x.abs().sum(dim=-1) / (x.norm(dim=-1) + eps)
    return ((ratio - 1) / (n ** 0.5 - 1)).mean()


def sparsity_penalty(x: torch.Tensor) -> torch.Tensor:
    """the control signal's sparsity penalty, per SPARSITY_PENALTY"""
    if SPARSITY_PENALTY == 'hoyer':
        return hoyer_penalty(x)
    if SPARSITY_PENALTY == 'l0':
        return l0_norm(x)
    raise ValueError(f'unknown SPARSITY_PENALTY {SPARSITY_PENALTY!r}')


def resonance_stats(damping: torch.Tensor) -> dict:
    """mean/min/max of the per-control-frame decay multiplier, as floats"""
    d = damping.detach()
    return dict(mean=d.mean().item(), min=d.min().item(), max=d.max().item())


def format_resonance_stats(s: dict) -> str:
    return f'res mean/min/max {s["mean"]:.4f}/{s["min"]:.4f}/{s["max"]:.4f}'


def l1_norm(x: torch.Tensor) -> torch.Tensor:
    return torch.abs(x).sum()


def avg_norm(x: torch.Tensor) -> torch.Tensor:
    """
    The L2 norm along the time (last) dimension, averaged over all
    remaining (batch/channel) dimensions -- a single scalar summarizing a
    batch of audio clips' overall amplitude, for comparing real vs.
    reconstructed (or synthetic vs. its reconstruction) signal scale.
    Logged alongside the losses to help diagnose amplitude mismatches, e.g.
    when changing MASS_COEFF.
    """
    return torch.norm(x, dim=-1).mean()


def maybe_max_norm(x: torch.Tensor) -> torch.Tensor:
    """
    See MAX_NORM_BEFORE_LOSS.
    """
    return max_norm(x) if MAX_NORM_BEFORE_LOSS else x


def stft(
        x: torch.Tensor,
        ws: int = 512,
        step: int = 256,
        pad: bool = False):
    frames = x.shape[-1] // step

    if pad:
        x = F.pad(x, (0, ws))
    x = x.unfold(-1, ws, step)
    win = torch.hann_window(ws).to(x.device)
    x = x * win[None, None, :]
    x = torch.fft.rfft(x, norm='ortho')
    x = torch.abs(x)
    x = x[:, :, :frames, :]
    return x


@torch.jit.script
def compute_omega(
        tension: torch.Tensor,
        x: torch.Tensor,
        dt: torch.Tensor,
        min_omega_per_sample: float,
        clamp_to_nyquist: bool) -> torch.Tensor:
    """
    A node's angular frequency, in radians per synthetic time unit,
    sqrt(|tension - x ** 2|), floored at min_omega_per_sample / dt (radians
    per sample -> per time unit; see MIN_OMEGA_HZ: unfloored, it's 0 at
    tension == x ** 2, and both the output and the gradient go NaN) and, if
    clamp_to_nyquist, capped below Nyquist.  dt: the synthetic time step
    per sample.  Shared by both integrators; the settings are arguments
    because it's scripted (no module globals).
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
    x = (damping / (2 * mass))

    omega = compute_omega(tension, x, time[1] - time[0], min_omega_per_sample, clamp_to_nyquist)

    phi = torch.atan2(
        (x * initial_displacement),
        (initial_displacement * omega)
    )
    a = initial_displacement / torch.cos(phi)

    # z = a * torch.exp(-x * time) * torch.cos(omega * time - phi)
    z = a * energy * torch.cos(omega * time - phi)
    return z


def audio_rate_envelope(forces: torch.Tensor, control_rate: int) -> torch.Tensor:
    """
    (..., n_samples) audio-rate forces (sparse strikes) -> the envelope noise
    and bow are driven by: each strike spread into a triangle of half-width
    control_rate samples, peak 1 x its force, centred on it -- the same
    shape (and peak) as a single control-frame force, linearly interpolated,
    but movable continuously.  A circular convolution on a 2x buffer, so
    nothing wraps into the segment.
    """
    n = forces.shape[-1]
    lags = torch.arange(2 * n, device=forces.device, dtype=forces.dtype)
    lags = torch.minimum(lags, 2 * n - lags)          # circular distance from 0
    kernel = torch.clamp(1 - lags / control_rate, min=0)
    spec = torch.fft.rfft(F.pad(forces, (0, n)), dim=-1) * torch.fft.rfft(kernel)
    return torch.fft.irfft(spec, n=2 * n, dim=-1)[..., :n]


def sample_rate_oscillator(
        hyper: HyperParameters,
        static: StaticTensors,
        forces: torch.Tensor,
        damping: torch.Tensor,
        mass: torch.Tensor,
        tension: torch.Tensor,
        excitation_mix: torch.Tensor = None,
        bow_tension: torch.Tensor = None) -> torch.Tensor:
    """
    INTEGRATOR = 'sample_rate': the same parameters as the control-rate path
    (`sequential` + damped_harmonic_oscillator), integrated per sample.

    forces: (batch, nodes, n_frames), already routed
    damping: (batch, nodes, n_frames), the per-control-frame decay
        multiplier `sequential` applies
    mass: (batch, nodes, 1)
    tension: (batch, nodes, 1) or (batch, nodes, n_samples), modifiers
        (tension_mod, routed FM) already applied
    excitation_mix: (batch, 1, 3) (or (batch, nodes, 3)), softmax weights
        over EXCITATIONS
    bow_tension: (batch, 1, 1) (or (batch, nodes, 1)), the bow frequency
        (see EXCITATIONS)
    With neither given (e.g. a Layer run on its own), strikes only.
    returns: (batch, nodes, n_samples)

    Each node is a phasor z, rotating by omega and decaying by alpha each
    sample, kicked by the drive:

        z[n] = exp(-alpha[n] + i * omega[n] * dt) * z[n - 1] + drive[n] / mass

    run as a parallel scan (sample_rate_dho.linear_recurrence).  The
    parameters map over unchanged:
      - damping d per control frame -> alpha = -log(d) / control_rate per
        sample, linearly interpolated, so damp_mod lands per sample
      - omega: exactly damped_harmonic_oscillator's, sqrt(|tension - x^2|)
        with x = static damping / (2 * mass), clamped below Nyquist, in
        parallel.py's synthetic time units (static.time), times dt to make
        it radians per sample.  Tension may vary per sample, so the routed
        FM is applied at audio rate, with phase integrated.
      - output: damped_harmonic_oscillator's a * E * cos(theta - phi) is,
        expanded, E * (cos(theta) + (x / omega) * sin(theta)), i.e.
        Re(z) + (x / omega) * Im(z): the same form, with the envelope E and
        phase theta now coming out of the resonator.
    So with an all-impulse excitation_mix, a strike sounds as before -- a decaying
    sinusoid at amplitude force / mass -- but the drive is now heard
    through the node's resonance, which is what lets noise (and later,
    other audio-rate drives) excite it physically.
    """
    n = hyper.n_samples
    control_rate = n // hyper.n_frames
    dt = static.time[1] - static.time[0]

    # forces may also arrive already at audio rate, (batch, nodes, n_samples)
    # (parallel_cont.py's events, struck at continuous positions): then
    # they are the strikes themselves, and noise and bow are driven by them
    # smoothed into the envelope a one-frame force would have (see
    # audio_rate_envelope)
    audio_rate = forces.shape[-1] == n
    strike = forces if audio_rate else impulse_excitation(forces, n)
    if excitation_mix is None:
        drive = strike
    else:
        envelope = audio_rate_envelope(forces, control_rate) if audio_rate else forces
        # a strike puts force ** 2 of energy into a frame; unit-variance
        # noise under the same (interpolated) force puts ~control_rate *
        # force ** 2, and a unit sawtooth (variance 1/3) a third of that.
        # Scale both down to the strike's, so excitation_mix's weights
        # compare like-for-like (as jax_ae.ParallelGenerator.excitation does)
        sustain_scale = 1 / math.sqrt(control_rate)
        breath = noise_excitation(envelope, n) * sustain_scale
        # the bow's frequency, in the same units as the nodes' (radians per
        # synthetic time unit, uncapped by mass), to cycles per sample.
        # sawtooth_excitation integrates phase (in float64) and caps the
        # rate at Nyquist; passing sample_rate=1 means "per sample"
        bow_cycles = torch.sqrt(bow_tension) * dt / (2 * math.pi)
        bow_cycles = bow_cycles.expand(*forces.shape[:2], 1)
        bow = sawtooth_excitation(envelope, bow_cycles, sample_rate=1, n=n) * (math.sqrt(3) * sustain_scale)
        drive = torch.einsum(
            'bctm,bcm->bct', torch.stack([strike, breath, bow], dim=-1), excitation_mix)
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
    output = torch.zeros_like(forces)
    for i in range(forces.shape[-1]):
        if i == 0:
            output[..., i] = forces[..., i]
        else:
            output[..., i] = (
                forces[..., i] + output[..., i - 1]) * damping[..., i]
    return output


def parallel_sr_independent(
        forces: torch.Tensor,
        lambda_: torch.Tensor,  # continuous-time damping rate (1/sec)
        sample_rate: float,
        eps: float = 1e-8,
) -> torch.Tensor:
    """
    forces:    (..., T)
    lambda_:   (..., T)   continuous-time damping rates
    returns:   (..., T)
    """
    dt = 1.0 / sample_rate

    # Discretize the continuous-time system
    alpha = torch.exp(-lambda_ * dt)

    # Stable computation of beta
    beta = torch.where(
        lambda_.abs() > eps,
        (1.0 - alpha) / lambda_,
        torch.full_like(lambda_, dt),  # limit as lambda -> 0
    )

    # Recurrence: o[n] = alpha[n] * o[n-1] + beta[n] * forces[n]
    b = beta * forces

    # Parallel scan formulation
    p = torch.cumprod(alpha, dim=-1)
    s = torch.cumsum(b / (p + 1e-12), dim=-1)

    return p * s


def new_parallel(forces: torch.Tensor, damping: torch.Tensor) -> torch.Tensor:
    print(forces.shape, damping.shape)
    raise NotImplementedError('')


def parallel(forces: torch.Tensor, damping: torch.Tensor) -> torch.Tensor:
    # a[i] = d[i]
    # b[i] = d[i] * f[i]
    b = damping * forces

    # p[i] = prod_{j<=i} d[j]
    p = torch.cumprod(damping, dim=-1)

    # sum_{k<=i} b[k] / p[k]
    s = torch.cumsum(b / p, dim=-1)

    # o[i] = p[i] * s[i]
    return p * s


def chunked_parallel(
        forces: torch.Tensor,
        damping: torch.Tensor,
        chunk_size: int = 2048) -> torch.Tensor:
    """
    Drop-in, numerically stable replacement for `parallel()`.

    `parallel()`'s cumprod/cumsum trick is exact in infinite precision, but
    in float32 it fails once cumprod(damping) decays into the subnormal
    range: dividing by a subnormal `p` overflows to inf, poisoning every
    later step via the running cumsum. This happens well before `p` reaches
    exact zero (e.g. lambda=80 @ 44.1kHz starts producing non-finite output
    around N=65536, long before cumprod itself underflows to 0).

    The fix is the standard chunked/blocked parallel scan used in chunked
    linear-attention/SSM implementations: run the cumprod/cumsum trick
    independently within fixed-size chunks (small enough that `p` never
    leaves the normal float32 range), then propagate the running state
    across chunk boundaries with a short sequential loop over chunks
    (cheap: n_samples / chunk_size steps, not n_samples steps).
    """
    orig_len = forces.shape[-1]
    pad = (-orig_len) % chunk_size

    if pad > 0:
        forces = F.pad(forces, (0, pad))
        damping = F.pad(damping, (0, pad), value=1.0)

    batch_shape = forces.shape[:-1]
    n_chunks = forces.shape[-1] // chunk_size

    f = forces.reshape(*batch_shape, n_chunks, chunk_size)
    d = damping.reshape(*batch_shape, n_chunks, chunk_size)

    # within-chunk parallel scan (chunk_size is chosen small enough that
    # `p` stays within the normal float32 range, so no epsilon is needed)
    b = d * f
    p = torch.cumprod(d, dim=-1)
    s = torch.cumsum(b / p, dim=-1)
    local_out = p * s

    # state to carry from the end of one chunk into the next: total decay
    # factor and final output value of each chunk
    chunk_damp_total = p[..., -1]
    chunk_final_local = local_out[..., -1]

    # sequential scan *across chunks only* (n_chunks steps, not n_samples)
    carry = torch.zeros_like(chunk_damp_total[..., 0])
    carries = []
    for c in range(n_chunks):
        carries.append(carry)
        carry = carry * chunk_damp_total[..., c] + chunk_final_local[..., c]
    carry_in = torch.stack(carries, dim=-1)

    out = local_out + carry_in[..., None] * p
    out = out.reshape(*batch_shape, n_chunks * chunk_size)
    return out[..., :orig_len]


class Layer(nn.Module):
    def __init__(
            self,
            n_nodes: int,
            n_samples: int,
            control_rate: int,
            filter_size: int,
            n_filter_taps: int = N_FILTER_TAPS,
            tension_dict_size: int = 1024,
            tension_exponent_range: Tuple[float, float] = TENSION_EXPONENT_RANGE,
            tension_dict_seed: int = 0):

        super().__init__()
        self.n_nodes = n_nodes
        self.n_samples = n_samples
        self.control_rate = control_rate
        self.n_frames = n_samples // control_rate
        self.filter_size = filter_size
        self.n_filter_taps = n_filter_taps

        # static hyperparameter stuff
        self.mass_coeff = 1
        d = torch.zeros(1, self.n_nodes, 1).fill_(1)
        self.register_buffer('d', d)

        _id = torch.zeros(1, self.n_nodes, 1).fill_(1)
        self.register_buffer('_id', _id)

        t = torch.linspace(0, 10, self.n_samples)
        self.register_buffer('t', t)

        # same tension/mass formula as InstrumentHyperNetwork (see
        # compute_mass/compute_tension_from_dictionary/USE_TENSION_DICTIONARY),
        # but t_logits (or t_raw)/m_raw are directly optimized parameters
        # here instead of a hypernetwork's output -- this is the "no encoder,
        # just the weights that would be produced" path, so it needs to stay
        # in sync with that formula rather than drift onto its own.
        if USE_TENSION_DICTIONARY:
            self.register_buffer(
                'tension_dictionary',
                make_tension_dictionary(tension_dict_size, tension_exponent_range, tension_dict_seed))
            self.t_logits = nn.Parameter(torch.zeros(
                1, self.n_nodes, tension_dict_size).uniform_(-1, 1))
        else:
            # init directly into the physically-plausible tension range
            # (matching random_synthetic_instrument's known-tension
            # generation), rather than near t_raw=0 i.e. tension=1 -- compute_
            # tension's live `10 ** t` has a self-amplifying gradient, so
            # starting every node 4-9 orders of magnitude below where it
            # needs to end up means training has to climb out of that
            # regime before it can even begin to fit a real tension value
            self.t_raw = nn.Parameter(torch.zeros(
                1, self.n_nodes, 1).uniform_(*tension_exponent_range))

        self.m_raw = nn.Parameter(torch.zeros(
            1, self.n_nodes, 1).uniform_(-1, 1))

        self.damp = nn.Parameter(torch.zeros(
            1, self.n_nodes, 1).uniform_(1e-12, 0.9999))

        self.filt_taps = nn.Parameter(torch.zeros(
            1, self.n_nodes, self.n_filter_taps).uniform_(-0.01, 0.01))
        self.filt_mix = nn.Parameter(torch.zeros(
            1, self.n_nodes, 2).uniform_(-0.01, 0.01))

        # DECISION:  Should there be separate routing matrices for force and tension, or just one?

        self.force_router = nn.Parameter(torch.zeros(
            1, self.n_nodes, self.n_nodes).uniform_(-0.01, 0.01) + torch.eye(self.n_nodes, self.n_nodes))
        self.tension_router = nn.Parameter(torch.zeros(
            1, self.n_nodes, self.n_nodes).uniform_(-0.01, 0.01) + torch.eye(self.n_nodes, self.n_nodes))

        self.gain = nn.Parameter(torch.zeros(1, self.n_nodes).uniform_(0.5, 1.5))
        self.output_gain = nn.Parameter(torch.zeros(1, 1).uniform_(0.5, 1.5))

        self.base_resonance = 0.02
        self.max_resonance = 0.999
        self.diff = (1 - self.base_resonance)

    def total_mass_cost(self):
        return (torch.sigmoid(self.m_raw) * self.mass_coeff).sum()

    def total_tension_cost(self):
        return torch.abs(self.t_logits if USE_TENSION_DICTIONARY else self.t_raw).sum()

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
        excitation_mix: (1, 1, len(EXCITATIONS)) softmax weights, and
        bow_tension: (1, 1, 1), the instrument-wide excitation shared by
            every layer (LayerController.excitation_logits/bow_t_raw); only
            heard with --integrator sample_rate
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

        if USE_TENSION_DICTIONARY:
            t = compute_tension_from_dictionary(self.t_logits, self.tension_dictionary)
        else:
            t = compute_tension(self.t_raw)
        mass = compute_mass(self.m_raw)
        filt = compute_filters(self.filt_taps, self.filter_size)

        instrument = InstrumentDefinitionTensors(
            mass=mass,
            tension=t,
            filters=filt,
            filters_mix=self.filt_mix,
            force_router=self.force_router,
            tension_router=self.tension_router,
            damping=self.damp,
            gains=self.gain,
            output_gain=self.output_gain,
            excitation_mix=excitation_mix,
            bow_tension=bow_tension,
        )

        x, _ = execute_parallel_layer(
            hyper=hyper,
            static=static,
            instrument=instrument,
            forces=forces,
            tension_modifier=tension_modifier,
            damp_mod=damp_mod,
            tension_mod=tension_mod,
        )
        return x


class LayerController(nn.Module):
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

        self.forces = nn.Parameter(torch.zeros(
            1, n_nodes, self.n_frames).uniform_(-0.01, 0.01))
        self.damp_mod = nn.Parameter(torch.zeros(
            1, n_nodes, self.n_frames).uniform_(-1, 1))
        self.tension_mod = nn.Parameter(torch.zeros(
            1, n_nodes, self.n_frames).uniform_(-1, 1))

        self.layers: Iterable[Layer] = nn.ModuleList([
            Layer(
                n_nodes,
                n_samples,
                control_rate,
                filter_size,
                n_filter_taps=n_filter_taps,
                tension_dict_seed=randint(0, int(1e5)) + i)
            for i in range(self.n_layers)
        ])
        # only the last layer is mixed into the output; the rest are heard
        # as FM, so start them louder (see FM_LAYER_GAIN_DIRECT)
        if INTEGRATOR == 'sample_rate':
            with torch.no_grad():
                for layer in self.layers[:-1]:
                    layer.gain.mul_(FM_LAYER_GAIN_DIRECT)

        self.mix = nn.Parameter(torch.zeros(
            self.n_layers).uniform_(-0.01, 0.01))

        # one excitation blend and bow frequency for the whole instrument,
        # shared by every layer (see EXCITATIONS): logits, starting as an
        # even blend, and a log10 tension somewhere in the nodes' range
        self.excitation_logits = nn.Parameter(torch.zeros(1, 1, len(EXCITATIONS)))
        self.bow_t_raw = nn.Parameter(torch.zeros(1, 1, 1).uniform_(*TENSION_EXPONENT_RANGE))

        # a single scalar gain, shared across every layer instance (unlike
        # each Layer's own per-layer output_gain, applied node-wise inside
        # execute_parallel_layer before the layers are mixed/summed), applied
        # once as the very last step before the final audio is returned
        self.final_gain = nn.Parameter(torch.zeros(1).uniform_(0.5, 1.5))

    def excitation_mix(self) -> torch.Tensor:
        """
        (1, 1, len(EXCITATIONS)) excitation weights: the learned softmax, or
        one-hot when pinned with --excitation (see FIXED_EXCITATION)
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
        # rectified, so it can only shorten decays (see DAMP_MOD_SCALE)
        dm = sparsify(ste_relu(self.damp_mod, STE_RELU_SLOPE), n_to_keep=16)
        return dm * DAMP_MOD_SCALE

    def materialize_tension_mod(self):
        tm = self.tension_mod * TENSION_MOD_SCALE
        tm = keep_most_salient(tm, torch.abs(tm), n_to_keep=16)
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

    def peak_force(self) -> float:
        """the largest force the instrument is currently being driven with"""
        return self.materialize_forces().max().item()

    def compression_ratio(self):
        # For each sparse event, we need amplitude, time, and control_plane dimension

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

        # DECISION: Does the conv reverb cause issues because it's outside the energy calculation?
        if USE_REVERB:
            # apply conv reverb
            wet = self.verb.forward(tm, self.room_mix)

            # wet/dry reverb mix
            x = torch.stack([tm, wet], dim=-1)
            x = x * self.wet_dry_mix
            tm = torch.sum(x, dim=-1)
        else:
            tm = tm * self.wet_dry_mix[0]

        if sum_output:
            tm = torch.sum(tm, dim=1, keepdim=True)

        tm = tm * self.final_gain

        return tm, sparse_forces

spiking = SpikingModel(64, 64, 64, 64, 64).to(device)

# which reconstruction loss `loss_func` computes (set by --loss):
#   'multiband'  -- the dense, spectrogram L1 loss (`dense_loss`, below)
#   'pointcloud' -- the matching pursuit point cloud loss
#                   (modules/mp_pointcloud_loss.py), using the dictionaries
#                   at MP_DICT_PATH (set by --mp-dict-path)
#   'hybrid'     -- dense_loss + POINTCLOUD_WEIGHT * the point cloud loss
#                   (set by --pointcloud-weight)
#   'texture'    -- TEXTURE_WEIGHT * the sound texture loss
#                   (modules/texture_loss.py): McDermott et al.'s statistics
#                   within and between cochlear bands.  They're averages over
#                   the clip, so blind to absolute timing.  Used alone:
#                   --loss texture also sets INFORMATION_COEFF to 0, since
#                   that's a (much larger) time-aligned spectrogram loss.
#   'texture_stft' -- dense_loss + TEXTURE_WEIGHT * the sound texture loss:
#                   the spectrogram L1 says when things happen, the texture
#                   statistics what they sound like where the L1 alone would
#                   settle for something quiet or blurred.  Keeps the
#                   information loss, as the other spectrogram losses do.
#   'patch_stft' -- dense_loss + PATCH_WEIGHT * the mel patch loss
#                   (modules/patch_loss.py): overlapping, unit-norm patches
#                   of the log mel spectrogram, each compared to the patch
#                   at the same position, costing the mean distance between
#                   them.  Compares local shape regardless of level, so quiet
#                   detail counts about as much as loud; dense_loss supplies
#                   level.
#   'psycho'     -- PSYCHO_WEIGHT * the psychoacoustic loss (see psycho_stft)
#                   alone.  Like texture, sets INFORMATION_COEFF to 0.
#   'psycho_stft' -- dense_loss + PSYCHO_WEIGHT * the psychoacoustic loss
#                   (modules/psychoacoustic_loss.py, after Zhen et al.):
#                   errors count by how audible they are over the target's
#                   masking threshold, plus the worst noise to mask ratio in
#                   each frame.  dense_loss stands in for the paper's
#                   waveform and mel losses.
#   'patch_texture_stft' -- dense_loss + the mel patch loss + the sound
#                   texture loss, each exactly as in patch_stft and
#                   texture_stft (so scaled by PATCH_WEIGHT and
#                   TEXTURE_WEIGHT), with no further scaling.
#   'patch_texture_psycho_stft' -- patch_texture_stft + the psychoacoustic
#                   loss, exactly as in psycho_stft (so scaled by
#                   PSYCHO_WEIGHT), with no further scaling.
#   'high-pass'  -- dense_loss, but on what's left of each spectrogram band
#                   after subtracting a decaying mean of its past (see
#                   high_pass_loss), so onsets and changes count, and
#                   sustained sound hardly does.  Used alone: like texture,
#                   sets INFORMATION_COEFF to 0.
LOSS = 'multiband'
# the texture loss is ~50 for noise at the target's level, where dense_loss is
# ~5e4, so this puts it on the scale SPARSITY_LOSS_COEFF was chosen for.  Set
# by --texture-weight.
TEXTURE_WEIGHT = 1e5
# the patch loss is ~1 for noise at the target's level (0 for a perfect
# match, ~0.16 for the target shifted by ~0.23 s, ~0.02 for it at half
# level: log1p isn't scale-invariant), where dense_loss is ~3e4
# per example, so this puts them on an equal footing for noise.  Set by
# --patch-weight.
PATCH_WEIGHT = 1e5
# chosen by gradient, not value: with this weight and PsychoacousticLoss's
# default term weights, its priority term's gradient w.r.t. the audio is ~0.3 to
# 0.7 times dense_loss's on music, and its NMR term's is negligible for noise
# at the target's level, and up to ~2 times dense_loss's near the target.
# Set by --psycho-weight.
PSYCHO_WEIGHT = 1e3
# the time constant, in seconds, of --loss high-pass's running mean: after a
# band jumps to a new, steady level, its residual falls to 1/e in this long.
# Shorter: only the sharpest changes count; longer: closer to dense_loss.
# The STFT's window is ~0.09 s, so much shorter than that has little left to
# tell apart.  Set by --high-pass-decay.
HIGH_PASS_DECAY = 0.1
MP_DICT_PATH = None
POINTCLOUD_WEIGHT = 1.
# the point cloud loss's pairwise "relationship" (texture) term, added
# inside it (see MPPointCloudLoss's relation_* arguments); 0 disables it.
# Set by --relation-weight, --relation-pairs and --relation-k.
RELATION_WEIGHT = 0.
# the point cloud loss's level weight (see MPPointCloudLoss's level_weight):
# None compares each event's log-magnitude spectrum as one vector; a number
# splits it into spectral shape (weighted as before) and level (its mean,
# weighted by this; 32. reproduces None).  Set by --level-weight.
LEVEL_WEIGHT = None
RELATION_PAIRS = 'local'
RELATION_K = 8

# MPPointCloudLoss instances, built lazily (the clip length is only known at
# the first call), keyed by n_samples
_POINTCLOUD_LOSSES = {}


def pointcloud_loss_for(n_samples: int) -> MPPointCloudLoss:
    if n_samples not in _POINTCLOUD_LOSSES:
        if MP_DICT_PATH is None:
            raise ValueError('--loss pointcloud/hybrid requires --mp-dict-path')
        _POINTCLOUD_LOSSES[n_samples] = MPPointCloudLoss(
            MP_DICT_PATH, n_samples, device,
            level_weight=LEVEL_WEIGHT,
            relation_weight=RELATION_WEIGHT, relation_pairs=RELATION_PAIRS, relation_k=RELATION_K)
    return _POINTCLOUD_LOSSES[n_samples]


# built lazily, so its filters are only made when it's used
_TEXTURE_LOSS = None


def texture_loss() -> TextureLoss:
    global _TEXTURE_LOSS
    if _TEXTURE_LOSS is None:
        _TEXTURE_LOSS = TextureLoss(samplerate=22050).to(device)
    return _TEXTURE_LOSS


# built lazily, like _TEXTURE_LOSS
_PATCH_LOSS = None


def patch_loss() -> PatchLoss:
    global _PATCH_LOSS
    if _PATCH_LOSS is None:
        _PATCH_LOSS = PatchLoss(samplerate=22050).to(device)
    return _PATCH_LOSS


# built lazily, like _TEXTURE_LOSS
_PSYCHO_LOSS = None


def psycho_loss() -> PsychoacousticLoss:
    global _PSYCHO_LOSS
    if _PSYCHO_LOSS is None:
        _PSYCHO_LOSS = PsychoacousticLoss(samplerate=22050).to(device)
    return _PSYCHO_LOSS


def loss_func(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a: the target, b: the reconstruction, each (batch, 1, n_samples)"""

    if LOSS == 'pointcloud':
        loss, _ = pointcloud_loss_for(a.shape[-1])(a, b)
        return loss

    if LOSS == 'hybrid':
        pc, _ = pointcloud_loss_for(a.shape[-1])(a, b)
        return dense_loss(a, b) + POINTCLOUD_WEIGHT * pc

    if LOSS == 'texture':
        loss, _ = texture_loss()(a, b)
        return TEXTURE_WEIGHT * loss

    if LOSS == 'texture_stft':
        loss, _ = texture_loss()(a, b)
        # dense_loss sums over the batch, where the texture loss averages, so
        # this keeps their balance the same for any batch size
        return dense_loss(a, b) + TEXTURE_WEIGHT * a.shape[0] * loss

    if LOSS == 'patch_stft':
        loss, _ = patch_loss()(a, b)
        # as for texture_stft, keep the balance the same for any batch size
        return dense_loss(a, b) + PATCH_WEIGHT * a.shape[0] * loss

    if LOSS == 'patch_texture_stft':
        patch, _ = patch_loss()(a, b)
        texture, _ = texture_loss()(a, b)
        return dense_loss(a, b) \
            + PATCH_WEIGHT * a.shape[0] * patch \
            + TEXTURE_WEIGHT * a.shape[0] * texture

    if LOSS == 'patch_texture_psycho_stft':
        patch, _ = patch_loss()(a, b)
        texture, _ = texture_loss()(a, b)
        psycho, _ = psycho_loss()(a, b)
        return dense_loss(a, b) \
            + PATCH_WEIGHT * a.shape[0] * patch \
            + TEXTURE_WEIGHT * a.shape[0] * texture \
            + PSYCHO_WEIGHT * a.shape[0] * psycho

    if LOSS == 'high-pass':
        return high_pass_loss(a, b)

    if LOSS == 'psycho':
        loss, _ = psycho_loss()(a, b)
        # the same term as psycho_stft's
        return PSYCHO_WEIGHT * a.shape[0] * loss

    if LOSS == 'psycho_stft':
        loss, _ = psycho_loss()(a, b)
        # as for texture_stft, keep the balance the same for any batch size
        return dense_loss(a, b) + PSYCHO_WEIGHT * a.shape[0] * loss

    return dense_loss(a, b)


def dense_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a: the target, b: the reconstruction, each (batch, 1, n_samples)"""

    # base_loss = spiking.compute_multiband_loss(a, b, hard=True) * 0.01
    base_loss = 0

    # a = flattened_multiband_spectrogram(
    #     a, {'xs': (64, 16)}, smallest_band_size=512)
    # b = flattened_multiband_spectrogram(
    #     b, {'xs': (64, 16)}, smallest_band_size=512)

    a = stft(a, 2048, 256, pad=False)
    b = stft(b, 2048, 256, pad=False)

    base_loss = base_loss + torch.abs(a - b).sum()
    return base_loss


def subtract_running_mean(spec: torch.Tensor, decay: float) -> torch.Tensor:
    """
    (..., frames, bins) -> the same shape: each frame minus an exponentially
    decaying mean of the frames strictly before it, per bin.  decay is the
    mean's time constant, in frames.  The mean starts from silence, so sound
    in the first frame counts as an onset.  Causal: no frame depends on later
    ones.
    """
    n = spec.shape[-2]
    k = math.exp(-1 / decay)
    t = torch.arange(n, device=spec.device)
    lag = t[:, None] - t[None, :]
    # (frames, frames): how much each frame's mean draws on each earlier frame
    weights = torch.where(lag > 0, (1 - k) * k ** (lag.clamp(min=1) - 1).to(spec.dtype), 0.)
    return spec - weights @ spec


def high_pass_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    a: the target, b: the reconstruction, each (batch, 1, n_samples).
    dense_loss between their spectrograms' residuals (see
    subtract_running_mean).  The residuals are signed, so a sound stopping
    counts too, not only its onset.
    """
    step = 256
    decay = HIGH_PASS_DECAY * 22050 / step
    a = subtract_running_mean(stft(a, 2048, step, pad=False), decay)
    b = subtract_running_mean(stft(b, 2048, step, pad=False), decay)
    return torch.abs(a - b).sum()


def entropy_deficit(spec: torch.Tensor) -> torch.Tensor:
    """
    (batch, ...) -> (batch,): how far each (magnitude) spectrogram is from
    flat, i.e., from uniform noise, regardless of its overall scale: 1 -
    (entropy of the spectrogram, normalized to sum to one) / (the maximum
    possible entropy, log of the number of cells). 0 when already flat/
    noise-like, 1 when all energy sits in a single cell -- but also when
    there's no energy at all, so weight it by energy (see information_loss)
    rather than minimizing it alone. Negative values are clipped to zero.
    """
    a = torch.clamp(spec, min=0).flatten(1)
    p = a / (a.sum(dim=-1, keepdim=True) + 1e-12)
    entropy = -(p * torch.log(p + 1e-12)).sum(dim=-1)
    return 1. - entropy / math.log(a.shape[-1])


def information_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    The auxiliary "information" loss between a target `a` and its
    reconstruction `b`, each (batch, 1, n_samples):

        energy * (INFORMATION_NOISE_COST + entropy_deficit(residual))

    averaged over the batch, where residual is |a's magnitude spectrogram -
    b's|, and energy is its sum relative to a's.  So less residual energy is
    always better, structured energy costs more than noise-like energy, and
    only a perfect reconstruction gets 0.  The residual isn't clipped at 0,
    so overshooting the target costs as much as undershooting it.

    (jax_ae.py's version is the entropy deficit alone, which suits its greedy
    steps, each rewarded for the change it makes.  Here there's just one
    step, and that alone would ignore the residual's energy, and be at its
    worst, 1, for a perfect reconstruction.)
    """
    a = stft(a, 2048, 256, pad=False)
    b = stft(b, 2048, 256, pad=False)
    residual = torch.abs(a - b)
    energy = residual.flatten(1).sum(dim=-1) / (a.flatten(1).sum(dim=-1) + 1e-8)
    return (energy * (INFORMATION_NOISE_COST + entropy_deficit(residual))).mean()


# The self-supervised modes' synthetic instruments are drawn from these fixed
# ranges, never from a model's (or any learned instrument's) parameters or
# init, so they don't move as training does -- unless --guide-fraction asks
# for some to be guided by real audio instead (see GUIDE_FRACTION).  Each covers
# what's physically/audibly reasonable, rather than the neighborhood of one
# typical instrument.  Tension uses the (also fixed) TENSION_EXPONENT_RANGE:
# ~27 Hz to ~8.5 kHz with n_samples = 2 ** 17.
#
# The per-node scalars (mass, tension, damping, gain) are drawn in two
# stages: each layer of each instrument draws its own sub-range of the fixed
# range, then its nodes are uniform within that.  Drawing every node from the
# full range instead makes every instrument average out to about the same
# one: never all low, all short, etc.
#
# log10 of mass, i.e. of how hard a strike of a given force drives a node
SYNTHETIC_LOG10_MASS_RANGE = (-2., 0.5)
# compute_damping's raw input.  With LOG_SPACE_DAMPING, and 512-sample frames,
# -60 dB in anywhere from ~0.06 s to minutes
SYNTHETIC_DAMPING_RANGE = (-5., 3.)
# the (dry, filtered) weights
SYNTHETIC_FILTERS_MIX_RANGE = (-1., 1.)
# log10 of the gain into each node's tanh: clean to heavily saturated
SYNTHETIC_LOG10_GAIN_RANGE = (-1., 1.3)
# log10 of each layer's output gain.  For every layer but the last, this is
# the most FM it can apply to the next, in decades of tension (for the last,
# it's just level, which normalize_synthetic undoes)
SYNTHETIC_LOG10_OUTPUT_GAIN_RANGE = (-1., 0.2)
# routers are identity + U(-s, s), with log10 of s drawn from this range, once
# per router: from nodes that are all but independent, to (with 32 nodes) as
# much arriving from the other nodes as from a node's own channel
SYNTHETIC_LOG10_ROUTER_SPREAD_RANGE = (-3., -0.5)
# log10 of the size of each force, and of each tension/damping mod relative to
# TENSION_MOD_SCALE/DAMP_MOD_SCALE: 20 dB, from soft to hard
SYNTHETIC_LOG10_AMPLITUDE_RANGE = (-1., 0.)
# softmax logits: from even blends to all but pure excitations
SYNTHETIC_EXCITATION_LOGIT_RANGE = (-5., 5.)
# room weights are U(0, 1) ** this, so a few rooms dominate, and different
# ones each time; with 1, every instrument is in about the same average of
# all of them
SYNTHETIC_ROOM_EXPONENT = 8
# the (dry, wet) weights, before normalize_synthetic
SYNTHETIC_WET_DRY_RANGE = (-1., 1.)

# --- optional: real instruments as guideposts for the synthetic ones ---
#
# The fraction of synthetic instruments (chosen independently per example)
# whose known parameters come not from the fixed ranges above, but from the
# model's own estimate for a real clip, detached and jittered (see
# guided_synthetic_params).  Those examples sit near the instruments real
# audio calls for, as the model currently hears it, so unlike the fixed
# ranges they move as training does.  The rest still cover everything.  The
# forces and tension/damping mods stay random_synthetic_control_signals'.
# 0 disables it, and no real audio is read for it.  Set by --guide-fraction.
GUIDE_FRACTION = 0.
# Every guided value is scaled by 10 ** (GUIDE_JITTER * N(0, 1)),
# independently, so signs and zeros are kept.  The exceptions: damping, whose
# distance from 1 is scaled instead; the excitation mix, whose logits are
# shifted by the same amount; and the filters, kept as they are, since
# jittering the upsampled taps would undo compute_filters' low-pass
# guarantee.  0.1 is ~+/-26%, or ~+/-2 semitones of pitch via tension.  Set by
# --guide-jitter.
GUIDE_JITTER = 0.1


def _log_jitter(x: torch.Tensor) -> torch.Tensor:
    """x, each element scaled by 10 ** (GUIDE_JITTER * N(0, 1))"""
    return x * 10 ** (GUIDE_JITTER * torch.randn_like(x))


def guided_synthetic_params(
        model: 'InstrumentAutoencoder', guide_audio: torch.Tensor, batch_size: int
) -> Tuple[List[InstrumentDefinitionTensors], torch.Tensor, torch.Tensor]:
    """
    known (per-layer params, rooms, wet_dry) for batch_size synthetic
    instruments, each the model's estimate for a random clip of guide_audio,
    (batch, 1, n_samples), jittered (see GUIDE_JITTER).  Without gradients:
    these are targets, like any other known values.
    """
    with torch.no_grad():
        _, _, _, est_params, est_rooms, est_wet_dry = model.estimate_params(guide_audio)

        idx = torch.randint(0, guide_audio.shape[0], (batch_size,), device=guide_audio.device)

        # one excitation per instrument, shared by every layer, as estimated
        mix = est_params[0].excitation_mix[idx]
        excitation_mix = resolve_excitation_mix(torch.softmax(
            torch.log(mix + 1e-8) + GUIDE_JITTER * math.log(10) * torch.randn_like(mix), dim=-1))
        bow_tension = _log_jitter(est_params[0].bow_tension[idx])

        # compute_damping's range
        base = model.hyper_params.base_resonance
        lo, hi = base, 1 - (1 - base) * MIN_DAMPING_LOSS

        params = [
            InstrumentDefinitionTensors(
                mass=_log_jitter(p.mass[idx]),
                tension=_log_jitter(p.tension[idx]),
                filters=p.filters[idx],
                filters_mix=_log_jitter(p.filters_mix[idx]),
                force_router=_log_jitter(p.force_router[idx]),
                tension_router=_log_jitter(p.tension_router[idx]),
                damping=(1 - _log_jitter(1 - p.damping[idx])).clamp(lo, hi),
                gains=_log_jitter(p.gains[idx]),
                output_gain=_log_jitter(p.output_gain[idx]),
                excitation_mix=excitation_mix,
                bow_tension=bow_tension)
            for p in est_params
        ]
        return params, _log_jitter(est_rooms[idx]), _log_jitter(est_wet_dry[idx])


def _choose(mask: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """per batch item, a where mask (batch,) is set, otherwise b"""
    return torch.where(mask.view(-1, *([1] * (a.dim() - 1))), a, b)


def _choose_params(
        mask: torch.Tensor, a: InstrumentDefinitionTensors,
        b: InstrumentDefinitionTensors) -> InstrumentDefinitionTensors:
    """_choose, field by field"""
    return InstrumentDefinitionTensors(**{
        f.name: _choose(mask, getattr(a, f.name), getattr(b, f.name))
        for f in dataclass_fields(InstrumentDefinitionTensors)})


def random_synthetic_excitation(batch_size: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    one random excitation per instrument (see EXCITATIONS): a blend,
    (batch, 1, 3), and a bow tension, (batch, 1, 1).  As in the model,
    --excitation pins the blend.
    """
    mix = resolve_excitation_mix(torch.softmax(
        torch.zeros(batch_size, 1, len(EXCITATIONS), device=device).uniform_(
            *SYNTHETIC_EXCITATION_LOGIT_RANGE), dim=-1))
    bow_tension = compute_tension(
        torch.zeros(batch_size, 1, 1, device=device).uniform_(*TENSION_EXPONENT_RANGE))
    return mix, bow_tension


def random_synthetic_instrument(
        batch_size: int,
        n_nodes: int,
        filter_size: int,
        base_resonance: float,
        device,
        n_filter_taps: int = N_FILTER_TAPS,
        excitation: Tuple[torch.Tensor, torch.Tensor] = None) -> InstrumentDefinitionTensors:
    """
    excitation: (excitation_mix, bow_tension), from
    random_synthetic_excitation -- pass the same one to every layer, so the
    synthetic instrument has a single excitation like the model's.  If None,
    this layer draws its own.

    Randomly samples one layer's worth of known InstrumentDefinitionTensors
    for self_supervised's synthetic-data parameter-recovery loss, from the
    fixed SYNTHETIC_*_RANGEs (and TENSION_EXPONENT_RANGE). mass/tension/damping/filters go through the same compute_*
    helpers the model itself uses, so every known instrument is one the model
    can represent -- in particular, known filters are low-pass by
    construction too (see compute_filters), not plain white noise.
    """
    def uniform(lo_hi: Tuple[float, float], *shape: int) -> torch.Tensor:
        return torch.empty(batch_size, *shape, device=device).uniform_(*lo_hi)

    def per_node(lo_hi: Tuple[float, float]) -> torch.Tensor:
        """(batch, n_nodes, 1), uniform within a random sub-range of lo_hi per batch item"""
        start, end = uniform(lo_hi, 1, 1), uniform(lo_hi, 1, 1)
        return start + (end - start) * uniform((0., 1.), n_nodes, 1)

    mass = compute_mass(10 ** per_node(SYNTHETIC_LOG10_MASS_RANGE))
    tension = compute_tension(per_node(TENSION_EXPONENT_RANGE))
    damping = compute_damping(per_node(SYNTHETIC_DAMPING_RANGE), base_resonance)

    # only the taps' shape matters: filters are unit_norm'd when applied
    filters = compute_filters(uniform((-1., 1.), n_nodes, n_filter_taps), filter_size)
    filters_mix = uniform(SYNTHETIC_FILTERS_MIX_RANGE, n_nodes, 2)

    def router() -> torch.Tensor:
        spread = 10 ** uniform(SYNTHETIC_LOG10_ROUTER_SPREAD_RANGE, 1, 1)
        return torch.eye(n_nodes, device=device) + spread * uniform((-1., 1.), n_nodes, n_nodes)

    force_router = router()
    tension_router = router()

    gains = 10 ** per_node(SYNTHETIC_LOG10_GAIN_RANGE)[..., 0]
    output_gain = 10 ** uniform(SYNTHETIC_LOG10_OUTPUT_GAIN_RANGE, 1)

    if excitation is None:
        excitation = random_synthetic_excitation(batch_size, device)
    excitation_mix, bow_tension = excitation

    return InstrumentDefinitionTensors(
        mass=mass,
        tension=tension,
        filters=filters,
        filters_mix=filters_mix,
        force_router=force_router,
        tension_router=tension_router,
        damping=damping,
        gains=gains,
        output_gain=output_gain,
        excitation_mix=excitation_mix,
        bow_tension=bow_tension,
    )


def random_synthetic_control_signals(
        batch_size: int,
        n_nodes: int,
        n_frames: int,
        device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Randomly samples known control signals (forces, tension_mod, damp_mod)
    for self_supervised -- sparse, like real control signals are meant to
    be, rather than dense noise. `cs` (forces) gets its own sparsity budget,
    randomized per call across a 16-32 nonzero-element range, rather than
    reusing the model's overall n_to_keep (which is typically much larger);
    tension_mod/damp_mod match the n_to_keep=16 the model's own
    self.tension/self.damp heads already use.

    Which elements are nonzero and how large they are (see
    SYNTHETIC_LOG10_AMPLITUDE_RANGE) are drawn separately: keeping the
    largest of many uniform draws would leave them all within 1% of 1.
    """
    def sparse_signal(scale: float, n_to_keep: int):
        amplitude = 10 ** torch.zeros(
            batch_size, n_nodes, n_frames, device=device).uniform_(*SYNTHETIC_LOG10_AMPLITUDE_RANGE)
        return keep_most_salient(amplitude, torch.rand_like(amplitude), n_to_keep) * scale

    cs = sparse_signal(1.0, n_to_keep=randint(16, 32))
    tension_mod = sparse_signal(TENSION_MOD_SCALE, n_to_keep=16)
    damp_mod = sparse_signal(DAMP_MOD_SCALE, n_to_keep=16)
    return cs, tension_mod, damp_mod


def synthesize_known_signal(
        hyper: HyperParameters,
        cs: torch.Tensor,
        tension_mod: torch.Tensor,
        damp_mod: torch.Tensor,
        params_list: List[InstrumentDefinitionTensors],
        rooms: torch.Tensor,
        wet_dry_mix: torch.Tensor,
        verb: NeuralReverb,
        device) -> torch.Tensor:
    """
    Runs known instrument params/control signals through the same
    execute_parallel_layer stack InstrumentAutoencoder.forward uses, then
    applies reverb exactly as forward() does -- but using known rooms/
    wet_dry_mix (sampled alongside the other known parameters) rather than
    values derived from an encoder latent, since there's no such latent on
    the known/synthetic side. `verb` is the model's own NeuralReverb module
    (stateless wrt latents, so safe to reuse directly here), passed in so
    the synthetic target uses the same impulse responses the model does.
    """
    batch, n_nodes, _ = cs.shape

    static = StaticTensors(
        time=torch.linspace(0, 10, hyper.n_samples, device=device),
        damping=torch.zeros(1, n_nodes, 1, device=device).fill_(1),
        initial_displacement=torch.zeros(1, n_nodes, 1, device=device).fill_(1)
    )

    tm = None
    layer_outputs = []
    for params in params_list:
        if FORWARD_FORCE:
            tm, cs = execute_parallel_layer(
                instrument=params, hyper=hyper, static=static, forces=cs,
                damp_mod=damp_mod, tension_mod=tension_mod, tension_modifier=tm)
        else:
            tm, _cs = execute_parallel_layer(
                instrument=params, hyper=hyper, static=static, forces=cs,
                damp_mod=damp_mod, tension_mod=tension_mod, tension_modifier=tm)
        layer_outputs.append(tm)

    if SUM_LAYER_OUTPUTS:
        stacked = torch.stack(layer_outputs, dim=-1)
        uniform_mix = torch.ones(len(layer_outputs), device=device) / len(layer_outputs)
        tm = torch.einsum('bctl,l->bct', stacked, uniform_mix)
    else:
        tm = layer_outputs[-1]

    tm = torch.sum(tm, dim=1, keepdim=True)

    if not USE_REVERB:
        return tm * wet_dry_mix[:, 0, None, None]

    wet = verb.forward(tm, rooms)
    stacked = torch.stack([tm, wet], dim=-1)
    mixed = torch.einsum('bctm,bm->bct', stacked, wet_dry_mix)

    return mixed


def normalize_synthetic(
        audio: torch.Tensor, wet_dry_mix: torch.Tensor,
        epsilon: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Peak-normalizes synthetic examples, per batch item, to match the real
    AudioIterator batches (normalize=True, i.e. max_norm'd).  Random known
    params put raw synthetic peaks anywhere over several orders of magnitude,
    so without this the model would have to match an arbitrary level for
    synthetic examples, unlike for real ones.

    synthesize_known_signal's output is linear in wet_dry_mix (the last
    stage, both with and without reverb), so the same 1/peak factor is
    folded into the known wet_dry_mix: the known params still reproduce the
    normalized audio exactly, and instrument_param_loss stays consistent.
    """
    peak = torch.amax(torch.abs(audio), dim=(1, 2))
    scale = 1 / (peak + epsilon)
    return audio * scale[:, None, None], wet_dry_mix * scale[:, None]


# instrument_param_loss's weight on its forces term, relative to the rest of
# it (the instrument).  That term is an L1 summed over every frame (256 at
# 2 ** 17 samples), so its gradient into the shared encoder is large while the
# estimated forces are still dense: at init, unweighted, ~500x every
# instrument term's together, but only ~2x 6000 steps into a
# self_supervised_only run, once they're sparse.  This lets it lead early on,
# then puts it at about half the instrument's.  Set by --force-weight.
FORCE_WEIGHT = 0.2


def instrument_param_loss(
        known_cs: Union[torch.Tensor, None], est_cs: Union[torch.Tensor, None],
        known_tension_mod: torch.Tensor, est_tension_mod: torch.Tensor,
        known_damp_mod: torch.Tensor, est_damp_mod: torch.Tensor,
        known_params: List[InstrumentDefinitionTensors],
        est_params: List[InstrumentDefinitionTensors],
        known_rooms: torch.Tensor, est_rooms: torch.Tensor,
        known_wet_dry: torch.Tensor, est_wet_dry: torch.Tensor,
        node_terms: bool = True) -> torch.Tensor:
    """
    Compares estimated vs. known parameters/control signals for
    self_supervised's synthetic examples.

    The node axis (force_router's columns; tension_router's rows and
    columns; mass/tension/damping/gains; tension_mod/damp_mod) and the
    control-channel axis (cs; force_router's rows) are each only defined up
    to an arbitrary permutation -- nothing in the architecture ties either
    one to our synthetic generation's node/channel index order, since the
    model's own output only ever depends on these through operations
    (summing over nodes, routing-matrix contractions) that don't care about
    that ordering. A raw element-wise comparison would only be correctly
    zero at the one labeling, out of (n_nodes!)**2 equally valid ones, that
    happens to match ours -- so instead this compares permutation-invariant
    statistics in layers of decreasing strength:

    - force_router/tension_router: singular values. Permutation matrices
      are orthogonal, and SVD is invariant under A -> U A V for any
      orthogonal U, V, so this is an exact invariant to independent row/
      column permutation, no matching required.
    - cs (channel axis = control-channel identity) and tension_mod/
      damp_mod (channel axis = node identity): summed over that axis,
      giving a time series that's exactly invariant to it -- at the cost of
      no longer supervising *which* channel/node does what, only the net
      aggregate signal.
    - mass/tension/damping/gains: sorted along the node axis. Exact and
      assignment-free per field in isolation, but sorting each field
      independently doesn't guarantee the same permutation was used across
      fields, so this does not check whether e.g. the right mass got
      paired with the right damping within a node.

    excitation_mix and bow_tension are one value per instrument (shared by
    every layer), so they have no node permutation to worry about: compared
    directly, once (bow tension in log-space, as tension below).

    filters/filters_mix are left out of this loss: they're
    vector-valued per node, so there's no simple scalar sort key.
    matched_param_loss, which finds an actual node correspondence, covers
    them, and the pairing of fields within a node.

    Tension is compared in log-space: its real-space range (~1e4-1e8) is
    many orders of magnitude wider than every other field here, so a plain
    L1 difference on raw tension values would swamp the loss and make
    every other term irrelevant by comparison.

    The forces term is weighted by FORCE_WEIGHT.  known_cs and est_cs may
    both be None, to leave the forces out
    (parallel_hierarchical.py compares its events itself).

    node_terms=False leaves out the sorted fields and the routers' singular
    values, for use with matched_param_loss, which covers the same
    parameters.  The two can work against each other: once the right values
    are there but on the wrong nodes, the sorted terms are already at 0, and
    resist any node moving toward the one it's matched with.
    """
    loss = (
        torch.abs(known_tension_mod.sum(dim=1) - est_tension_mod.sum(dim=1)).sum()
        + torch.abs(known_damp_mod.sum(dim=1) - est_damp_mod.sum(dim=1)).sum()
    )
    if known_cs is not None:
        loss = loss + FORCE_WEIGHT * torch.abs(known_cs.sum(dim=1) - est_cs.sum(dim=1)).sum()
    # with --no-reverb, neither the known nor the estimated rooms, nor the
    # wet weight, are heard, so there's nothing there to recover; the dry
    # weight still is
    if USE_REVERB:
        loss = loss \
            + torch.abs(known_rooms - est_rooms).sum() \
            + torch.abs(known_wet_dry - est_wet_dry).sum()
    else:
        loss = loss + torch.abs(known_wet_dry[:, 0] - est_wet_dry[:, 0]).sum()

    loss = loss \
        + torch.abs(known_params[0].excitation_mix - est_params[0].excitation_mix).sum() \
        + torch.abs(
            torch.log10(known_params[0].bow_tension + 1e-8)
            - torch.log10(est_params[0].bow_tension + 1e-8)).sum()

    for kp, ep in zip(known_params, est_params):
        loss = loss + torch.abs(kp.output_gain - ep.output_gain).sum()
        if not node_terms:
            continue

        known_mass = torch.sort(kp.mass, dim=1).values
        est_mass = torch.sort(ep.mass, dim=1).values

        known_log_tension = torch.sort(torch.log10(kp.tension + 1e-8), dim=1).values
        est_log_tension = torch.sort(torch.log10(ep.tension + 1e-8), dim=1).values

        known_damping = torch.sort(kp.damping, dim=1).values
        est_damping = torch.sort(ep.damping, dim=1).values

        known_gains = torch.sort(kp.gains, dim=1).values
        est_gains = torch.sort(ep.gains, dim=1).values

        known_force_router_svals = torch.linalg.svdvals(kp.force_router)
        est_force_router_svals = torch.linalg.svdvals(ep.force_router)

        known_tension_router_svals = torch.linalg.svdvals(kp.tension_router)
        est_tension_router_svals = torch.linalg.svdvals(ep.tension_router)

        loss = loss \
            + torch.abs(known_mass - est_mass).sum() \
            + torch.abs(known_log_tension - est_log_tension).sum() \
            + torch.abs(known_damping - est_damping).sum() \
            + torch.abs(known_gains - est_gains).sum() \
            + torch.abs(known_force_router_svals - est_force_router_svals).sum() \
            + torch.abs(known_tension_router_svals - est_tension_router_svals).sum()

    return loss


# control_gram_loss's weight on its forces and its mods terms, relative to
# instrument_param_loss, as FORCE_WEIGHT is; 0 disables them.  Unweighted,
# their gradients into the (transformer) encoder have norms of ~0.03 and ~0.7
# at init, and ~1.4 and ~0.9 6000 steps into a self_supervised_only run, where
# the instrument terms' are ~30-50.  Set by --gram-weight and
# --mod-gram-weight.
GRAM_WEIGHT = 100.
MOD_GRAM_WEIGHT = 30.
# decay lengths, in frames, of the smoothing applied before each Gram matrix;
# 0 is none.  Unsmoothed, an event one frame off costs as much as one that's
# nowhere near, so the longer ones are what pull nearly-right events into place.
GRAM_DECAY_FRAMES = (0., 2., 8.)


def causal_smooth(x: torch.Tensor, decay_frames: float) -> torch.Tensor:
    """
    x, (..., time), with each value ringing on after it as
    exp(-t / decay_frames), scaled so a lone event has the same energy
    whatever the decay.  Strictly causal: no output depends on later input.
    """
    if decay_frames <= 0:
        return x
    t = torch.arange(x.shape[-1], device=x.device, dtype=x.dtype)
    lag = t[:, None] - t[None, :]
    kernel = torch.where(lag >= 0, torch.exp(-lag.clamp(min=0) / decay_frames), torch.zeros_like(lag))
    return (x @ kernel.T) * math.sqrt(1 - math.exp(-2 / decay_frames))


def gram_distance(known: List[torch.Tensor], est: List[torch.Tensor], eps: float = 1e-8) -> torch.Tensor:
    """
    How different the time x time Gram matrices of two sets of
    (batch, channels, time) signals are, averaged over GRAM_DECAY_FRAMES and
    summed over the batch.  The signals in a set share their channel axis,
    and are laid end to end in time (after smoothing, so none rings on into
    the next).

    Entry (s, t) is the inner product of frames s and t: how strongly the
    same channels are active at both.  Reordering channels leaves it
    unchanged, while moving an event to another channel, or in time, doesn't.

    The distance is |K - E| / (|K| + |E|), with Frobenius norms: 0 only when
    they're equal, level included, and at most 1.  A plain L1 is quadratic in
    the signals, so its gradients shrank ~1e5x as the estimated forces went
    from dense (at init) to sparse, and no one weight suited both.  It also
    scores silence better than misplaced events, where here silence is the
    worst there is (1, vs. ~0.7 for events of the right level, all misplaced).
    """
    def gram(signals: List[torch.Tensor], decay: float) -> torch.Tensor:
        x = torch.cat([causal_smooth(s, decay) for s in signals], dim=-1)
        return x.transpose(1, 2) @ x

    def norm(x: torch.Tensor) -> torch.Tensor:
        # eps keeps the gradient finite at 0
        return torch.sqrt((x ** 2).sum(dim=(1, 2)) + eps)

    total = 0.
    for decay in GRAM_DECAY_FRAMES:
        k, e = gram(known, decay), gram(est, decay)
        total = total + (norm(k - e) / (norm(k) + norm(e))).sum()
    return total / len(GRAM_DECAY_FRAMES)


def control_gram_loss(
        known_cs: torch.Tensor, est_cs: torch.Tensor,
        known_tension_mod: torch.Tensor, est_tension_mod: torch.Tensor,
        known_damp_mod: torch.Tensor, est_damp_mod: torch.Tensor) -> torch.Tensor:
    """
    Complements instrument_param_loss's channel-summed comparisons, which
    can't tell which events share a channel, with permutation-invariant ones
    that can (see gram_distance).  All signals are at the control rate.

    tension_mod and damp_mod share the node axis, so they're compared
    together, end to end in time: the cross terms check that the two land on
    the same nodes.  They're put back on the forces' ~unit scale first.

    A Gram matrix alone is blind to any rotation of the channels, not just
    reordering.  For non-negative signals, the channel sums rule most of
    that out: splitting an event between channels keeps the Gram matrix's
    diagonal only if it raises the sum.
    """
    loss = torch.zeros((), device=est_cs.device)
    if GRAM_WEIGHT > 0:
        loss = loss + GRAM_WEIGHT * gram_distance([known_cs], [est_cs])
    if MOD_GRAM_WEIGHT > 0:
        loss = loss + MOD_GRAM_WEIGHT * gram_distance(
            [known_tension_mod / TENSION_MOD_SCALE, known_damp_mod / DAMP_MOD_SCALE],
            [est_tension_mod / TENSION_MOD_SCALE, est_damp_mod / DAMP_MOD_SCALE])
    return loss


# matched_param_loss's weights on its signals (forces, mods) and on its
# per-node parameters, relative to instrument_param_loss; 0 disables either.
# Their encoder gradients' norms, weighted, are ~30-60 and ~25-35, vs. the
# instrument terms' ~30-50 (measured as for GRAM_WEIGHT).  Set by
# --match-signal-weight and --match-node-weight.
MATCH_SIGNAL_WEIGHT = 10.
MATCH_NODE_WEIGHT = 0.3


def signal_distance(known: torch.Tensor, est: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    |k - e| / (|k| + |e|) between (batch, channels, time) signals whose
    channels are in the same order, averaged over GRAM_DECAY_FRAMES and summed
    over the batch.  As gram_distance: from 0 to 1, where silence is 1.
    """
    def norm(x: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((x ** 2).sum(dim=(1, 2)) + eps)

    total = 0.
    for decay in GRAM_DECAY_FRAMES:
        k, e = causal_smooth(known, decay), causal_smooth(est, decay)
        total = total + (norm(k - e) / (norm(k) + norm(e))).sum()
    return total / len(GRAM_DECAY_FRAMES)


@torch.no_grad()
def signal_cost(known: torch.Tensor, est: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    (batch, known channels, est channels) squared distances between channels,
    averaged over GRAM_DECAY_FRAMES, relative to the known signal's mean
    energy per channel
    """
    total = sum(
        torch.cdist(causal_smooth(known, decay), causal_smooth(est, decay)) ** 2
        for decay in GRAM_DECAY_FRAMES) / len(GRAM_DECAY_FRAMES)
    return total / ((known ** 2).sum(dim=-1).mean(dim=-1)[:, None, None] + eps)


@torch.no_grad()
def assign(cost: torch.Tensor) -> torch.Tensor:
    """
    (batch, n, n) costs -> (batch, n) indices: the estimated row to pair with
    each known one, one-to-one, for the lowest total cost (the Hungarian
    algorithm, on the CPU)
    """
    # non-finite costs would raise here, before TrainingGuard can handle the
    # bad step; the loss itself still carries them
    c = torch.nan_to_num(cost.float(), nan=1e6, posinf=1e6, neginf=-1e6).cpu().numpy()
    return torch.stack([
        torch.from_numpy(linear_sum_assignment(x)[1]) for x in c]).to(cost.device)


def reorder(x: torch.Tensor, index: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """x, (batch, ...), with `dim` put in the order of index, (batch, n)"""
    shape = [1] * x.dim()
    shape[0], shape[dim] = index.shape
    return torch.take_along_dim(x, index.view(shape), dim=dim)


def node_features(p: InstrumentDefinitionTensors) -> torch.Tensor:
    """
    one layer's per-node scalars, (batch, nodes, 5), each on a scale where
    differences of ~1 are large: log10 tension, log10 of the damping *loss*
    (so a resonance twice as long differs as much wherever it is), mass, gain
    and the dry weight
    """
    return torch.cat([
        torch.log10(p.tension + 1e-8),
        torch.log10(1 - p.damping + 1e-8),
        p.mass,
        p.gains[..., None],
        p.filters_mix[..., :1],
    ], dim=-1)


def wet_filters(p: InstrumentDefinitionTensors) -> torch.Tensor:
    """
    (batch, nodes, taps): each node's filter as it's heard, unit_norm'd and
    scaled by its wet weight, so flipping the sign of both changes nothing
    """
    return unit_norm(p.filters) * p.filters_mix[..., 1:]


def routed_forces(cs: torch.Tensor, params: List[InstrumentDefinitionTensors]) -> List[torch.Tensor]:
    """the forces that reach each layer's nodes, as execute_parallel_layer routes them"""
    routed = []
    for p in params:
        forces = torch.einsum('bct,bcd->bdt', cs, p.force_router)
        routed.append(forces)
        if FORWARD_FORCE:
            cs = forces
    return routed


def node_param_loss(
        known_params: List[InstrumentDefinitionTensors],
        est_params: List[InstrumentDefinitionTensors],
        nodes: torch.Tensor, channels: torch.Tensor) -> torch.Tensor:
    """
    compares every layer's per-node parameters, filters and routers directly.
    nodes, channels: (batch, n), which estimated node/control channel goes
    with each known one (see assign)
    """
    loss = 0.
    for i, (kp, ep) in enumerate(zip(known_params, est_params)):
        filter_error = wet_filters(kp) - reorder(wet_filters(ep), nodes)
        rows = nodes if FORWARD_FORCE and i > 0 else channels
        force_router = reorder(reorder(ep.force_router, rows, dim=1), nodes, dim=2)
        loss = loss \
            + torch.abs(node_features(kp) - reorder(node_features(ep), nodes)).sum() \
            + torch.sqrt((filter_error ** 2).sum(dim=-1) + 1e-8).sum() \
            + torch.abs(kp.force_router - force_router).sum()
        # nothing is routed into the first layer's tension
        if i > 0:
            tension_router = reorder(reorder(ep.tension_router, nodes, dim=1), nodes, dim=2)
            loss = loss + torch.abs(kp.tension_router - tension_router).sum()
    return loss


def matched_param_loss(
        known_cs: torch.Tensor, est_cs: torch.Tensor,
        known_tension_mod: torch.Tensor, est_tension_mod: torch.Tensor,
        known_damp_mod: torch.Tensor, est_damp_mod: torch.Tensor,
        known_params: List[InstrumentDefinitionTensors],
        est_params: List[InstrumentDefinitionTensors]) -> torch.Tensor:
    """
    Finds which estimated node is which known node, and likewise for control
    channels, then compares them directly.  Where instrument_param_loss sorts
    each field by itself, this checks that the right mass is on the node with
    the right tension, struck at the right times, and so on, and covers the
    filters and individual router weights.

    There are just two orders to find per example:
      - nodes, one order for every layer, since tension_mod and damp_mod are
        added to the same node indices in all of them.  Paired by their
        parameters, their mods and the forces that reach them; the last don't
        depend on the order of control channels, so nodes can go first.
      - control channels, by their signals and router weights

    The pairing itself has no gradient, only the comparison does.  It's
    redone every step, so it may jump around while estimates are still poor.
    """
    tension_mods = known_tension_mod / TENSION_MOD_SCALE, est_tension_mod / TENSION_MOD_SCALE
    damp_mods = known_damp_mod / DAMP_MOD_SCALE, est_damp_mod / DAMP_MOD_SCALE
    routed = list(zip(routed_forces(known_cs, known_params), routed_forces(est_cs, est_params)))
    layers = list(zip(known_params, est_params))

    with torch.no_grad():
        node_cost = signal_cost(*tension_mods) + signal_cost(*damp_mods)
        for (kp, ep), (kf, ef) in zip(layers, routed):
            node_cost = node_cost \
                + torch.cdist(node_features(kp), node_features(ep), p=1) \
                + torch.cdist(wet_filters(kp), wet_filters(ep)) \
                + signal_cost(kf, ef)
        nodes = assign(node_cost)

        channel_cost = signal_cost(known_cs, est_cs)
        # with FORWARD_FORCE, only the first layer hears the control channels
        for kp, ep in layers[:1] if FORWARD_FORCE else layers:
            channel_cost = channel_cost + torch.cdist(
                kp.force_router, reorder(ep.force_router, nodes, dim=2), p=1)
        channels = assign(channel_cost)

    loss = torch.zeros((), device=est_cs.device)

    if MATCH_SIGNAL_WEIGHT > 0:
        signals = signal_distance(known_cs, reorder(est_cs, channels)) \
            + signal_distance(tension_mods[0], reorder(tension_mods[1], nodes)) \
            + signal_distance(damp_mods[0], reorder(damp_mods[1], nodes)) \
            + sum(signal_distance(kf, reorder(ef, nodes)) for kf, ef in routed) / len(routed)
        loss = loss + MATCH_SIGNAL_WEIGHT * signals

    if MATCH_NODE_WEIGHT > 0:
        loss = loss + MATCH_NODE_WEIGHT * node_param_loss(known_params, est_params, nodes, channels)

    return loss


# --- checkpointing and NaN/Inf-gradient forensics, shared by the training loops ---

# a numbered checkpoint (model + optimizer + step) every this many *taken*
# steps, keeping the most recent CHECKPOINT_KEEP of them, plus latest.pt
CHECKPOINT_EVERY = 1000
CHECKPOINT_KEEP = 5
CHECKPOINT_ROOT = 'checkpoints/parallel'
# on a non-finite gradient, everything needed to replay that exact step
# (the inputs, the model/optimizer state that produced it, the loss terms)
# is written here; replay with diagnose_parallel_nan.py replay <path>
NAN_DUMP_ROOT = 'nan_dumps/parallel'
# dump the first bad step of each streak, up to this many dumps per run
MAX_NAN_DUMPS = 5
# give up (rather than skip forever) after this many bad steps in a row; the
# parameters can't change while every step is skipped, so a long streak
# means the *model*, not one batch, has gone bad -- resume from a checkpoint
MAX_CONSECUTIVE_BAD_STEPS = 100


def audio_stats(x: torch.Tensor) -> List[dict]:
    """
    per batch item stats for a (batch, 1, n_samples) clip, chosen to test
    the "near-silence normalized into a roar" hypothesis
    """
    x = x.detach().float().reshape(x.shape[0], -1)
    out = []
    for item in x:
        absmax = item.abs().max()
        rms_ = item.pow(2).mean().sqrt()
        out.append(dict(
            finite=bool(torch.isfinite(item).all()),
            absmax=absmax.item(),
            max=item.max().item(),
            min=item.min().item(),
            rms=rms_.item(),
            dc=item.mean().item(),
            # 1.0 for any clip peak-normalized by |x|; >> 1 means it was
            # normalized by something smaller than its true peak
            crest_db=(20 * torch.log10(absmax / (rms_ + 1e-20) + 1e-20)).item(),
            frac_zero=(item == 0).float().mean().item(),
        ))
    return out


def nonfinite_grads(model: nn.Module) -> dict:
    """{param name: (n_nan, n_inf, numel)} for each param with a bad gradient"""
    bad = {}
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        n_nan = torch.isnan(p.grad).sum().item()
        n_inf = torch.isinf(p.grad).sum().item()
        if n_nan or n_inf:
            bad[name] = (n_nan, n_inf, p.grad.numel())
    return bad


def grad_diagnostics(model: nn.Module) -> dict:
    """
    over the finite gradient entries: the global L2 norm, the largest |g|,
    and which parameter has the largest gradient norm.  One GPU sync.
    """
    names, norms, maxes = [], [], []
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        g = torch.nan_to_num(p.grad.detach().float(), nan=0., posinf=0., neginf=0.)
        names.append(name)
        norms.append(torch.linalg.vector_norm(g))
        maxes.append(g.abs().max())
    norms = torch.stack(norms)
    stats = torch.stack([torch.linalg.vector_norm(norms), torch.stack(maxes).max(), norms.argmax().float()]).tolist()
    return dict(grad_norm=stats[0], grad_max=stats[1], grad_top=names[int(stats[2])])


def format_diagnostics(d: dict, n_samples: int = None) -> str:
    """
    one line; flags (!) a log10 tension past its soft ceiling (see
    tension_ceiling, which needs n_samples; ~12.2 at 2 ** 17) -- where its
    gradient fades -- an FM exponent over 5 decades, or a mass within 10x of
    compute_mass's 1e-5 floor
    """
    ceiling = math.inf if n_samples is None else tension_ceiling(synthetic_dt(n_samples))
    parts = []
    for k, v in d.items():
        if isinstance(v, float):
            warn = (k in ('log10_tension', 'log10_bow_tension') and v > ceiling) \
                or (k == 'fm_exponent' and v > 5) \
                or (k == 'mass_min' and v < 1e-4)
            parts.append(f'{k}={v:.4g}{"!" if warn else ""}')
        else:
            parts.append(f'{k}={v}')
    return ' '.join(parts)


def param_health(model: nn.Module, top: int = 8) -> List[Tuple[str, float, bool]]:
    """the parameters with the largest magnitude, and whether all are finite"""
    rows = [
        (name, p.detach().abs().max().item(), bool(torch.isfinite(p).all()))
        for name, p in model.named_parameters()]
    rows.sort(key=lambda r: (r[2], -r[1]))
    return rows[:top]


def _to_cpu(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu()
    if isinstance(x, (list, tuple)):
        return type(x)(_to_cpu(v) for v in x)
    if isinstance(x, dict):
        return {k: _to_cpu(v) for k, v in x.items()}
    if hasattr(x, '__dataclass_fields__'):
        return type(x)(**{k: _to_cpu(getattr(x, k)) for k in x.__dataclass_fields__})
    return x


def run_config() -> dict:
    """the module-level switches a replay needs to rebuild the same model/loss"""
    return {k: v for k, v in globals().items()
            if k.isupper() and isinstance(v, (bool, int, float, str, tuple, type(None)))}


class TrainingGuard:
    """
    Wraps the optimizer step of a training loop:
      - every step: gradient stats (grad_diagnostics) and the forward pass's
        overflow warning signs (FORWARD_DIAGNOSTICS), in self.diagnostics
      - finite gradients: step (unclipped), and checkpoint every CHECKPOINT_EVERY steps
      - non-finite gradients: skip the step, and on the first bad step of a
        streak, dump everything needed to replay it, and print a summary
      - MAX_CONSECUTIVE_BAD_STEPS in a row: stop, pointing at the last checkpoint
    """

    def __init__(
            self, mode: str, model: nn.Module, optim: Optimizer, model_kwargs: dict,
            adversary: 'Adversary' = None):
        stamp = time.strftime('%Y%m%d-%H%M%S')
        self.mode = mode
        self.model = model
        self.optim = optim
        self.model_kwargs = model_kwargs
        # checkpointed and restored with the model, if given
        self.adversary = adversary
        self.checkpoint_dir = os.path.join(CHECKPOINT_ROOT, mode, stamp)
        self.dump_dir = os.path.join(NAN_DUMP_ROOT, mode, stamp)
        self.step = 0
        self.consecutive_bad = 0
        self.total_bad = 0
        self.n_dumps = 0
        self.last_checkpoint = None
        self.last_loss = None
        self.diagnostics = {}
        self.last_diagnostics = None
        read_forward_diagnostics()  # drop anything recorded before training

    def format_diagnostics(self, diagnostics: dict = None) -> str:
        return format_diagnostics(
            self.diagnostics if diagnostics is None else diagnostics, getattr(self.model, 'n_samples', None))

    def resume(self, path: str) -> int:
        state = torch.load(path, map_location=device, weights_only=False)
        self.model.load_state_dict(state['model'])
        self.optim.load_state_dict(state['optim'])
        if self.adversary is not None:
            if state.get('adversary') is not None:
                self.adversary.load_state_dict(state['adversary'])
            else:
                print(f'{path} has no discriminator; starting a new one')
        self.step = state['step']
        self.last_checkpoint = path
        print(f'resumed from {path} at step {self.step}')
        return self.step

    def _save(self, path: str, **extra):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(dict(
            step=self.step,
            mode=self.mode,
            model=_to_cpu(self.model.state_dict()),
            optim=self.optim.state_dict(),
            model_kwargs=self.model_kwargs,
            config=run_config(),
            adversary=None if self.adversary is None else self.adversary.state_dict(),
            **extra), path)

    def checkpoint(self):
        path = os.path.join(self.checkpoint_dir, f'step{self.step:08d}.pt')
        self._save(path, last_loss=self.last_loss)
        self._save(os.path.join(self.checkpoint_dir, 'latest.pt'), last_loss=self.last_loss)
        for old in sorted(glob.glob(os.path.join(self.checkpoint_dir, 'step*.pt')))[:-CHECKPOINT_KEEP]:
            os.remove(old)
        self.last_checkpoint = path
        print(f'checkpoint: {path}')

    def __call__(self, inputs: dict, losses: dict) -> bool:
        """
        call after loss.backward(), in place of the clip/optim.step(). inputs:
        every tensor the step was computed from (for a replay); losses: the
        named loss terms (tensors). Returns whether the step was taken.
        """
        bad = nonfinite_grads(self.model)
        self.diagnostics = {**grad_diagnostics(self.model), **read_forward_diagnostics()}

        if not bad:
            self.optim.step()
            self.step += 1
            self.consecutive_bad = 0
            self.last_loss = {k: float(v.detach()) if isinstance(v, torch.Tensor) else float(v) for k, v in losses.items()}
            self.last_diagnostics = self.diagnostics
            if self.step % CHECKPOINT_EVERY == 0:
                self.checkpoint()
            return True

        self.consecutive_bad += 1
        self.total_bad += 1
        loss_values = {k: float(v.detach()) if isinstance(v, torch.Tensor) else float(v) for k, v in losses.items()}
        print(
            f'Warning: NaN/Inf gradients at step {self.step} '
            f'({self.consecutive_bad} in a row, {self.total_bad} total), skipping. '
            f'{len(bad)} params affected; losses: {loss_values}\n'
            f'  {self.format_diagnostics()}')

        if self.consecutive_bad == 1 and self.n_dumps < MAX_NAN_DUMPS:
            self.dump(inputs, loss_values, bad)

        if self.consecutive_bad >= MAX_CONSECUTIVE_BAD_STEPS:
            raise SystemExit(
                f'{self.consecutive_bad} consecutive NaN/Inf-gradient steps: the parameters '
                f'have stopped changing, so this will not recover on its own. '
                f'Last checkpoint: {self.last_checkpoint}; dumps in {self.dump_dir}')
        return False

    def dump(self, inputs: dict, loss_values: dict, bad: dict):
        path = os.path.join(self.dump_dir, f'step{self.step:08d}.pt')
        stats = {k: audio_stats(v) for k, v in inputs.items()
                 if isinstance(v, torch.Tensor) and v.dim() == 3 and v.shape[1] == 1}
        self._save(
            path,
            inputs=_to_cpu(inputs),
            losses=loss_values,
            bad_grads=bad,
            diagnostics=self.diagnostics,
            audio_stats=stats,
            last_good_loss=self.last_loss,
            last_good_diagnostics=self.last_diagnostics)
        self.n_dumps += 1

        print(f'  dumped to {path}')
        for name, items in stats.items():
            for j, s in enumerate(items):
                print(f'  {name}[{j}]: ' + ', '.join(
                    f'{k}={v:.3g}' if isinstance(v, float) else f'{k}={v}' for k, v in s.items()))
        worst = sorted(bad.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))[:8]
        for name, (n_nan, n_inf, n) in worst:
            print(f'  grad {name}: {n_nan} nan, {n_inf} inf of {n}')
        for name, mx, finite in param_health(self.model, top=4):
            print(f'  param {name}: max |p| = {mx:.3g}{"" if finite else " (NON-FINITE)"}')


def make_model_kwargs(n_samples: int, n_nodes: int, n_layers: int, n_to_keep: int) -> dict:
    """InstrumentAutoencoder's constructor args, as every training mode builds it"""
    return dict(
        n_samples=n_samples,
        n_nodes=n_nodes,
        control_rate=512,
        n_layers=n_layers,
        channels=CHANNELS,
        filter_size=FILTER_SIZE,
        n_to_keep=n_to_keep,
        base_resonance=BASE_RESONANCE,
        tension_dict_seed=randint(0, int(1e5)))


def real_example_loss(model: 'InstrumentAutoencoder', batch: torch.Tensor) -> Tuple[torch.Tensor, dict]:
    """
    the reconstruction loss for a real (or any un-labelled) example: train_ae's
    loss, and self_supervised's real half. Returns (loss, {terms and outputs})
    """
    control_signal, recon = model.forward(batch)
    # if we are "hard" sparsifying, then don't bother with sparsity loss
    sparsity_coeff = 0 if SPARSIFY else 1
    info_loss = information_loss(batch, maybe_max_norm(recon))
    loss = loss_func(batch, maybe_max_norm(recon)) \
        + (sparsity_penalty(control_signal) * SPARSITY_LOSS_COEFF * sparsity_coeff) \
        + (info_loss * INFORMATION_COEFF)
    sparsity = (control_signal > 0).sum() / control_signal.numel()
    return loss, dict(
        control_signal=control_signal, recon=recon, info_loss=info_loss, sparsity=sparsity,
        resonance=resonance_stats(model.last_resonances))


def sort_nodes_by_pitch(params: List[InstrumentDefinitionTensors]) -> List[InstrumentDefinitionTensors]:
    """
    the same instrument, with its nodes (and the control channels, which the
    routers mostly map one-to-one to them) ordered by the last, audible
    layer's tension, low to high, so that neighbours on the axis sound alike
    """
    order = torch.argsort(params[-1].tension[..., 0], dim=1)
    per_node = ('mass', 'tension', 'filters', 'filters_mix', 'damping', 'gains')
    routers = ('force_router', 'tension_router')
    return [
        replace(
            p,
            **{name: reorder(getattr(p, name), order) for name in per_node},
            **{name: reorder(reorder(getattr(p, name), order, dim=1), order, dim=2) for name in routers})
        for p in params]


def make_synthetic_example(
        model: 'InstrumentAutoencoder', batch_size: int, device, known_cs: torch.Tensor = None,
        guide_audio: torch.Tensor = None, sort_nodes: bool = False,
        known_mods: Tuple[torch.Tensor, torch.Tensor] = None) -> dict:
    """
    known params/control signals -> known (peak-normalized) audio, for
    self_supervised and self_supervised_only.  Every known value is drawn
    from a fixed distribution (see SYNTHETIC_*_RANGE); `model` only supplies
    shapes, constants and the (fixed, recorded) impulse responses -- except,
    when guide_audio is given, for the instruments GUIDE_FRACTION picks, which
    are `model`'s jittered estimates for it (see guided_synthetic_params).

    known_cs: the forces to use, (batch, nodes, n_frames) or (batch, nodes,
    n_samples), instead of random_synthetic_control_signals' raster

    guide_audio: real clips, (batch, 1, n_samples), of any batch size.
    Ignored when GUIDE_FRACTION is 0.

    sort_nodes: order the known instrument's nodes by pitch (see
    sort_nodes_by_pitch).  The channels of known_cs and known_mods, when
    given, are taken to be in that order.

    known_mods: the (tension_mod, damp_mod) to use, each (batch, nodes,
    n_frames), instead of random_synthetic_control_signals' rasters

    The returned `guided` is (batch,) bool: which instruments were guided.
    """
    hyper = model.hyper_params
    n_nodes = model.n_nodes
    raster_cs, known_tension_mod, known_damp_mod = random_synthetic_control_signals(
        batch_size=batch_size, n_nodes=n_nodes, n_frames=model.n_frames, device=device)
    if known_cs is None:
        known_cs = raster_cs
    if known_mods is not None:
        known_tension_mod, known_damp_mod = known_mods
    known_excitation = random_synthetic_excitation(batch_size, device)
    known_params = [
        random_synthetic_instrument(
            batch_size=batch_size, n_nodes=n_nodes, filter_size=model.filter_size,
            base_resonance=hyper.base_resonance, device=device,
            excitation=known_excitation)
        for _ in range(model.n_layers)
    ]
    known_rooms = torch.rand(batch_size, model.verb.n_rooms, device=device) ** SYNTHETIC_ROOM_EXPONENT
    known_wet_dry = torch.empty(batch_size, 2, device=device).uniform_(*SYNTHETIC_WET_DRY_RANGE)

    guided = torch.zeros(batch_size, dtype=torch.bool, device=device)
    if guide_audio is not None and GUIDE_FRACTION > 0:
        guided = torch.rand(batch_size, device=device) < GUIDE_FRACTION
        # skip the encoder pass when nothing was picked
        if guided.any():
            guide_params, guide_rooms, guide_wet_dry = guided_synthetic_params(
                model, guide_audio, batch_size)
            known_params = [_choose_params(guided, g, k) for g, k in zip(guide_params, known_params)]
            known_rooms = _choose(guided, guide_rooms, known_rooms)
            known_wet_dry = _choose(guided, guide_wet_dry, known_wet_dry)

    if sort_nodes:
        known_params = sort_nodes_by_pitch(known_params)

    synthetic_audio = synthesize_known_signal(
        hyper=hyper,
        cs=known_cs, tension_mod=known_tension_mod, damp_mod=known_damp_mod,
        params_list=known_params, rooms=known_rooms, wet_dry_mix=known_wet_dry,
        verb=model.verb, device=device)
    synthetic_audio, known_wet_dry = normalize_synthetic(synthetic_audio, known_wet_dry)
    return dict(
        synthetic_audio=synthetic_audio,
        known_cs=known_cs, known_tension_mod=known_tension_mod, known_damp_mod=known_damp_mod,
        known_params=known_params, known_rooms=known_rooms, known_wet_dry=known_wet_dry,
        guided=guided)


# the self-supervised modes' weight on the parameter-recovery loss
# (instrument_param_loss), relative to the reconstruction loss.  Don't judge
# it by the losses' values (at init, ~560 vs. ~3e4 with multiband, ~50x): the
# reconstruction's gradients, through the oscillators, are far larger.
# Measured at init (self_supervised_only defaults, unweighted, multiband),
# the ratio of the two gradients' norms per parameter tensor -- what matters
# under Adam, which normalizes each parameter separately -- has a median of
# ~4e7 and a 10th percentile of ~2e3, so with a weight of 1 the parameter
# loss steered almost nothing but room_mix.  With 1e6:
#   - most of the encoder: reconstruction still ~30-40x larger, so the
#     parameter loss has a say without taking over
#   - room_mix, the gains, and the other ~10% least-reached tensors: the
#     parameter loss dominates
#   - the tension path (to_bow_tension, hyper_networks.*.to_tension, ratios
#     ~4e8-2e9): reconstruction still wins by 100-1000x.  If tension
#     recovery lags, tame those gradients rather than raising this further.
# The ratios may well drift as training goes on.  Set by --param-weight.
PARAM_WEIGHT = 1e4


def synthetic_example_loss(model: 'InstrumentAutoencoder', example: dict) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """
    (reconstruction loss, parameter-recovery loss -- instrument_param_loss
    plus control_gram_loss and matched_param_loss -- times PARAM_WEIGHT, {terms and outputs}) for a
    make_synthetic_example example
    """
    synthetic_audio = example['synthetic_audio']
    _, synth_recon = model.forward(synthetic_audio)
    synth_info_loss = information_loss(maybe_max_norm(synthetic_audio), maybe_max_norm(synth_recon))
    synth_recon_loss = loss_func(maybe_max_norm(synthetic_audio), maybe_max_norm(synth_recon)) \
        + (synth_info_loss * INFORMATION_COEFF)

    est_cs, est_tension_mod, est_damp_mod, est_params, est_rooms, est_wet_dry = \
        model.estimate_params(synthetic_audio)
    param_loss = PARAM_WEIGHT * instrument_param_loss(
        example['known_cs'], est_cs,
        example['known_tension_mod'], est_tension_mod,
        example['known_damp_mod'], est_damp_mod,
        example['known_params'], est_params,
        example['known_rooms'], est_rooms,
        example['known_wet_dry'], est_wet_dry,
        # matching covers these, and they'd resist it
        node_terms=MATCH_NODE_WEIGHT <= 0)
    gram_loss = PARAM_WEIGHT * control_gram_loss(
        example['known_cs'], est_cs,
        example['known_tension_mod'], est_tension_mod,
        example['known_damp_mod'], est_damp_mod)
    match_loss = PARAM_WEIGHT * matched_param_loss(
        example['known_cs'], est_cs,
        example['known_tension_mod'], est_tension_mod,
        example['known_damp_mod'], est_damp_mod,
        example['known_params'], est_params)
    return synth_recon_loss, param_loss + gram_loss + match_loss, dict(
        synth_recon=synth_recon, synth_info_loss=synth_info_loss, gram_loss=gram_loss, match_loss=match_loss,
        est_cs=est_cs, est_tension_mod=est_tension_mod, est_damp_mod=est_damp_mod)


# --- the optional adversarial loss ---

# the training modes' weight on the adversarial (generator) loss, added to the
# reconstruction loss; 0 disables it, and the discriminator isn't built.
# Reconstructions are judged against their own targets: the real examples in
# train/self_supervised, the synthetic ones in self_supervised_only.  Scale:
# at init (untrained discriminator, 2 ** 17 samples), dense_loss's gradient
# with respect to the reconstruction is ~1.7e6x the unweighted generator
# loss's, so 1e4 to 1e5 is a place to start; the discriminator's gradients
# grow as it learns.  Set by --adv-weight.
ADV_WEIGHT = 0.
ADV_LEARNING_RATE = 1e-4


class Discriminator(nn.Module):
    """
    A small, MelGAN-style waveform discriminator: strided, grouped 1D
    convolutions down to one logit per 64 samples, (batch, 1, n_samples) ->
    (batch, 1, n_samples // 64).  Every convolution is left-padded only, so
    each logit depends on no sample after its own frame.
    """

    def __init__(self, channels: int = 16, max_channels: int = 256):
        super().__init__()

        def conv(c_in: int, c_out: int, kernel: int, stride: int = 1, groups: int = 1) -> nn.Module:
            return weight_norm(nn.Conv1d(c_in, c_out, kernel, stride=stride, groups=groups))

        # (conv, its left padding)
        layers = [(conv(1, channels, 15), 14)]
        c = channels
        for _ in range(3):
            c_out = min(c * 4, max_channels)
            layers.append((conv(c, c_out, 41, stride=4, groups=c // 4), 40 - 3))
            c = c_out
        layers.append((conv(c, c, 5), 4))
        self.layers = nn.ModuleList([layer for layer, _ in layers])
        self.pads = [pad for _, pad in layers]
        self.out = conv(c, 1, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer, pad in zip(self.layers, self.pads):
            x = F.leaky_relu(layer(F.pad(x, (pad, 0))), 0.2)
        return self.out(F.pad(x, (2, 0)))


class Adversary:
    """
    A Discriminator and its own optimizer, trained alongside a model with
    least-squares GAN losses.  Each training step:

        loss = loss + adversary.generator_loss(recon)   # before backward
        ...
        adversary.discriminator_step(target, recon)     # after the model's step

    The discriminator isn't in the model's optimizer, so the generator loss
    only moves the model.
    """

    def __init__(self, weight: float):
        self.weight = weight
        self.disc = Discriminator().to(device)
        self.optim = Adam(self.disc.parameters(), lr=ADV_LEARNING_RATE, betas=(0.5, 0.9))
        self.last_disc_loss = math.nan

    def _set_trainable(self, trainable: bool):
        for p in self.disc.parameters():
            p.requires_grad_(trainable)

    def generator_loss(self, fake: torch.Tensor) -> torch.Tensor:
        """
        weight * how far the discriminator is from calling `fake` real:
        (D(fake) - 1) ** 2, averaged over frames and summed over the batch,
        as dense_loss is
        """
        self._set_trainable(False)
        try:
            d = self.disc(fake)
        finally:
            self._set_trainable(True)
        return self.weight * ((d - 1) ** 2).mean(dim=(1, 2)).sum()

    def discriminator_step(self, real: torch.Tensor, fake: torch.Tensor) -> float:
        """one discriminator update; returns its loss, skipping non-finite steps"""
        self.optim.zero_grad()
        d_real = self.disc(real.detach())
        d_fake = self.disc(fake.detach())
        loss = ((d_real - 1) ** 2).mean() + (d_fake ** 2).mean()
        loss.backward()
        if all(p.grad is None or torch.isfinite(p.grad).all() for p in self.disc.parameters()):
            self.optim.step()
        self.last_disc_loss = loss.item()
        return self.last_disc_loss

    def state_dict(self) -> dict:
        return dict(disc=_to_cpu(self.disc.state_dict()), optim=self.optim.state_dict())

    def load_state_dict(self, state: dict):
        self.disc.load_state_dict(state['disc'])
        self.optim.load_state_dict(state['optim'])


def make_adversary() -> Union[Adversary, None]:
    """an Adversary, or None when ADV_WEIGHT is 0"""
    return Adversary(ADV_WEIGHT) if ADV_WEIGHT > 0 else None


# the oldest logged results are deleted to keep each collection under this
COLLECTION_SIZE_LIMIT_MB = 2048


def make_collection(name: str) -> SqliteCollection:
    """
    where a training run's logged results go, <name>.sqlite.  SQLite, not
    LMDB: conjure's LmdbCollection is opened without locking and shared, via
    fork, with serve_conjure's worker, which can segfault if it reads the
    feed while training writes (the more loggers, the likelier).
    """
    return SqliteCollection(path=f'{name}.sqlite', size_limit_mb=COLLECTION_SIZE_LIMIT_MB)


def image_loggers(names: List[str], collection) -> List[conjure.Conjure]:
    """loggers for (batch, rows, frames) images in [0, 1], showing the first example"""
    return list(loggers(
        names,
        SupportedContentType.Spectrogram.value,
        lambda x: x.data.cpu().numpy()[0],
        collection,
        NumpySerializer(),
        NumpyDeserializer()))


# the synthetic example's control signals, each known one followed by the
# model's estimate of it, in log_synthetic_control's order.  (conjure looks
# entries up by name prefix, so no logger's name may be a prefix of another's)
SYNTHETIC_CONTROL_LOGGERS = [
    'known-forces', 'est-forces',
    'known-tensionmod', 'est-tensionmod',
    'known-dampmod', 'est-dampmod',
]


@torch.no_grad()
def log_synthetic_control(control_loggers: List[conjure.Conjure], example: dict, synth: dict):
    """
    Logs the first synthetic example's known and estimated control signals;
    control_loggers are image_loggers(SYNTHETIC_CONTROL_LOGGERS, ...).  Nodes
    aren't in the same order in the two (see instrument_param_loss), so only
    timing is comparable between them, not rows.  Each image is scaled by its
    own peak, so levels aren't either.
    """
    images = []
    for name, to_image in (
            ('cs', control_image),
            ('tension_mod', signed_control_image),
            ('damp_mod', signed_control_image)):
        images.append(to_image(example[f'known_{name}'][:1]))
        images.append(to_image(synth[f'est_{name}'][:1]))
    for logger, image in zip(control_loggers, images):
        logger(image)


def train_ae(batch_size: int, n_nodes: int, n_samples: int, n_layers: int, n_to_keep: int, resume: str = None):
    samplerate = 22050

    model_kwargs = make_model_kwargs(n_samples, n_nodes, n_layers, n_to_keep)
    analysis_model = InstrumentAutoencoder(**model_kwargs).to(device)

    stream = AudioIterator(
        batch_size=batch_size,
        n_samples=n_samples,
        samplerate=samplerate,
        normalize=True)

    collection = make_collection('parallel')

    # random: the first example's estimated instrument, driven by a sparse
    # (4-8 event) random control signal instead of its own -- see
    # InstrumentAutoencoder.random_forward
    recon_audio, orig_audio, random_audio = loggers(
        ['recon', 'orig', 'random'],
        'audio/wav',
        encode_audio,
        collection)

    # the first example's (nodes, frames) control signal, see control_image
    control_logger, = image_loggers(['control'], collection)

    serve_conjure([
        orig_audio,
        recon_audio,
        random_audio,
        control_logger,
    ],
        port=9998,
        n_workers=1,
        web_components_version='0.0.102'
    )

    optim = Adam(analysis_model.parameters(), lr=LEARNING_RATE)
    adversary = make_adversary()
    guard = TrainingGuard('train', analysis_model, optim, model_kwargs, adversary)
    if resume:
        guard.resume(resume)

    for i, batch in enumerate(iter(stream)):
        optim.zero_grad()
        batch = batch.view(-1, 1, n_samples).to(device)
        orig_audio(batch[0, ...])

        loss, out = real_example_loss(analysis_model, batch)
        recon = out['recon']
        recon_audio(max_norm(recon[0, ...]))
        control_logger(control_image(out['control_signal'][:1].detach()))
        with torch.no_grad():
            rnd = analysis_model.random_forward(batch[:1], n_to_keep=randint(4, 8))
            random_audio(max_norm(rnd[0, ...]))

        adv_loss = torch.zeros((), device=device)
        if adversary is not None:
            adv_loss = adversary.generator_loss(maybe_max_norm(recon))
            loss = loss + adv_loss

        loss.backward()

        if not guard(dict(batch=batch, recon=recon), dict(loss=loss, info=out['info_loss'], adv=adv_loss)):
            continue

        if adversary is not None:
            adversary.discriminator_step(batch, maybe_max_norm(recon))

        print(
            guard.step, loss.item(), out['sparsity'].item(),
            *(() if adversary is None else ('adv', adv_loss.item(), 'disc', adversary.last_disc_loss)),
            'info', out['info_loss'].item(),
            format_resonance_stats(out['resonance']),
            'real_norm', avg_norm(batch).item(),
            'recon_norm', avg_norm(recon).item(),
            guard.format_diagnostics())


def self_supervised(
        batch_size: int, n_nodes: int, n_samples: int, n_layers: int, n_to_keep: int, resume: str = None):
    """
    Augments train_ae's real-example reconstruction training with synthetic
    examples: known instrument parameters/control signals generate a known
    audio signal, which is then run back through the *same* model (exactly
    as any real example would be). For synthetic examples only, we also
    know the ground truth, so in addition to the usual reconstruction loss
    we can directly supervise parameter recovery via instrument_param_loss.
    Real examples are handled identically to train_ae -- this mode doesn't
    change that path at all, it just adds a second kind of example each step.
    """
    samplerate = 22050

    model_kwargs = make_model_kwargs(n_samples, n_nodes, n_layers, n_to_keep)
    analysis_model = InstrumentAutoencoder(**model_kwargs).to(device)

    stream = AudioIterator(
        batch_size=batch_size,
        n_samples=n_samples,
        samplerate=samplerate,
        normalize=True)

    collection = make_collection('parallel_self_supervised')

    recon_audio, orig_audio, synth_audio, synth_recon_audio = loggers(
        ['recon', 'orig', 'synth-orig', 'synth-recon'],
        'audio/wav',
        encode_audio,
        collection)

    # the first real example's estimated control signal, as in train_ae, and
    # the first synthetic example's known and estimated ones
    control_logger, = image_loggers(['control'], collection)
    synth_control_loggers = image_loggers(SYNTHETIC_CONTROL_LOGGERS, collection)

    serve_conjure([
        orig_audio,
        recon_audio,
        control_logger,
        synth_audio,
        synth_recon_audio,
        *synth_control_loggers,
    ],
        port=9998,
        n_workers=1,
        web_components_version='0.0.102'
    )

    optim = Adam(analysis_model.parameters(), lr=LEARNING_RATE)
    adversary = make_adversary()
    guard = TrainingGuard('self_supervised', analysis_model, optim, model_kwargs, adversary)
    if resume:
        guard.resume(resume)

    for i, batch in enumerate(iter(stream)):
        optim.zero_grad()
        batch = batch.view(-1, 1, n_samples).to(device)
        orig_audio(batch[0, ...])

        # --- real example: identical to train_ae ---
        real_loss, real = real_example_loss(analysis_model, batch)
        recon = real['recon']
        recon_audio(max_norm(recon[0, ...]))
        control_logger(control_image(real['control_signal'][:1].detach()))

        # --- synthetic example: known params/control signals -> known audio ---
        # with --guide-fraction, some instruments are guided by this same real batch
        example = make_synthetic_example(analysis_model, batch.shape[0], batch.device, guide_audio=batch)
        synthetic_audio = example['synthetic_audio']
        synth_audio(synthetic_audio[0, ...])

        synth_recon_loss, param_loss, synth = synthetic_example_loss(analysis_model, example)
        synth_recon = synth['synth_recon']
        synth_recon_audio(max_norm(synth_recon[0, ...]))
        log_synthetic_control(synth_control_loggers, example, synth)

        # the discriminator only judges the real half: real audio is the
        # distribution worth matching
        adv_loss = torch.zeros((), device=device)
        if adversary is not None:
            adv_loss = adversary.generator_loss(maybe_max_norm(recon))

        loss = real_loss + synth_recon_loss + param_loss + adv_loss

        loss.backward()

        taken = guard(
            dict(batch=batch, recon=recon, synth_recon=synth_recon, **example),
            dict(real=real_loss, synth_recon=synth_recon_loss, param=param_loss, adv=adv_loss))
        if not taken:
            continue

        if adversary is not None:
            adversary.discriminator_step(batch, maybe_max_norm(recon))

        print(
            guard.step,
            'real', real_loss.item(),
            *(() if adversary is None else ('adv', adv_loss.item(), 'disc', adversary.last_disc_loss)),
            'synth_recon', synth_recon_loss.item(),
            'param', param_loss.item(),
            'gram', synth['gram_loss'].item(),
            'match', synth['match_loss'].item(),
            *(() if GUIDE_FRACTION == 0 else ('guided', int(example['guided'].sum()))),
            'sparsity', real['sparsity'].item(),
            'real_info', real['info_loss'].item(),
            format_resonance_stats(real['resonance']),
            'synth_info', synth['synth_info_loss'].item(),
            'real_norm', avg_norm(batch).item(),
            'recon_norm', avg_norm(recon).item(),
            'synth_norm', avg_norm(synthetic_audio).item(),
            'synth_recon_norm', avg_norm(synth_recon).item(),
            guard.format_diagnostics())


def self_supervised_only(
        batch_size: int, n_nodes: int, n_samples: int, n_layers: int, n_to_keep: int, resume: str = None):
    """
    Same synthetic-data task as self_supervised (known params/control
    signals -> known audio -> reconstruction + parameter-recovery loss),
    but with no real-audio example and no AudioIterator -- every step is
    synthetic only. Useful in isolation, to check whether the model can
    recover known parameters at all before mixing that signal in with
    real-example reconstruction.

    With --guide-fraction (see GUIDE_FRACTION), real audio is read after
    all, but only to guide synthetic instruments: it's never reconstructed.
    """
    model_kwargs = make_model_kwargs(n_samples, n_nodes, n_layers, n_to_keep)
    analysis_model = InstrumentAutoencoder(**model_kwargs).to(device)

    collection = make_collection('parallel_self_supervised_only')

    synth_audio, synth_recon_audio = loggers(
        ['synth-orig', 'synth-recon'],
        'audio/wav',
        encode_audio,
        collection)

    # the first example's known and estimated control signals
    synth_control_loggers = image_loggers(SYNTHETIC_CONTROL_LOGGERS, collection)

    serve_conjure([
        synth_audio,
        synth_recon_audio,
        *synth_control_loggers,
    ],
        port=9998,
        n_workers=1,
        web_components_version='0.0.102'
    )

    optim = Adam(analysis_model.parameters(), lr=LEARNING_RATE)
    adversary = make_adversary()
    guard = TrainingGuard('self_supervised_only', analysis_model, optim, model_kwargs, adversary)
    if resume:
        guard.resume(resume)

    # real clips, only to guide synthetic instruments (see GUIDE_FRACTION)
    guide_stream = None
    if GUIDE_FRACTION > 0:
        guide_stream = iter(AudioIterator(
            batch_size=batch_size,
            n_samples=n_samples,
            samplerate=22050,
            normalize=True))

    while True:
        optim.zero_grad()

        guide_audio = None
        if guide_stream is not None:
            guide_audio = next(guide_stream).view(-1, 1, n_samples).to(device)

        example = make_synthetic_example(analysis_model, batch_size, device, guide_audio=guide_audio)
        synthetic_audio = example['synthetic_audio']
        synth_audio(synthetic_audio[0, ...])

        synth_recon_loss, param_loss, synth = synthetic_example_loss(analysis_model, example)
        synth_recon = synth['synth_recon']
        synth_recon_audio(max_norm(synth_recon[0, ...]))
        log_synthetic_control(synth_control_loggers, example, synth)

        adv_loss = torch.zeros((), device=device)
        if adversary is not None:
            adv_loss = adversary.generator_loss(maybe_max_norm(synth_recon))

        loss = synth_recon_loss + param_loss + adv_loss

        loss.backward()

        taken = guard(
            dict(synth_recon=synth_recon, **example),
            dict(synth_recon=synth_recon_loss, param=param_loss, adv=adv_loss))
        if not taken:
            continue

        if adversary is not None:
            adversary.discriminator_step(maybe_max_norm(synthetic_audio), maybe_max_norm(synth_recon))

        print(
            guard.step,
            'synth_recon', synth_recon_loss.item(),
            *(() if adversary is None else ('adv', adv_loss.item(), 'disc', adversary.last_disc_loss)),
            'param', param_loss.item(),
            'gram', synth['gram_loss'].item(),
            'match', synth['match_loss'].item(),
            *(() if GUIDE_FRACTION == 0 else ('guided', int(example['guided'].sum()))),
            'synth_info', synth['synth_info_loss'].item(),
            'synth_norm', avg_norm(synthetic_audio).item(),
            'synth_recon_norm', avg_norm(synth_recon).item(),
            guard.format_diagnostics())


def overfit_autoencoder(n_nodes: int, n_samples: int, n_layers: int, n_to_keep: int):
    control_rate = 512

    analysis_model = InstrumentAutoencoder(
        n_samples=n_samples,
        n_nodes=n_nodes,
        control_rate=control_rate,
        n_layers=n_layers,
        channels=CHANNELS,
        filter_size=FILTER_SIZE,
        n_to_keep=n_to_keep,
        tension_dict_seed=randint(0, int(1e5))).to(device)

    def logger_factory(collection):
        rnd, = conjure.loggers(
            ['random'],
            SupportedContentType.Audio.value,
            encode_audio,
            collection,
            IdentitySerializer(),
            IdentityDeserializer())

        return [rnd]

    def training_loop_hook(
            iteration: int,
            loggers: List[conjure.Conjure],
            model: InstrumentAutoencoder,
            optim: Optimizer,
            target: torch.Tensor):

        rnd_logger = loggers[-1]

        with torch.no_grad():
            # highly-sparse (4-16 events) random control signal, to sanity
            # check that the current estimated instrument sounds plausible
            # when driven by something other than the encoder's own forces
            rnd = model.random_forward(target, n_to_keep=randint(4, 16))
            rnd_logger(max_norm(rnd))

    def model_eval(model: InstrumentAutoencoder, _, target: torch.Tensor):
        control_signal, recon = model.forward(target)

        sparsity = (control_signal > 0).sum() / control_signal.numel()
        info_loss = information_loss(target, recon)
        print(
            sparsity.item(), 'info', info_loss.item(),
            format_resonance_stats(resonance_stats(model.last_resonances)))

        # if we are "hard" sparsifying, then don't bother with sparsity loss
        sparsity_coeff = 0 if SPARSIFY else 1
        loss = loss_func(target, recon) \
            + (sparsity_penalty(control_signal) * SPARSITY_LOSS_COEFF * sparsity_coeff) \
            + (info_loss * INFORMATION_COEFF)
        return recon, loss

    overfit_model(
        n_samples=n_samples,
        model=analysis_model,
        loss_func=loss_func,
        logger_factory=logger_factory,
        training_loop_hook=training_loop_hook,
        model_eval=model_eval,
        collection=make_collection('parallel'),
        learning_rate=LEARNING_RATE,
        web_components_version=WEB_COMPONENTS_VERSION,
        port=9998
    )


# --- web demo share-link export ---------------------------------------------
#
# Hand-ports demos/dho-synth/main.js's encodeShareState binary format, so a
# training run can periodically emit a share URL for the *instrument* (per-
# node physics params + layer-2 routing matrices) overfit_osc is currently
# fitting -- not the performance (LayerController.forces, the fitted sparse
# excitation events), which has no slot in that format. The point is to let
# you play a *new* performance on whatever instrument the model has
# converged on, not to replay its fit.
#
# This assumes the web demo's layer1/layer2 topology, which was built to
# mirror this exact Layer/LayerController pair, but a few things still need
# converting rather than copying -- see each helper's docstring below. There
# is no shared source of truth between this and main.js, so keep the two in
# lockstep by hand if either format changes.
# v2 adds forceRouter1 (layer 1's own self-routing matrix, n x n -- see
# _layer_web_nodes), matching main.js's SHARE_VERSION bump.
# v3 adds the engine block (main.js's encodeEngine): which oscillator model
# to run ('envelope' for INTEGRATOR='control_rate', 'resonator' for
# 'sample_rate'), the training clock, force scale, learned excitation mix /
# bow rate and the output gains, so the web plays this model rather than
# its own.
SHARE_VERSION_WEB = 3
SHARE_FILTER_TAPS = 32  # must match demos/dho-synth/main.js's FILTER_TAPS
SHARE_EXCITATION_MODE_IDS = ['sustained', 'impulse', 'pulse', 'noise', 'learned']
SHARE_ENGINE_TYPES = ['legacy', 'envelope', 'resonator']
# main.js's STRIKE_PEAK: the control weight of a full, centered press
SHARE_STRIKE_PEAK = 1.6
# must match main.js's REVERB_FILES, in order (the index is what's shared)
SHARE_REVERB_FILES = [
    'Block Inside.wav', 'Bottle Hall.wav', 'Cement Blocks 1.wav', 'Cement Blocks 2.wav',
    'Chateau de Logne, Outside.wav', 'Conic Long Echo Hall.wav', 'Deep Space.wav',
    'Derlon Sanctuary.wav', 'Direct Cabinet N1.wav', 'Direct Cabinet N2.wav',
    'Direct Cabinet N3.wav', 'Direct Cabinet N4.wav', 'Five Columns Long.wav',
    'Five Columns.wav', 'French 18th Century Salon.wav', 'Going Home.wav',
    'Greek 7 Echo Hall.wav', 'Highly Damped Large Room.wav', 'In The Silo Revised.wav',
    'In The Silo.wav', 'Large Bottle Hall.wav', 'Large Long Echo Hall.wav',
    'Large Wide Echo Hall.wav', 'Masonic Lodge.wav', 'Musikvereinsaal.wav',
    'Narrow Bumpy Space.wav', 'Nice Drum Room.wav', 'On a Star.wav', 'Parking Garage.wav',
    'Rays.wav', 'Right Glass Triangle.wav', 'Ruby Room.wav', 'Scala Milan Opera Hall.wav',
    'Small Drum Room.wav', 'Small Prehistoric Cave.wav', 'St Nicolaes Church.wav',
    'Trig Room.wav', 'Vocal Duo.wav',
]


def _share_quantize_u8(v: float, lo: float, hi: float) -> int:
    return max(0, min(255, round(((v - lo) / (hi - lo)) * 255)))


def _share_quantize_log_u8(v: float, lo: float, hi: float) -> int:
    return _share_quantize_u8(math.log10(v), math.log10(lo), math.log10(hi))


def _share_quantize_i8(v: float) -> int:
    return max(-127, min(127, round(v * 127)))


def _share_quantize_i16(v: float, rng: float) -> int:
    return max(-32767, min(32767, round((v / rng) * 32767)))


def _share_encode_node(
        mass: float,
        tensionExp: float,
        dampLambda: float,
        excitationGain: float,
        gain: float,
        filterTaps: List[float],
        filterMix: List[float]) -> bytes:
    header = struct.pack('<5f', mass, tensionExp, dampLambda, excitationGain, gain)
    taps = struct.pack(
        f'<{SHARE_FILTER_TAPS}b', *[_share_quantize_i8(v) for v in filterTaps])
    mix = struct.pack('<2b', _share_quantize_i8(filterMix[0]), _share_quantize_i8(filterMix[1]))
    return header + taps + mix


def _layer_web_nodes(
        layer: 'Layer',
        tension_offset: float,
        control_rate: int,
        samplerate: int) -> List[dict]:
    """
    Extracts one Layer's per-node params into the shape/units
    demos/dho-synth/main.js's Node class expects:

    - mass/tensionExp/filters/filterMix/gain already use the exact same
      formulas/conventions on both sides (compute_mass, 10**tensionExp,
      fft_resample(is_lowest_band=True) from n_filter_taps=8 up to
      filter_size=32, unconstrained linear filter/gain blends) -- just
      unwrapped from their (1, n_nodes, ...) tensor shapes.
    - tensionExp gets `tension_offset` added: parallel.py's oscillator phase
      runs on a `t = linspace(0, 10, n_samples)` clock, not the real
      samplerate, so its physics clock runs faster than real/wall-clock time
      by a fixed, derivable ratio; see encode_share_state_url.
    - dampLambda converts parallel.py's raw per-control-frame multiplicative
      decay (`layer.damp`, applied once per control_rate-sample frame, then
      linearly upsampled) into the web's continuous per-sample exponential
      rate, by matching the decay over one frame's worth of real time. This
      reproduces the overall decay slope, not parallel.py's own (coarser,
      linearly-interpolated) envelope shape.
    - excitationGain has no analog in parallel.py (force_router's entries
      already *are* the per-node gain, with no separate scalar on top): now
      that both layers' full force_router matrices have a home in the web
      format (forceRouter1/forceRouter2, see encode_share_state_url),
      excitationGain is just left at the web's own identity default (1.0)
      for every node, on both layers, to avoid double-applying gain.
    - mass is unchanged, but the web's static damping term x = 1 / (2 *
      mass) is scaled by the engine's timeScale, the same clock ratio, so
      x and omega stay in the same proportion as here.
    """
    n = layer.n_nodes
    with torch.no_grad():
        mass = compute_mass(layer.m_raw).reshape(n).cpu().numpy()
        tension_exp = layer.t_raw.reshape(n).cpu().numpy() + tension_offset

        damp_raw = np.clip(layer.damp.reshape(n).cpu().numpy(), 1e-6, 0.999999)
        damp_lambda = -np.log(damp_raw) * samplerate / control_rate

        gain = layer.gain.reshape(n).cpu().numpy()

        filt = unit_norm(compute_filters(layer.filt_taps, layer.filter_size), dim=-1)
        filt = filt.reshape(n, -1).cpu().numpy()
        filt_mix = layer.filt_mix.reshape(n, 2).cpu().numpy()

        excitation_gain = np.ones(n)

    return [
        dict(
            mass=float(mass[j]),
            tensionExp=float(tension_exp[j]),
            dampLambda=float(damp_lambda[j]),
            excitationGain=float(excitation_gain[j]),
            gain=float(gain[j]),
            filterTaps=filt[j].tolist(),
            filterMix=filt_mix[j].tolist(),
        )
        for j in range(n)
    ]


def encode_share_state_bytes(controller: 'LayerController', samplerate: int = 22050) -> bytes:
    """
    Encodes `controller`'s current instrument in the exact binary layout
    main.js's encodeShareState produces: what a `#p=...` share link carries
    base64-encoded (encode_share_state_url), and what a `?uri=...` link's
    file holds as-is (ShareUploader). Assumes
    exactly 2 layers (layer 1 = FM modulator, layer 2 = the only audible
    one), matching the web demo's topology, and the direct (non-dictionary)
    tension path (USE_TENSION_DICTIONARY=False).

    Reverb is approximated by the single strongest room (see below).
    sparsity/pulseRate/modDepth are left at harmless defaults -- none of
    those describe the instrument itself, only UI/performance state that a
    share link can't usefully carry anyway (see this section's docstring re:
    LayerController.forces).
    """
    assert not USE_TENSION_DICTIONARY, \
        'share export assumes the direct (non-dictionary) tension path'
    assert controller.n_layers == 2, \
        'share export assumes exactly 2 layers, matching the web demo (layer1=modulator, layer2=audible)'

    layer1, layer2 = controller.layers[0], controller.layers[1]
    n = controller.n_nodes

    # parallel.py's oscillator phase runs on a `linspace(0, 10, n_samples)`
    # clock, independent of `samplerate` -- i.e. its physics clock advances
    # `ratio` physics-seconds per real second. The web's clock always tracks
    # real time 1:1, so matching omega = sqrt(tension - x ** 2) requires
    # scaling tension (and hence tensionExp, in log space) by ratio**2, and
    # x by ratio (the web does that itself, as the engine's timeScale).
    dt = (layer1.t[1] - layer1.t[0]).item()
    ratio = dt * samplerate
    tension_offset = 2 * math.log10(ratio)

    nodes1 = _layer_web_nodes(layer1, tension_offset, controller.control_rate, samplerate)
    nodes2 = _layer_web_nodes(layer2, tension_offset, controller.control_rate, samplerate)

    with torch.no_grad():
        # parallel.py's routers are (source, target) -- einsum('bct,bcd->bdt')
        # -- while the web's rows are targets, so all three are transposed.
        # The trained engines apply layer 1's tanh(gain) * output_gain
        # before its output becomes FM, as here, so tension_router goes
        # over as-is.
        force_router1 = layer1.force_router.reshape(n, n).T.cpu().numpy()
        force_router2 = layer2.force_router.reshape(n, n).T.cpu().numpy()
        tension_router = layer2.tension_router.reshape(n, n).T.cpu().numpy()
        # the web scales FM by modDepth, whose neutral 1.0 doesn't land on
        # its (log) u8 grid -- divide out the value it will actually decode
        mod_depth_q = _share_quantize_log_u8(1.0, 0.1, 10)
        tension_router = tension_router / 10 ** (mod_depth_q / 255 * 2 - 1)

        # a full press on the web maps to the largest force the instrument
        # is currently being driven with
        force_scale = controller.peak_force() / SHARE_STRIKE_PEAK
        if force_scale <= 0:
            force_scale = 1.0 / SHARE_STRIKE_PEAK

        excitation_mix = controller.excitation_mix().reshape(-1).tolist()
        # sample_rate_oscillator's bow rate, sqrt(bow_tension) * dt / (2 pi)
        # cycles per sample
        bow_hz = math.sqrt(compute_tension(controller.bow_t_raw).item()) * ratio / (2 * math.pi)

        output_gain1 = layer1.output_gain.reshape(-1)[0].item()
        output_gain2 = layer2.output_gain.reshape(-1)[0].item() * controller.final_gain.item()

        # Reverb: the web has one (loudness-normalized) IR and a dry/wet
        # crossfade, so take only the room with the largest |room_mix|
        # weight, and set the crossfade from its rough share of the output:
        # |wet * weight| * ||IR|| against |dry|.  The dry level is then
        # restored through output_gain2, so the dry signal matches exactly
        # and only the wet level is approximate.
        dry_w, wet_w = controller.wet_dry_mix.tolist()
        reverb_idx, reverb_mix = 255, 0.0
        if USE_REVERB:
            room = int(torch.argmax(torch.abs(controller.room_mix.reshape(-1))).item())
            name = getattr(controller.verb, 'files', [None] * (room + 1))[room]
            if name in SHARE_REVERB_FILES:
                ir_norm = torch.norm(controller.verb.rooms[room]).item()
                wet_level = abs(wet_w * controller.room_mix.reshape(-1)[room].item()) * ir_norm
                reverb_mix = min(0.95, wet_level / (abs(dry_w) + wet_level + 1e-12))
                reverb_idx = SHARE_REVERB_FILES.index(name)
        # the mix travels as a u8, so compensate for the value the web will
        # actually decode
        reverb_mix = _share_quantize_u8(reverb_mix, 0, 1) / 255
        output_gain2 *= dry_w / (1 - reverb_mix)
        # likewise the volume (master gain): 1.0 doesn't land on its u8 grid
        volume_q = _share_quantize_u8(1.0, 0, 10)
        output_gain2 /= volume_q / 255 * 10

    engine = 'resonator' if INTEGRATOR == 'sample_rate' else 'envelope'
    # parallel.py's forces are sparse, single-frame events, so the envelope
    # engine starts in strike mode; the resonator's excitation is learned
    excitation_mode = 'learned' if engine == 'resonator' else 'impulse'

    header = struct.pack(
        '<BBBBBBBBBBB',
        SHARE_VERSION_WEB,
        n, n,
        0,  # strategy: 'random' -- only affects future Randomize clicks, not this instrument
        SHARE_EXCITATION_MODE_IDS.index(excitation_mode),
        reverb_idx,
        _share_quantize_u8(0.5, 0, 0.95),  # sparsity: unused once an explicit instrument is loaded
        _share_quantize_u8(100, 20, 400),  # pulseRate: unused unless excitationMode='pulse'
        volume_q,  # volume: ~unity (compensated above) -- output_gain2 already sets the level
        mod_depth_q,  # modDepth: ~neutral (compensated above)
        _share_quantize_u8(reverb_mix, 0, 1),
    )
    # the v3 engine block (main.js's encodeEngine)
    header += struct.pack(
        '<BHH8f',
        SHARE_ENGINE_TYPES.index(engine),
        samplerate,
        controller.control_rate,
        ratio,
        force_scale,
        *excitation_mix,
        bow_hz,
        output_gain1,
        output_gain2,
    )

    body = bytearray(header)
    for node in nodes1 + nodes2:
        body += _share_encode_node(**node)

    # v3: each router is its float32 scale (largest |entry|), then its
    # entries as int16 against that scale (main.js's encodeShareState)
    for router in (tension_router, force_router2, force_router1):
        scale = float(np.abs(router).max()) or 1.0
        scale = struct.unpack('<f', struct.pack('<f', scale))[0]
        body += struct.pack('<f', scale)
        for row in router:
            for v in row:
                body += struct.pack('<h', _share_quantize_i16(v, scale))

    return bytes(body)


def encode_share_state_url(controller: 'LayerController', samplerate: int = 22050) -> str:
    """
    Builds a `#p=...` URL fragment (what main.js's buildShareUrl appends to
    the page URL; fragments never reach the server, so its URL length
    limits don't apply -- main.js still reads old `?p=` links too) encoding
    `controller`'s current instrument (see encode_share_state_bytes).
    """
    return share_fragment(encode_share_state_bytes(controller, samplerate))


def share_fragment(state: bytes) -> str:
    """The `#p=...` fragment for an encode_share_state_bytes result."""
    encoded = base64.urlsafe_b64encode(state).decode('ascii').rstrip('=')
    return f'#p={encoded}'


# overfit_direct uploads each exported instrument to this public,
# CORS-enabled S3 bucket (created if needed), so the demo can load it by
# URL -- `?uri=https://<bucket>.s3.amazonaws.com/<key>` -- instead of the
# whole instrument riding in the link.  Override with --share-bucket.
SHARE_S3_BUCKET = 'matching-pursuit-dho-instruments'


class ShareUploader:
    """
    Pushes encode_share_state_bytes results to an S3 conjure collection.
    Each is stored under a key derived from its content, so the URI is
    permanent and re-uploading an unchanged instrument is a no-op.  Any
    failure (no AWS credentials, no network, ...) disables uploads with a
    warning rather than stopping training: the `#p=` link still works.
    """

    def __init__(self, bucket: str):
        self.bucket = bucket
        self.logger = None
        try:
            collection = conjure.S3Collection(bucket, is_public=True, cors_enabled=True)
            self.logger = conjure.logger(
                'dhoinstrument', 'application/octet-stream', lambda state: state, collection)
        except Exception as e:
            print(f'[share] S3 uploads disabled -- could not open bucket {bucket!r}: {e}')

    def __call__(self, state: bytes) -> Union[str, None]:
        """Uploads `state`, returning its public URI, or None if uploads are off or this one failed."""
        if self.logger is None:
            return None
        try:
            _, meta = self.logger.result_and_meta(state)
            return urlunparse(meta.public_uri)
        except Exception as e:
            print(f'[share] S3 upload to {self.bucket!r} failed: {e}')
            return None


def _copy_to_clipboard(text: str) -> bool:
    """
    Best-effort clipboard copy via a hidden Tk window -- no extra dependency
    beyond the stdlib, since neither pyperclip nor xclip/xsel is installed
    here. Silently (but audibly, via a printed warning) does nothing useful
    if no display is available, e.g. a headless/SSH training box -- the
    console printout in training_loop_hook is always the reliable fallback.
    """
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        root.clipboard_clear()
        root.clipboard_append(text)
        root.update()
        root.destroy()
        return True
    except Exception as e:
        print(f'[share] could not copy to clipboard: {e}')
        return False


SHARE_HTML_PATH = 'parallel.html'
SHARE_HTML_DEFAULT_BASE_URL = 'https://blog.cochlea.xyz/dho-synth'


def _write_share_html(
        query: str, iteration: int, uri: Union[str, None] = None, path: str = SHARE_HTML_PATH) -> None:
    """
    (Over)writes a tiny standalone HTML page with clickable links to the web
    demo loaded with this instrument: `query` (a `#p=...` string from
    encode_share_state_url) carries the whole instrument in the link, and,
    when the instrument was also uploaded (ShareUploader), a much shorter
    `?uri=...` link loads it from `uri`.  The base URL is editable via a
    text input; each link's displayed text is an abbreviated form of the
    full URL, with a QR code (via the qrcode-generator CDN script) for
    opening one on a phone -- the `uri` link when there is one, since it
    makes a far smaller code.
    """
    import json
    page = f'''<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>parallel share link</title>
<style>
  body {{ font-family: sans-serif; margin: 2em; }}
  input {{ width: 40em; max-width: 100%; font-family: monospace; }}
  a {{ font-family: monospace; }}
  #qr svg {{ width: 320px; max-width: 100%; height: auto; }}
</style>
<script src="https://cdnjs.cloudflare.com/ajax/libs/qrcode-generator/1.4.4/qrcode.min.js"></script>
</head>
<body>
<label>Base URL <input id="base" type="text" value="{SHARE_HTML_DEFAULT_BASE_URL}"></label>
<p>Iteration {iteration}</p>
<p id="uri-row" hidden>From S3 (<code>uri</code>): <a id="uri-link" href="#" target="_blank" rel="noopener"></a></p>
<p>Embedded (<code>p</code>): <a id="link" href="#" target="_blank" rel="noopener"></a></p>
<div id="qr"></div>
<script>
  const query = {json.dumps(query)};
  const uri = {json.dumps(uri)};
  const base = document.getElementById('base');
  const link = document.getElementById('link');
  const uriLink = document.getElementById('uri-link');
  document.getElementById('uri-row').hidden = !uri;
  function abbreviate(url, marker) {{
    const i = url.indexOf(marker);
    if (i < 0) return url;
    const head = url.slice(0, i + marker.length);
    const p = url.slice(i + marker.length);
    return p.length <= 24 ? url : head + p.slice(0, 12) + '\\u2026' + p.slice(-8);
  }}
  function setLink(el, url, marker) {{
    el.href = url;
    el.textContent = abbreviate(url, marker);
    el.title = url;
  }}
  function update() {{
    const b = base.value.trim();
    const url = b + query;
    setLink(link, url, '#p=');
    let qrUrl = url;
    if (uri) {{
      qrUrl = b + (b.includes('?') ? '&' : '?') + 'uri=' + encodeURIComponent(uri);
      setLink(uriLink, qrUrl, 'uri=');
    }}
    const qrEl = document.getElementById('qr');
    try {{
      // type 0 = smallest QR version that fits; 'L' = max data capacity
      const qr = qrcode(0, 'L');
      qr.addData(qrUrl);
      qr.make();
      qrEl.innerHTML = qr.createSvgTag({{ cellSize: 4, margin: 4, scalable: true }});
    }} catch (e) {{
      qrEl.textContent = 'QR code unavailable: ' + e;
    }}
  }}
  base.addEventListener('input', update);
  update();
</script>
</body>
</html>
'''
    with open(path, 'w') as f:
        f.write(page)


# how often (in iterations) overfit_osc emits a share link for the
# instrument it's currently fitting; see encode_share_state_url
SHARE_EXPORT_EVERY = 500


def export_share_link(
        model: 'LayerController', iteration: int, share_uploader: Union[ShareUploader, None] = None,
        html_path: Union[str, None] = None):
    """
    prints (and copies to the clipboard) a share link for `model`'s current
    instrument, uploading it with share_uploader and writing a page of links
    to html_path, when given.  A failure is only a warning, so it can't stop
    training.
    """
    try:
        state = encode_share_state_bytes(model)
        query = share_fragment(state)
        print(f'[share] iteration {iteration}: {query}')
        uri = share_uploader(state) if share_uploader else None
        if uri:
            uri_query = f'?uri={quote(uri, safe="")}'
            print(f'[share] iteration {iteration}: uploaded to {uri}, link: {SHARE_HTML_DEFAULT_BASE_URL}{uri_query}')
        # the short link when there is one
        _copy_to_clipboard(uri_query if uri else query)
        if html_path:
            _write_share_html(query, iteration, uri, html_path)
    except Exception as e:
        print(f'[share] failed to export share link at iteration {iteration}: {e}')


def signed_control_image(x: torch.Tensor) -> torch.Tensor:
    """
    A signed (batch, nodes, frames) control signal (damp_mod, tension_mod)
    as a [0, 1] image for the Spectrogram logger, which expects magnitudes:
    (batch, 2 * nodes, frames), the positive part in the top half of the
    rows and the negative part (flipped to positive) in the bottom half,
    node i at rows i and nodes + i.  Scaled by the largest |value|, so the
    image shows shape, not level (overfit_osc prints the level).
    """
    x = x / (x.abs().max() + 1e-12)
    return torch.cat([torch.relu(x), torch.relu(-x)], dim=1)


def control_image(x: torch.Tensor) -> torch.Tensor:
    """
    A (batch, nodes, frames) encoder control signal as a [0, 1] image for
    the Spectrogram logger: scaled by its largest value when the control
    head is rectified (see STE_RELU_SLOPE), else as signed_control_image.
    """
    if (x < 0).any():
        return signed_control_image(x)
    return x / (x.max() + 1e-12)


# how many of the most recent excitation mixes overfit_osc's `excitation`
# logger shows
EXCITATION_HISTORY = 100


def overfit_osc(
        n_nodes: int, n_samples: int, n_layers: int, n_to_keep: int, share_html: bool = False,
        share_bucket: Union[str, None] = SHARE_S3_BUCKET):

    control_rate = 512

    controller = LayerController(
        n_layers=n_layers,
        n_nodes=n_nodes,
        n_samples=n_samples,
        control_rate=control_rate,
        n_to_keep=n_to_keep
    ).to(device)

    # exported instruments also go to S3, for `?uri=` links (see ShareUploader)
    share_uploader = ShareUploader(share_bucket) if share_bucket else None

    def logger_factory(collection):

        frce, = conjure.loggers(
            ['forces'],
            SupportedContentType.Spectrogram.value,
            lambda x: x.data.cpu().numpy()[0],
            collection,
            NumpySerializer(),
            NumpyDeserializer()
        )

        # the damping and tension mods actually applied (materialized:
        # scaled and sparsified), as signed_control_image: rises in the top
        # half of the rows, falls in the bottom half
        dmod, tmod = conjure.loggers(
            ['dampmod', 'tensionmod'],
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

        # the learned attack/excitation mixture's recent history, as a
        # (EXCITATION_HISTORY, 3) matrix (one column per EXCITATIONS entry),
        # displayed like the forces -- see training_loop_hook
        excite, = conjure.loggers(
            ['excitation'],
            SupportedContentType.Spectrogram.value,
            lambda x: x.data.cpu().numpy(),
            collection,
            NumpySerializer(),
            NumpyDeserializer())

        return [frce, dmod, tmod, rnd, excite]

    # the last EXCITATION_HISTORY excitation mixes, oldest first, zero-padded
    # until training has run that many iterations
    excitation_history = torch.zeros(EXCITATION_HISTORY, len(EXCITATIONS))

    def training_loop_hook(
            iteration: int,
            loggers: List[conjure.Conjure],
            model: LayerController,
            optim: Optimizer,
            target: torch.Tensor):
        nonlocal excitation_history

        # params_count = count_parameters(model)
        print('N PARAMS', model.total_params)

        # if iteration == 5000:
        #     print('Changing learning rate')
        #     for g in optim.param_groups:
        #         g['lr'] = LEARNING_RATE

        # in logger_factory's order
        frce_logger, dmod_logger, tmod_logger, rnd_logger, excite_logger = loggers

        with torch.no_grad():
            # highly-sparse (4-16 events) random control signal, to sanity
            # check that the learned instrument sounds plausible when driven
            # by something other than its own optimized forces
            rnd, _ = model.random_forward(n_to_keep=randint(4, 16))
            rnd_logger(max_norm(rnd))
            f = model.materialize_forces(do_upsample=False)
            f = f / (f.max() + 1e-12)
            frce_logger(f)

            dm = model.materialize_damping_mod()
            tm = model.materialize_tension_mod()
            dmod_logger(signed_control_image(dm))
            tmod_logger(signed_control_image(tm))
            # the images are normalized, so print the levels: damp_mod is
            # added to each node's per-frame damping multiplier, tension_mod
            # to its log10 tension (0.1 is ~a whole tone)
            print(
                f'damp_mod max |.| {dm.abs().max().item():.3g} ({int((dm != 0).sum())} nonzero), '
                f'tension_mod max |.| {tm.abs().max().item():.3g} ({int((tm != 0).sum())} nonzero)')

            # the learned attack/excitation mixture (softmax of
            # excitation_logits, in EXCITATIONS order: impulse, noise, bow),
            # pushed onto the end of the history, dropping the oldest row
            mix = model.excitation_mix().detach().reshape(1, -1).cpu()
            excitation_history = torch.cat([excitation_history[1:], mix], dim=0)
            excite_logger(excitation_history)

        if iteration > 0 and iteration % SHARE_EXPORT_EVERY == 0:
            export_share_link(model, iteration, share_uploader, SHARE_HTML_PATH if share_html else None)

    def model_eval(model: LayerController, _, target: torch.Tensor):

        recon, control_signal = model.forward()

        # if we are "hard" sparsifying, then don't bother with sparsity loss
        sparsity_coeff = 0 if SPARSIFY else 1
        info_loss = information_loss(target, recon)
        print('info', info_loss.item())
        loss = loss_func(target, recon) \
            + (sparsity_penalty(control_signal) * SPARSITY_LOSS_COEFF * sparsity_coeff) \
            + (info_loss * INFORMATION_COEFF)
        return recon, loss

    overfit_model(
        n_samples=n_samples,
        model=controller,
        loss_func=loss_func,
        model_eval=model_eval,
        collection=make_collection('parallel'),
        logger_factory=logger_factory,
        training_loop_hook=training_loop_hook,
        web_components_version=WEB_COMPONENTS_VERSION,
        learning_rate=LEARNING_RATE,
        port=9998
    )


@torch.jit.script
def execute_rnn(
        hidden_weights: torch.Tensor,
        input_weights: torch.Tensor,
        output_weights: torch.Tensor,
        control_signal: torch.Tensor):

    # print(hidden_weights.shape, input_weights.shape, output_weights.shape, control_signal.shape)

    batch, input_dim, output_dim = hidden_weights.shape
    batch, input_dim, output_dim = output_weights.shape
    batch, input_dim, time = control_signal.shape

    output = []
    hidden = torch.zeros(batch, input_dim, 1, device=hidden_weights.device)

    for i in range(time):
        input_t = control_signal[:, :, i: i + 1]

        # map input to the hidden state
        inp = torch.einsum('bit,bio->bot', input_t, input_weights)

        # transform the previous hidden state
        h = torch.einsum('bit,bio->bot', hidden, hidden_weights)

        # new hidden state inp + hidden mapping
        hidden = torch.tanh(inp + h)

        # finally, map hidden state to the output
        o = torch.einsum('bit,bio->bot', hidden, output_weights)
        o = torch.sin(o)

        output.append(o)

    output = torch.cat(output, dim=-1)
    # return output
    return output.permute(0, 2, 1).reshape(batch, 1, -1)


if __name__ == '__main__':

    parser = ArgumentParser()
    parser.add_argument(
        '--mode', choices=['train', 'overfit', 'overfit_direct', 'self_supervised', 'self_supervised_only', 'test'], required=True)
    parser.add_argument(
        '--no-reverb', action='store_true',
        help="drop the reverb's wet branch (room impulse response convolution) at the end of the "
             "chain, keeping only the dry signal at its learned dry gain, in every mode (see USE_REVERB)")
    parser.add_argument(
        '--integrator', choices=['control_rate', 'sample_rate'], default=INTEGRATOR,
        help='where the oscillators integrate their excitation (see INTEGRATOR)')
    parser.add_argument(
        '--excitation', choices=EXCITATIONS, default=None,
        help='--integrator sample_rate only: pin the excitation mix to this one excitation '
             '(one-hot) instead of learning it; the bow frequency is still learned (see FIXED_EXCITATION)')
    parser.add_argument(
        '--share-html', action='store_true',
        help=f'overfit_direct only: (over)write {SHARE_HTML_PATH} with a clickable share link each time one is exported')
    parser.add_argument(
        '--share-bucket', default=SHARE_S3_BUCKET,
        help='overfit_direct only: the public S3 bucket each exported instrument is also uploaded to, '
             "for short `?uri=` share links (created if it doesn't exist); '' disables uploads")
    parser.add_argument(
        '--loss', choices=['multiband', 'pointcloud', 'hybrid', 'texture', 'texture_stft', 'patch_stft', 'psycho', 'psycho_stft',
                            'patch_texture_stft',
                            'patch_texture_psycho_stft', 'high-pass'], default=LOSS,
        help="reconstruction loss, in every mode: 'multiband' spectrogram L1, the matching pursuit "
             "'pointcloud' loss (see LOSS and modules/mp_pointcloud_loss.py), 'hybrid', their "
             "weighted sum (see --pointcloud-weight), 'texture', McDermott et al.'s sound texture "
             "statistics alone, without the information loss (see modules/texture_loss.py), or "
             "'texture_stft', spectrogram L1 plus the texture statistics (see --texture-weight), or "
             "'patch_stft', spectrogram L1 plus position-aligned, unit-norm mel patches (see --patch-weight), or "
             "'psycho', the psychoacoustic loss alone, without the information loss (see "
             "modules/psychoacoustic_loss.py), or 'psycho_stft', spectrogram L1 plus errors weighted by their audibility (see --psycho-weight), or "
             "'patch_texture_stft', the sum of spectrogram L1, the mel patches and the texture statistics "
             "(see --patch-weight and --texture-weight), or 'patch_texture_psycho_stft', that plus the "
             "psychoacoustic loss (see --psycho-weight), or 'high-pass', spectrogram L1 after subtracting a "
             "decaying mean of each band's past, to emphasize onsets and changes, without the information "
             "loss (see --high-pass-decay)")
    parser.add_argument(
        '--texture-weight', type=float, default=TEXTURE_WEIGHT,
        help='--loss texture and any *texture*_stft only: scale of the texture loss, relative to the '
             'spectrogram L1 (all but texture), the sparsity penalty and, if self-supervised, the parameter loss')
    parser.add_argument(
        '--patch-weight', type=float, default=PATCH_WEIGHT,
        help='--loss patch_stft and any patch_*_stft only: scale of the mel patch loss (see modules/patch_loss.py), '
             'relative to the spectrogram L1')
    parser.add_argument(
        '--psycho-weight', type=float, default=PSYCHO_WEIGHT,
        help='--loss psycho and any *psycho_stft only: scale of the psychoacoustic loss (see modules/psychoacoustic_loss.py), '
             'relative to the spectrogram L1')
    parser.add_argument(
        '--high-pass-decay', type=float, default=HIGH_PASS_DECAY,
        help="--loss high-pass only: time constant, in seconds, of the mean subtracted from each band "
             '(see HIGH_PASS_DECAY)')
    parser.add_argument(
        '--mp-dict-path', default=None,
        help="--loss pointcloud/hybrid and --encoder mp only: .npz of dictionaries from "
             "jax_multiband_mp.py / jax_mp_pointcloud_vae.py")
    parser.add_argument(
        '--encoder', choices=['conv', 'unet', 'transformer', 'mp'], default=ENCODER_ARCH,
        help="the encoder (see ENCODER_ARCH); 'mp' encodes with matching pursuit, then a transformer over "
             "its events, and needs --mp-dict-path")
    parser.add_argument(
        '--pointcloud-weight', type=float, default=POINTCLOUD_WEIGHT,
        help='--loss hybrid only: weight of the point cloud loss, added to the spectrogram L1 loss')
    parser.add_argument(
        '--level-weight', type=float, default=LEVEL_WEIGHT,
        help='--loss pointcloud/hybrid only: compare each event\'s spectral shape and level separately, '
             'with this weight on level (shape keeps its usual weight, 32; 32 here reproduces the '
             'default, unsplit comparison); omit to keep them together')
    parser.add_argument(
        '--relation-weight', type=float, default=RELATION_WEIGHT,
        help='--loss pointcloud/hybrid only: weight of the pairwise event relationship (texture) term, '
             'a sliced Wasserstein distance between pairs of events per band; 0 disables it')
    parser.add_argument(
        '--relation-pairs', choices=['local', 'random', 'all'], default=RELATION_PAIRS,
        help="which event pairs the relationship term compares: each event's --relation-k nearest "
             "in time ('local'), random pairs, or every pair")
    parser.add_argument(
        '--relation-k', type=int, default=RELATION_K,
        help="--relation-pairs local only: neighbors per event")
    parser.add_argument(
        '--force-weight', type=float, default=FORCE_WEIGHT,
        help='self_supervised/self_supervised_only: weight of the known vs. estimated forces within the '
             'parameter loss, relative to the instrument terms (see FORCE_WEIGHT)')
    parser.add_argument(
        '--gram-weight', type=float, default=GRAM_WEIGHT,
        help='self_supervised/self_supervised_only: weight, within the parameter loss, of the known vs. '
             "estimated forces' time x time Gram matrices; 0 disables it (see control_gram_loss)")
    parser.add_argument(
        '--mod-gram-weight', type=float, default=MOD_GRAM_WEIGHT,
        help='--gram-weight, for the tension and damping mods')
    parser.add_argument(
        '--match-signal-weight', type=float, default=MATCH_SIGNAL_WEIGHT,
        help='self_supervised/self_supervised_only: weight, within the parameter loss, of the known vs. '
             'estimated forces and mods, once their channels are paired up; 0 disables it '
             '(see matched_param_loss)')
    parser.add_argument(
        '--match-node-weight', type=float, default=MATCH_NODE_WEIGHT,
        help='--match-signal-weight, for the per-node parameters and the routers')
    parser.add_argument(
        '--param-weight', type=float, default=PARAM_WEIGHT,
        help='self_supervised/self_supervised_only: weight of the parameter-recovery loss, relative to '
             "the reconstruction loss, whose gradients are much larger (see PARAM_WEIGHT)")

    parser.add_argument(
        '--guide-fraction', type=float, default=GUIDE_FRACTION,
        help="self_supervised/self_supervised_only: the fraction of synthetic instruments whose known "
             "parameters are the model's own (detached, jittered) estimates for real clips, rather than "
             "the fixed SYNTHETIC_*_RANGEs; 0 (the default) disables it (see GUIDE_FRACTION)")
    parser.add_argument(
        '--guide-jitter', type=float, default=GUIDE_JITTER,
        help='--guide-fraction only: std of the log10 jitter applied to each guided value (see GUIDE_JITTER)')

    parser.add_argument(
        '--adv-weight', type=float, default=ADV_WEIGHT,
        help='train/self_supervised/self_supervised_only: weight of an adversarial loss from a small '
             'waveform discriminator, trained alongside the model; 0 (the default) disables it (see ADV_WEIGHT)')

    parser.add_argument(
        '--resume', default=None,
        help='train/self_supervised/self_supervised_only: a checkpoint .pt (see TrainingGuard) to '
             'restore the model, optimizer and step count from')

    args = parser.parse_args()

    if args.loss in ('pointcloud', 'hybrid') and args.mp_dict_path is None:
        parser.error(f'--loss {args.loss} requires --mp-dict-path')
    if args.encoder == 'mp' and args.mp_dict_path is None:
        parser.error('--encoder mp requires --mp-dict-path')

    # module scope, so this rebinds the global every function reads
    LOSS = args.loss
    MP_DICT_PATH = args.mp_dict_path
    POINTCLOUD_WEIGHT = args.pointcloud_weight
    TEXTURE_WEIGHT = args.texture_weight
    PATCH_WEIGHT = args.patch_weight
    PSYCHO_WEIGHT = args.psycho_weight
    if args.high_pass_decay <= 0:
        parser.error('--high-pass-decay must be positive')
    HIGH_PASS_DECAY = args.high_pass_decay
    if LOSS in ('texture', 'psycho', 'high-pass'):
        # see LOSS
        INFORMATION_COEFF = 0
    LEVEL_WEIGHT = args.level_weight
    RELATION_WEIGHT = args.relation_weight
    RELATION_PAIRS = args.relation_pairs
    RELATION_K = args.relation_k
    PARAM_WEIGHT = args.param_weight
    FORCE_WEIGHT = args.force_weight
    GRAM_WEIGHT = args.gram_weight
    MOD_GRAM_WEIGHT = args.mod_gram_weight
    MATCH_SIGNAL_WEIGHT = args.match_signal_weight
    MATCH_NODE_WEIGHT = args.match_node_weight
    ADV_WEIGHT = args.adv_weight
    if not 0 <= args.guide_fraction <= 1:
        parser.error('--guide-fraction must be in [0, 1]')
    GUIDE_FRACTION = args.guide_fraction
    GUIDE_JITTER = args.guide_jitter
    ENCODER_ARCH = args.encoder
    USE_REVERB = not args.no_reverb
    INTEGRATOR = args.integrator
    FIXED_EXCITATION = args.excitation
    if FIXED_EXCITATION is not None and INTEGRATOR != 'sample_rate':
        print(f'warning: --excitation {FIXED_EXCITATION} has no effect without --integrator sample_rate')

    n_to_keep = N_TO_KEEP

    if args.mode == 'train':
        train_ae(
            batch_size=2,
            n_nodes=N_NODES,
            n_samples=2 ** 17,
            n_layers=2,
            n_to_keep=N_TO_KEEP,
            resume=args.resume)
    elif args.mode == 'self_supervised':
        self_supervised(
            batch_size=2,
            n_nodes=N_NODES,
            n_samples=2 ** 17,
            n_layers=2,
            n_to_keep=N_TO_KEEP,
            resume=args.resume)
    elif args.mode == 'self_supervised_only':
        self_supervised_only(
            batch_size=2,
            n_nodes=N_NODES,
            n_samples=2 ** 17,
            n_layers=2,
            n_to_keep=N_TO_KEEP,
            resume=args.resume)
    elif args.mode == 'overfit':
        overfit_autoencoder(
            n_nodes=N_NODES,
            n_samples=2 ** 17,
            n_layers=2,
            n_to_keep=N_TO_KEEP)
    elif args.mode == 'overfit_direct':
        # no encoder/hypernetwork -- directly optimizes the instrument
        # parameters (and the control signal itself) that the hypernetwork
        # path would otherwise generate, as a sanity check isolating whether
        # difficulty comes from the physics parameterization itself or from
        # the encoder/hypernetwork on top of it
        overfit_osc(
            n_nodes=N_NODES,
            n_samples=2 ** 17,
            n_layers=2,
            n_to_keep=N_TO_KEEP,
            share_html=args.share_html,
            share_bucket=args.share_bucket or None)
    elif args.mode == 'test':
        batch = 3
        dim = 64
        time_dim = 1024

        control_signal = torch.zeros(3, dim, time_dim)
        input_weights = torch.zeros(3, dim, dim)
        hidden_weights = torch.zeros(3, dim, dim)
        output_weights = torch.zeros(3, dim, dim)
        o = execute_rnn(
            hidden_weights, input_weights, output_weights, control_signal)
        print(o.shape, dim*dim)
