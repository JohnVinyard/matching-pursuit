"""
"parallel hierarchical": `parallel.py`'s InstrumentAutoencoder (the
`train` and `overfit` modes: an encoder, a pooled instrument latent, and
hypernetworks that set every layer's physics), but the main force control
signal is no longer a per-frame raster read off the encoder's feature map
(ControlSignalCreator, relu'd and sparsified or sparsity-penalized).
Instead it is decoded from the bottleneck -- the same pooled latent the
hypernetworks see -- as a tree of positioned events, as in
`parallel_cont.py` (where the tree was directly optimized) and
`jax_hierarchical.py` (where it is decoded from a latent):

  * the latent becomes the root's vector (RMS-normalized).  Each of
    N_LEVELS levels expands every node's vector, with a small MLP, into
    BRANCHING child vectors (RMS-normalized) and a raw time shift for each,
    so there are BRANCHING ** N_LEVELS leaves.
  * every node has one scalar time position (an onset, as a fraction of the
    segment), refining its parent's:

        level 1    absolute: sigmoid(.), in [0, 1]
        level l    parent + SHIFT_DECAY ** (l - 1) * tanh(.)

    At init, the shift heads' biases tile the segment evenly (a balanced
    BRANCHING-ary split of time) and their weights are scaled down, so the
    positions start there whatever the latent.
  * each leaf is one event: a linear map of its vector to the control
    plane's n_nodes forces, relu'd, struck at the leaf's position.  A leaf
    placed outside the segment is silent.
  * events are struck at audio rate, at their exact (fractional) sample
    positions: the force plane is (batch, n_nodes, n_samples), which
    parallel.sample_rate_oscillator takes directly as strikes (and, for the
    noise/bow excitations, smoothed into the envelope a one-frame force
    would have).  So this needs --integrator sample_rate.  Each strike is a
    unit-area gaussian pulse STRIKE_WIDTH samples wide (std), placed by
    fft_shift (a phase ramp per leaf, on a 2x buffer, phase reduced mod 1 in
    float64), so moving it is an exact translation.  See parallel_cont.py's
    docstring for why audio rate and why a pulse (and why the 'learned'
    excitation mix gives the positions noisier gradients than 'impulse').

The tension and damping modulation signals are made the "old way", exactly
as parallel.py makes them: ControlSignalCreator heads on the encoder's
per-frame features, top-16 sparsified rasters at the control rate.

There is no sparsity machinery for the main control signal (no SPARSIFY /
N_TO_KEEP / sparsity penalty / STE relu): the number of events is fixed by
the tree's shape, and the relu on each leaf's forces is the only
rectification.

The loss (--loss, default 'blur') is parallel_cont.py's blur loss, batched:
the L1 between the reconstruction's and the target's mel spectrograms at
several scales -- the spectrogram itself, then gaussian blurs with std 1, 2,
4 ... frames (up to a quarter of the frames) and, with --blur both, 1, 2, 4
... mel bands (up to a quarter of the bands), zero-padded at the ends and,
with --mass-preserving, rescaled back to the unblurred total.  Each level's
L1 is divided by the target's at that level (per example), and the levels
and examples are averaged.  A misplaced event still overlaps its target once
both are blurred enough, so its position gets a gradient toward it; plain
spectrogram L1 mostly just tells it to get quieter.  --loss multiband /
pointcloud / hybrid / texture_stft fall back to parallel.py's losses instead.

Everything else -- the encoders, the hypernetworks, execute_parallel_layer,
reverb, TrainingGuard -- is parallel.py's own code,
imported rather than copied, so it can't drift; its module-level switches
are set from this script's CLI.

The `random` monitor drives the estimated instrument with a few random
events instead of the decoded ones: each at a random (continuous) position,
on one random node, as hard as the decoded events' peak force times a
random factor in RANDOM_EVENT_AMPLITUDE -- rendered by the same strike
renderer.

The self-supervised modes mirror parallel.py's: synthetic audio is rendered
from a known, random instrument and known, random events, encoded and
resynthesized like any other example, and the estimated instrument and events
are also compared with the known ones.  `self_supervised` adds that to
`train`'s real examples, and `self_supervised_only` has no real examples.
The one difference is how forces are compared: as events, by how far force
has to move in time to turn one set into the other (event_loss), rather than
frame by frame.

    python parallel_hierarchical.py --mode overfit
    python parallel_hierarchical.py --mode train
    python parallel_hierarchical.py --mode self_supervised
    python parallel_hierarchical.py --mode self_supervised_only
"""
import math
from argparse import ArgumentParser, BooleanOptionalAction
from itertools import repeat
from random import randint
from typing import List, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import Adam, Optimizer

import conjure
from conjure import (
    SupportedContentType, NumpySerializer, NumpyDeserializer,
    IdentitySerializer, IdentityDeserializer, loggers, serve_conjure)
from conjure.logger import encode_audio

import parallel as P
from parallel_cont import gaussian_blur, mel_filterbank
from config.dotenv import Config
from data.audioiter import AudioIterator
from modules import max_norm
from modules.normalization import unit_norm
from modules.reverb import NeuralReverb
from util import device
from util.overfit import overfit_model


# the event tree: BRANCHING ** N_LEVELS leaves (events)
BRANCHING = 2
N_LEVELS = 5
# level l's shift range (relative to its parent), l >= 2: +- SHIFT_DECAY ** (l - 1) of the segment
SHIFT_DECAY = 1.
# each node's vector, and the hidden width of each level's MLP
TREE_DIM = 128
TREE_WIDTH = 256
# each event's strike: a unit-area gaussian pulse of this std, in samples
# (0: a full-band impulse)
STRIKE_WIDTH = 1.0

# random_forward: the range of the random factor each random event's
# amplitude is scaled by (1 = the decoded events' peak force)
RANDOM_EVENT_AMPLITUDE = (0.1, 1.0)
RANDOM_N_EVENTS = (4, 16)

# the tension/damping modulation rasters (parallel.py's own values)
MOD_N_TO_KEEP = 16

# the self-supervised modes' known events: how many (at most the tree's
# leaves; the range parallel.random_synthetic_control_signals uses), and the
# range each one's force is drawn from
SYNTHETIC_N_EVENTS = (16, 32)
SYNTHETIC_EVENT_AMPLITUDE = (0.1, 1.0)
# weight on event_loss, relative to the rest of the parameter loss (the
# instrument).  Unweighted, its gradient into the shared encoder was ~1/45 of
# every instrument term's together (at init, measured on synthetic examples);
# this puts them on about an equal footing, as parallel.FORCE_WEIGHT does for
# parallel.py's forces
EVENT_WEIGHT = 45.
# weight on the whole parameter loss, relative to the reconstruction loss.
# Don't judge it by the losses' values (at init, ~600 for the parameter loss
# and ~1 for the blur loss): the reconstruction's gradients, through the
# oscillators, are far larger, ~1e3x the parameter loss's in the encoder with
# the blur loss, and ~1e7x with parallel.py's summed multiband loss
PARAM_WEIGHT = 1e6

# the reconstruction loss: 'blur' (this script's, see the module docstring)
# or one of parallel.py's ('multiband', 'pointcloud', 'hybrid',
# 'texture_stft', see parallel.LOSS)
LOSS = 'blur'
# weight on parallel.information_loss.  Not parallel.INFORMATION_COEFF, which
# is sized for its summed spectrogram loss (~1e4): the blur loss is relative,
# as the information loss is, so here ~1 is already a comparable weight
INFORMATION_COEFF = 1
# blur loss: which axes the levels blur ('both', 'time', 'freq', 'none'),
# and whether each blurred level is rescaled to the unblurred total
BLUR = 'both'
MASS_PRESERVING = True
N_MELS = 128
MEL_WINDOW = 2048
MEL_STEP = 256
SAMPLERATE = 22050

CONTROL_RATE = 512
N_SAMPLES = 2 ** 17
N_LAYERS = 2
PORT = 9991
COLLECTION = 'parallel_hierarchical'


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x / torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + eps)


def initial_shift_biases(n_levels: int, branching: int, decay: float) -> List[np.ndarray]:
    """
    jax_hierarchical.initial_shift_biases: raw shifts for each level so that,
    at init, the leaves tile the segment -- child k of a node at level l
    (0-based) sits at its parent's position + ((k + 0.5) / K - 0.5) * K ** -l
    (level 0: the cells' centres themselves)
    """
    k = np.arange(branching)
    biases = []
    for level in range(n_levels):
        if level == 0:
            p = (k + 0.5) / branching
            biases.append(np.log(p / (1 - p)))
        else:
            offset = ((k + 0.5) / branching - 0.5) * branching ** -level
            biases.append(np.arctanh(np.clip(offset / decay ** level, -0.99, 0.99)))
    return biases


class TreeLevel(nn.Module):
    """
    One node vector -> BRANCHING child vectors (RMS-normalized) and
    BRANCHING raw (pre-squashing) time shifts
    """

    def __init__(self, dim: int, branching: int, width: int, shift_bias: np.ndarray):
        super().__init__()
        self.dim = dim
        self.branching = branching
        self.net = nn.Sequential(
            nn.Linear(dim, width),
            nn.LeakyReLU(0.2),
            nn.Linear(width, width),
            nn.LeakyReLU(0.2),
            nn.Linear(width, branching * (dim + 1)),
        )
        # the shift outputs start (nearly) at their biases, so the leaves
        # tile time at init
        last = self.net[-1]
        with torch.no_grad():
            last.weight[branching * dim:].mul_(0.1)
            last.bias[branching * dim:].copy_(torch.from_numpy(shift_bias).float())

    def forward(self, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """v: (batch, n_parents, dim) -> (batch, n_parents * K, dim), (batch, n_parents * K)"""
        batch, n_parents, _ = v.shape
        k, d = self.branching, self.dim
        out = self.net(v)
        children = rms_norm(out[..., :k * d].reshape(batch, n_parents * k, d))
        raw_shift = out[..., k * d:].reshape(batch, n_parents * k)
        return children, raw_shift


class TreeDecoder(nn.Module):
    """
    the instrument latent -> a tree of positioned events -> an audio-rate
    force plane (see the module docstring)
    """

    def __init__(
            self,
            latent_dim: int,
            n_nodes: int,
            n_samples: int,
            branching: int = BRANCHING,
            n_levels: int = N_LEVELS,
            shift_decay: float = SHIFT_DECAY,
            dim: int = TREE_DIM,
            width: int = TREE_WIDTH,
            strike_width: float = STRIKE_WIDTH):

        super().__init__()
        self.n_nodes = n_nodes
        self.n_samples = n_samples
        self.branching = branching
        self.n_levels = n_levels
        self.shift_decay = shift_decay
        self.strike_width = strike_width
        self.n_leaves = branching ** n_levels

        self.root = nn.Linear(latent_dim, dim)
        self.levels = nn.ModuleList([
            TreeLevel(dim, branching, width, bias)
            for bias in initial_shift_biases(n_levels, branching, shift_decay)])

        # each leaf's forces, one per node.  Leaf vectors are RMS 1, so these
        # small weights give forces on the scale of parallel_cont.py's leaves
        # at init, and the bias is mostly positive (~75% of cells alive), so
        # the relu has something to carve away rather than starting half dead
        self.to_forces = nn.Linear(dim, n_nodes)
        with torch.no_grad():
            self.to_forces.weight.uniform_(-0.001, 0.001)
            self.to_forces.bias.uniform_(-0.005, 0.015)

    def tree(self, latents: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        latents: (batch, latent_dim) -> leaf vectors (batch, n_leaves, dim),
        and every level's node positions (batch, n_nodes_at_level), root-most first
        """
        v = rms_norm(self.root(latents))[:, None, :]
        positions = None
        per_level = []
        for level, layer in enumerate(self.levels):
            v, raw = layer(v)
            if level == 0:
                positions = torch.sigmoid(raw)
            else:
                positions = positions.repeat_interleave(self.branching, dim=1) \
                    + self.shift_decay ** level * torch.tanh(raw)
            per_level.append(positions)
        return v, per_level

    def render(self, positions: torch.Tensor, amps: torch.Tensor) -> torch.Tensor:
        """
        positions: (batch, n_events) onsets as fractions of the segment,
        amps: (batch, n_events, n_nodes) -> (batch, n_nodes, n_samples)
        audio-rate forces: each event's vector as a gaussian pulse at its
        exact (fractional) sample position -- fft_shift, as one phase ramp
        per event, on a 2x buffer so nothing wraps into the segment.  Events
        more than half a segment outside it are dropped (silent either way).
        """
        n = self.n_samples
        length = 2 * n
        s = positions * n
        keep = ((s >= -n / 2) & (s < 1.5 * n)).to(amps.dtype).detach()
        amps = amps * keep[..., None]

        # the phase ramp, k * s / length cycles, reduced mod 1 in float64:
        # k * s reaches ~1e10, far past float32's 24 bits
        k = torch.arange(n + 1, device=s.device, dtype=torch.float64)
        cycles = torch.remainder(
            k[None, None, :] * s.double()[..., None] / length, 1.).to(amps.dtype)
        ramps = torch.polar(torch.ones_like(cycles), -2 * math.pi * cycles)   # (batch, events, bins)
        if self.strike_width > 0:
            pulse = torch.exp(-0.5 * (2 * math.pi * k.to(amps.dtype) / length * self.strike_width) ** 2)
            ramps = ramps * pulse

        spec = torch.einsum('ben,bek->bnk', amps.to(ramps.dtype), ramps)     # (batch, nodes, bins)
        return torch.fft.irfft(spec, n=length, dim=-1)[..., :n]

    def forward(self, latents: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
        """
        latents: (batch, latent_dim) -> the force plane (batch, n_nodes,
        n_samples), every level's positions, and the leaves' forces
        (batch, n_leaves, n_nodes)
        """
        leaves, per_level = self.tree(latents)
        amps = torch.relu(self.to_forces(leaves))
        return self.render(per_level[-1], amps), per_level, amps


class HierarchicalInstrumentAutoencoder(nn.Module):
    """
    parallel.InstrumentAutoencoder, with the main control signal decoded
    from the pooled instrument latent by a TreeDecoder (see the module
    docstring)
    """

    def __init__(
            self,
            n_samples: int,
            n_nodes: int,
            control_rate: int,
            n_layers: int,
            channels: int,
            filter_size: int,
            n_filter_taps: int = P.N_FILTER_TAPS,
            base_resonance: float = 0.5,
            tension_dict_size: int = 1024,
            tension_exponent_range: Tuple[float, float] = P.TENSION_EXPONENT_RANGE,
            tension_dict_seed: int = 0,
            branching: int = BRANCHING,
            n_levels: int = N_LEVELS,
            shift_decay: float = SHIFT_DECAY,
            tree_dim: int = TREE_DIM,
            tree_width: int = TREE_WIDTH,
            strike_width: float = STRIKE_WIDTH):

        super().__init__()
        self.n_samples = n_samples
        self.n_nodes = n_nodes
        self.control_rate = control_rate
        self.n_frames = n_samples // control_rate
        self.n_layers = n_layers
        self.channels = channels
        self.filter_size = filter_size
        self.n_filter_taps = n_filter_taps

        self.hyper_params = P.HyperParameters(
            n_samples=n_samples,
            n_frames=self.n_frames,
            base_resonance=base_resonance,
            mass_coeff=P.MASS_COEFF
        )

        self.register_buffer('d', torch.ones(1, self.n_nodes, 1))
        self.register_buffer('_id', torch.ones(1, self.n_nodes, 1))
        self.register_buffer('t', torch.linspace(0, 10, self.n_samples))

        if P.ENCODER_ARCH == 'unet':
            self.analysis = P.UNetAnalysis(n_samples, control_rate, channels)
        elif P.ENCODER_ARCH == 'transformer':
            self.analysis = P.TransformerAnalysis(
                n_samples, control_rate, channels,
                n_layers=P.TRANSFORMER_N_LAYERS,
                n_heads=P.TRANSFORMER_N_HEADS,
                anticausal=P.TRANSFORMER_ANTICAUSAL,
                level_mode=P.TRANSFORMER_LEVEL_MODE)
        elif P.ENCODER_ARCH == 'mp':
            if P.MP_DICT_PATH is None:
                raise ValueError("ENCODER_ARCH 'mp' requires --mp-dict-path")
            self.analysis = P.MPAnalysis(
                n_samples, control_rate, channels, P.MP_DICT_PATH,
                n_layers=P.MP_ENCODER_N_LAYERS,
                n_heads=P.MP_ENCODER_N_HEADS,
                anticausal=P.MP_ENCODER_ANTICAUSAL,
                n_time_freqs=P.MP_ENCODER_TIME_FREQS,
                output_gain=P.MP_ENCODER_OUTPUT_GAIN)
        else:
            self.analysis = P.Analysis(n_samples, control_rate, channels)

        self.hyper_networks = nn.ModuleList([
            P.InstrumentHyperNetwork(
                channels, n_nodes, filter_size,
                n_filter_taps=n_filter_taps,
                tension_dict_size=tension_dict_size,
                tension_exponent_range=tension_exponent_range,
                tension_dict_seed=tension_dict_seed + i,
                max_log10_tension=P.tension_ceiling(P.synthetic_dt(n_samples)))
            for i in range(n_layers)
        ])

        if P.ENCODER_ARCH != 'unet':
            # attention pooling of the per-frame features into the latent
            self.latents = P.ControlSignalCreator(
                channels, channels, n_to_keep=0, sparsify=False)
            self.latents_attn = P.ControlSignalCreator(
                channels, channels, n_to_keep=0, sparsify=False)

        # the modulation rasters, made as parallel.py makes them
        self.tension = P.ControlSignalCreator(
            channels, n_nodes, n_to_keep=MOD_N_TO_KEEP, sparsify=True)
        self.damp = P.ControlSignalCreator(
            channels, n_nodes, n_to_keep=MOD_N_TO_KEEP, sparsify=True)

        self.verb = NeuralReverb.from_directory(
            Config.impulse_response_path(), samplerate=22050, n_samples=n_samples)

        self.room_mix = P.ParameterGenerator(channels, self.verb.n_rooms)
        self.wet_dry = P.ParameterGenerator(channels, 2)

        self.excitation_mix = P.ParameterGenerator(channels, len(P.EXCITATIONS))
        self.to_bow_tension = P.ParameterGenerator(channels, 1)

        self.layer_mix = nn.Parameter(torch.zeros(n_layers).uniform_(-0.01, 0.01))
        self.final_gain = nn.Parameter(torch.zeros(1).uniform_(0.5, 1.5))

        self.apply(P.init_func)

        # built after init_func, which would zero its tuned biases (the
        # shift heads' tiling, the leaf forces' positive offset)
        self.control = TreeDecoder(
            latent_dim=channels,
            n_nodes=n_nodes,
            n_samples=n_samples,
            branching=branching,
            n_levels=n_levels,
            shift_decay=shift_decay,
            dim=tree_dim,
            width=tree_width,
            strike_width=strike_width)

        # the rest mirrors InstrumentAutoencoder.__init__ exactly
        if not P.USE_TENSION_DICTIONARY:
            for hyper in self.hyper_networks:
                with torch.no_grad():
                    hyper.to_tension.ln1.bias.uniform_(*tension_exponent_range)

        with torch.no_grad():
            self.to_bow_tension.ln1.bias.uniform_(*tension_exponent_range)

        if P.INIT_OPERATING_POINT:
            for hyper in self.hyper_networks:
                hyper.init_operating_point()
            with torch.no_grad():
                if P.INTEGRATOR == 'sample_rate' and not P.SUM_LAYER_OUTPUTS:
                    for hyper in self.hyper_networks[:-1]:
                        hyper.gain.ln1.bias.uniform_(0.5 * P.FM_LAYER_GAIN, 1.5 * P.FM_LAYER_GAIN)
                self.room_mix.ln1.bias.uniform_(0, 1)
                self.wet_dry.ln1.bias.copy_(torch.tensor([1., 0.5]))
                self.excitation_mix.ln1.bias.zero_()

    @property
    def n_leaves(self) -> int:
        return self.control.n_leaves

    def compute_excitation(self, latents: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return P.InstrumentAutoencoder.compute_excitation(self, latents)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """audio -> the pooled instrument latent (batch, channels), and the per-frame features"""
        if P.ENCODER_ARCH == 'unet':
            return self.analysis(x)

        if P.ENCODER_ARCH == 'transformer':
            features, _log_level = self.analysis(x)
        else:
            features = self.analysis(x)

        l = self.latents(features)
        attn = self.latents_attn(features)
        if P.USE_ATTENTION_NORM:
            attn = unit_norm(attn, dim=-1)
        return torch.mean(l * attn, dim=-1), features

    def estimate_params(self, x: torch.Tensor) -> dict:
        """
        everything forward() synthesizes from: the decoded force plane (and
        the tree behind it), the modulation rasters, each layer's
        instrument definition, and the reverb settings
        """
        latents, features = self.encode(x)

        if P.INTEGRATOR != 'sample_rate':
            raise ValueError('the audio-rate event drive needs --integrator sample_rate')
        forces, per_level, leaf_forces = self.control(latents)

        tension_mod = self.tension(features) * P.TENSION_MOD_SCALE
        damp_mod = self.damp(features) * P.DAMP_MOD_SCALE

        excitation_mix, bow_tension = self.compute_excitation(latents)
        params_list = []
        for layer in self.hyper_networks:
            params: P.InstrumentDefinitionTensors = layer.forward(latents)
            params.excitation_mix = excitation_mix
            params.bow_tension = bow_tension
            params.damping = P.compute_damping(params.damping, self.hyper_params.base_resonance)
            params_list.append(params)

        return dict(
            forces=forces,
            positions=per_level,
            leaf_forces=leaf_forces,
            tension_mod=tension_mod,
            damp_mod=damp_mod,
            params_list=params_list,
            rooms=torch.relu(self.room_mix.forward(latents)),
            wet_dry=self.wet_dry.forward(latents))

    def synthesize(self, est: dict, forces: torch.Tensor = None) -> torch.Tensor:
        """an estimate_params dict -> audio, driven by its forces, or by `forces` when given"""
        forces = est['forces'] if forces is None else forces

        static = P.StaticTensors(
            time=self.t,
            damping=self.d,
            initial_displacement=self._id
        )

        tm = None
        layer_outputs = []
        for params in est['params_list']:
            tm, _ = P.execute_parallel_layer(
                instrument=params,
                hyper=self.hyper_params,
                static=static,
                forces=forces,
                damp_mod=est['damp_mod'],
                tension_mod=est['tension_mod'],
                tension_modifier=tm
            )
            layer_outputs.append(tm)

        if P.SUM_LAYER_OUTPUTS:
            stacked = torch.stack(layer_outputs, dim=-1)
            tm = torch.einsum('bctl,l->bct', stacked, self.layer_mix)
        else:
            tm = layer_outputs[-1]

        tm = torch.sum(tm, dim=1, keepdim=True)

        mx = est['wet_dry']
        if P.USE_REVERB:
            wet = self.verb.forward(tm, est['rooms'])
            stacked = torch.stack([tm, wet], dim=-1)
            mixed = torch.einsum('bctm,bm->bct', stacked, mx)
        else:
            mixed = tm * mx[:, 0, None, None]

        return mixed * self.final_gain

    def forward(self, x: torch.Tensor) -> Tuple[dict, torch.Tensor]:
        """audio -> (the estimate_params dict, the reconstruction)"""
        est = self.estimate_params(x)
        return est, self.synthesize(est)

    def random_forward(self, x: torch.Tensor, n_events: int = None) -> torch.Tensor:
        """
        the instrument estimated from x, driven by n_events random events
        (random RANDOM_N_EVENTS when None) instead of its decoded ones: each
        at a random position, on one random node, as hard as the decoded
        events' peak force (per example) times a random factor in
        RANDOM_EVENT_AMPLITUDE
        """
        est = self.estimate_params(x)
        batch = x.shape[0]
        n_events = n_events or randint(*RANDOM_N_EVENTS)

        scale = est['leaf_forces'].reshape(batch, -1).amax(dim=-1)            # (batch,)
        positions = torch.rand(batch, n_events, device=x.device)
        nodes = torch.randint(0, self.n_nodes, (batch, n_events), device=x.device)
        amps = F.one_hot(nodes, self.n_nodes).to(scale.dtype) \
            * torch.empty(batch, n_events, 1, device=x.device).uniform_(*RANDOM_EVENT_AMPLITUDE) \
            * scale[:, None, None]

        return self.synthesize(est, forces=self.control.render(positions, amps))


def forces_image(forces: torch.Tensor, n_frames: int) -> torch.Tensor:
    """(batch, n_nodes, n_samples) audio-rate forces -> (batch, n_nodes, n_frames): each frame's peak, in [0, 1]"""
    batch, n_nodes, _ = forces.shape
    f = forces.abs().reshape(batch, n_nodes, n_frames, -1).amax(-1)
    return f / (f.max() + 1e-12)


def positions_image(per_level: List[torch.Tensor], n_frames: int) -> torch.Tensor:
    """
    per_level: each (n_nodes_at_level,), one example's -> (n_levels,
    n_frames): for each level, how many of its nodes start in each frame,
    relative to that level's busiest frame
    """
    rows = []
    for p in per_level:
        frames = torch.floor(p * n_frames).long()
        frames = frames[(frames >= 0) & (frames < n_frames)]
        row = torch.bincount(frames, minlength=n_frames).float()
        rows.append(row / (row.max() + 1e-12))
    return torch.stack(rows)


def tree_summary(est: dict) -> str:
    leaves = est['positions'][-1]
    audible = ((leaves >= 0) & (leaves < 1)).float().mean()
    alive = (est['leaf_forces'] > 0).float().mean()
    return (
        f'leaf onsets: spread {leaves.std(dim=-1).mean().item():.3f}, audible {audible.item():.2f}; '
        f'leaf cells alive {alive.item():.2f}, force max {est["leaf_forces"].max().item():.3g}')


_MEL_FB = mel_filterbank(MEL_WINDOW, N_MELS, SAMPLERATE).to(device)


def mel_spectrogram(x: torch.Tensor) -> torch.Tensor:
    """(batch, 1, n_samples) -> (batch, frames, mels)"""
    spec = P.stft(x, MEL_WINDOW, MEL_STEP, pad=True)
    return (spec @ _MEL_FB)[:, 0]


def blur_levels(grid: torch.Tensor) -> List[torch.Tensor]:
    """
    grid: (batch, frames, features).  The grid, then gaussian blurs with std
    1, 2, 4 ... along time (up to a quarter of the frames) and/or features
    (up to a quarter of them), each axis's std capped separately
    (parallel_cont.blur_levels, per example)
    """
    _, n_frames, n_features = grid.shape
    n_time = int(np.log2(n_frames)) - 1 if BLUR in ('both', 'time') else 0
    n_freq = int(np.log2(n_features)) - 1 if BLUR in ('both', 'freq') else 0
    total = grid.sum(dim=(1, 2), keepdim=True)
    levels = [grid]
    for i in range(max(n_time, n_freq)):
        y = grid
        if n_time:
            y = gaussian_blur(y, 2.0 ** min(i, n_time - 1), 1)
        if n_freq:
            y = gaussian_blur(y, 2.0 ** min(i, n_freq - 1), 2)
        if MASS_PRESERVING:
            y = y * (total / (y.sum(dim=(1, 2), keepdim=True) + 1e-12))
        levels.append(y)
    return levels


def blur_level_losses(target: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
    """(n_levels,): each level's mel L1, relative to the target's, averaged over the batch"""
    t = blur_levels(mel_spectrogram(target))
    r = blur_levels(mel_spectrogram(recon))
    return torch.stack([
        (torch.abs(a - b).sum(dim=(1, 2)) / (torch.abs(b).sum(dim=(1, 2)) + 1e-8)).mean()
        for a, b in zip(r, t)])


def loss_func(target: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
    """a: the target, b: the reconstruction, each (batch, 1, n_samples); see LOSS"""
    if LOSS == 'blur':
        return blur_level_losses(target, recon).mean()
    return P.loss_func(target, recon)


def reconstruction_loss(target: torch.Tensor, recon: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """the reconstruction loss (LOSS), plus parallel.py's information loss: (loss, info_loss)"""
    info_loss = P.information_loss(target, P.maybe_max_norm(recon))
    loss = loss_func(target, P.maybe_max_norm(recon)) + info_loss * INFORMATION_COEFF
    return loss, info_loss


def make_model_kwargs(n_samples: int, n_nodes: int, n_layers: int, args) -> dict:
    """HierarchicalInstrumentAutoencoder's constructor args, as every mode builds it"""
    return dict(
        n_samples=n_samples,
        n_nodes=n_nodes,
        control_rate=CONTROL_RATE,
        n_layers=n_layers,
        channels=P.CHANNELS,
        filter_size=P.FILTER_SIZE,
        base_resonance=P.BASE_RESONANCE,
        tension_dict_seed=randint(0, int(1e5)),
        branching=args.branching,
        n_levels=args.n_levels,
        shift_decay=args.shift_decay,
        tree_dim=args.tree_dim,
        tree_width=args.tree_width,
        strike_width=args.strike_width)


def control_loggers(collection) -> List[conjure.Conjure]:
    """the force plane (each frame's peak) and the tree's positions, for the first example"""
    return list(loggers(
        ['forces', 'positions'],
        SupportedContentType.Spectrogram.value,
        lambda x: x.data.cpu().numpy()[0],
        collection,
        NumpySerializer(),
        NumpyDeserializer()))


def log_control(model: HierarchicalInstrumentAutoencoder, est: dict, forces_logger, positions_logger):
    with torch.no_grad():
        forces_logger(forces_image(est['forces'][:1].detach(), model.n_frames))
        per_level = [p[0].detach() for p in est['positions']]
        positions_logger(positions_image(per_level, model.n_frames)[None])


def train_ae(batch_size: int, n_nodes: int, n_samples: int, n_layers: int, args, resume: str = None):
    samplerate = 22050

    model_kwargs = make_model_kwargs(n_samples, n_nodes, n_layers, args)
    model = HierarchicalInstrumentAutoencoder(**model_kwargs).to(device)
    print(
        f'loss {LOSS}' + (f' (blur {BLUR})' if LOSS == 'blur' else '') + '; '
        f'{model.n_leaves} events per example ({args.n_levels} levels x branching {args.branching}), '
        f'each a vector of {n_nodes} forces, struck at audio rate; '
        f'excitation {P.FIXED_EXCITATION or "learned"}')

    stream = AudioIterator(
        batch_size=batch_size,
        n_samples=n_samples,
        samplerate=samplerate,
        normalize=True)

    collection = P.make_collection(COLLECTION)

    recon_audio, orig_audio, random_audio = loggers(
        ['recon', 'orig', 'random'],
        'audio/wav',
        encode_audio,
        collection)
    forces_logger, positions_logger = control_loggers(collection)

    serve_conjure([
        orig_audio,
        recon_audio,
        random_audio,
        forces_logger,
        positions_logger,
    ],
        port=PORT,
        n_workers=1,
        web_components_version=P.WEB_COMPONENTS_VERSION
    )

    optim = Adam(model.parameters(), lr=P.LEARNING_RATE)
    guard = P.TrainingGuard('train', model, optim, model_kwargs)
    if resume:
        guard.resume(resume)

    for i, batch in enumerate(iter(stream)):
        optim.zero_grad()
        batch = batch.view(-1, 1, n_samples).to(device)
        orig_audio(batch[0, ...])

        est, recon = model.forward(batch)
        loss, info_loss = reconstruction_loss(batch, recon)

        recon_audio(max_norm(recon[0, ...]))
        log_control(model, est, forces_logger, positions_logger)
        with torch.no_grad():
            rnd = model.random_forward(batch[:1])
            random_audio(max_norm(rnd[0, ...]))

        loss.backward()

        if not guard(dict(batch=batch, recon=recon), dict(loss=loss, info=info_loss)):
            continue

        print(
            guard.step, loss.item(),
            'info', info_loss.item(),
            'real_norm', P.avg_norm(batch).item(),
            'recon_norm', P.avg_norm(recon).item(),
            tree_summary(est),
            guard.format_diagnostics())


def random_synthetic_events(
        batch_size: int, n_nodes: int, n_leaves: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    known events, as the tree decodes them: positions (batch, n_events), and
    forces (batch, n_events, n_nodes).  Each strikes one random node, as in
    parallel.random_synthetic_control_signals' sparse rasters, at a random
    (continuous) position in the segment.  There are never more than the
    tree has leaves to represent.
    """
    lo, hi = SYNTHETIC_N_EVENTS
    n_events = randint(min(lo, n_leaves), min(hi, n_leaves))
    positions = torch.rand(batch_size, n_events, device=device)
    nodes = torch.randint(0, n_nodes, (batch_size, n_events), device=device)
    amps = torch.empty(batch_size, n_events, 1, device=device).uniform_(*SYNTHETIC_EVENT_AMPLITUDE)
    return positions, F.one_hot(nodes, n_nodes).to(amps.dtype) * amps


@torch.no_grad()
def make_synthetic_example(model: HierarchicalInstrumentAutoencoder, batch_size: int) -> dict:
    """
    parallel.make_synthetic_example, driven by known events, rendered by the
    tree's own strike renderer, rather than a per-frame raster
    """
    positions, amps = random_synthetic_events(batch_size, model.n_nodes, model.n_leaves, device)
    example = P.make_synthetic_example(
        model, batch_size, device, known_cs=model.control.render(positions, amps))
    return dict(known_positions=positions, known_event_forces=amps, **example)


def event_loss(
        known_positions: torch.Tensor, known_forces: torch.Tensor,
        est_positions: torch.Tensor, est_forces: torch.Tensor) -> torch.Tensor:
    """
    positions: (batch, n_events), forces: (batch, n_events, n_nodes), where
    the known and estimated n_events may differ.  Returns the 1D Wasserstein
    distance between the two sets of events along time, in units of force *
    segment lengths, summed over the batch.

    This stands in for parallel.instrument_param_loss's force term, the L1
    between per-frame forces summed over nodes.  It's likewise invariant to
    the order of the nodes (forces are summed over them) and, here, of the
    events.  But an L1 says nothing about which way to move a misplaced
    event, where this has a constant pull on it toward where force is
    missing, however far away that is.

    With equal total force, the distance is the area between the two
    cumulative forces.  Otherwise, it depends on which end they accumulate
    from, so this averages the two: then a missing (or extra) event costs
    half its force, wherever it is in the segment.
    """
    known_mass, est_mass = known_forces.sum(dim=-1), est_forces.sum(dim=-1)
    # zero-force events at both ends, so the area covers the whole segment
    ends = torch.tensor([[0., 1.]], device=est_positions.device).expand(est_positions.shape[0], 2)
    positions = torch.cat([ends, known_positions, est_positions], dim=1)
    mass = torch.cat([torch.zeros_like(ends), known_mass, -est_mass], dim=1)

    positions, order = torch.sort(positions, dim=1)
    cumulative = torch.cumsum(torch.gather(mass, 1, order), dim=1)
    from_start = cumulative[:, :-1]
    from_end = cumulative[:, -1:] - from_start
    return (0.5 * (from_start.abs() + from_end.abs()) * torch.diff(positions, dim=1)).sum()


def synthetic_example_loss(
        model: HierarchicalInstrumentAutoencoder, example: dict) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """
    (reconstruction loss, (weighted) parameter-recovery loss, {terms and
    outputs}) for a make_synthetic_example example
    """
    target = example['synthetic_audio']
    est, recon = model.forward(target)
    recon_loss, info_loss = reconstruction_loss(P.maybe_max_norm(target), recon)

    events = event_loss(
        example['known_positions'], example['known_event_forces'],
        est['positions'][-1], est['leaf_forces'])
    instrument = P.instrument_param_loss(
        None, None,
        example['known_tension_mod'], est['tension_mod'],
        example['known_damp_mod'], est['damp_mod'],
        example['known_params'], est['params_list'],
        example['known_rooms'], est['rooms'],
        example['known_wet_dry'], est['wet_dry'])
    param_loss = PARAM_WEIGHT * (EVENT_WEIGHT * events + instrument)
    return recon_loss, param_loss, dict(
        est=est, recon=recon, info_loss=info_loss, event_loss=events, instrument_loss=instrument)


def log_synthetic_control(control_loggers: List[conjure.Conjure], example: dict, est: dict, n_frames: int):
    """
    parallel.log_synthetic_control: the first synthetic example's known and
    estimated forces (each frame's peak) and modulation rasters
    """
    P.log_synthetic_control(
        control_loggers,
        dict(
            known_cs=forces_image(example['known_cs'][:1], n_frames),
            known_tension_mod=example['known_tension_mod'],
            known_damp_mod=example['known_damp_mod']),
        dict(
            est_cs=forces_image(est['forces'][:1].detach(), n_frames),
            est_tension_mod=est['tension_mod'].detach(),
            est_damp_mod=est['damp_mod'].detach()))


def self_supervised(
        batch_size: int, n_nodes: int, n_samples: int, n_layers: int, args,
        resume: str = None, real_examples: bool = True):
    """
    parallel.self_supervised: each step has a batch of real examples, handled
    exactly as in train_ae, and one of synthetic examples, whose known
    instrument and events are also compared with the model's estimates of
    them (see synthetic_example_loss).

    real_examples=False is parallel.self_supervised_only: synthetic examples
    alone, to check whether the model can recover known parameters at all.
    """
    mode = 'self_supervised' if real_examples else 'self_supervised_only'

    model_kwargs = make_model_kwargs(n_samples, n_nodes, n_layers, args)
    model = HierarchicalInstrumentAutoencoder(**model_kwargs).to(device)
    print(
        f'{mode}; loss {LOSS}' + (f' (blur {BLUR})' if LOSS == 'blur' else '') + '; '
        f'param weight {PARAM_WEIGHT:g}; '
        f'{model.n_leaves} events per example ({args.n_levels} levels x branching {args.branching}); '
        f'excitation {P.FIXED_EXCITATION or "learned"}')

    collection = P.make_collection(f'{COLLECTION}_{mode}')

    synth_audio, synth_recon_audio = loggers(
        ['synth-orig', 'synth-recon'], 'audio/wav', encode_audio, collection)
    synth_control_loggers = P.image_loggers(P.SYNTHETIC_CONTROL_LOGGERS, collection)
    all_loggers = [synth_audio, synth_recon_audio, *synth_control_loggers]

    if real_examples:
        recon_audio, orig_audio = loggers(['recon', 'orig'], 'audio/wav', encode_audio, collection)
        forces_logger, positions_logger = control_loggers(collection)
        all_loggers = [orig_audio, recon_audio, forces_logger, positions_logger, *all_loggers]
        batches = iter(AudioIterator(
            batch_size=batch_size,
            n_samples=n_samples,
            samplerate=SAMPLERATE,
            normalize=True))
    else:
        batches = repeat(None)

    serve_conjure(
        all_loggers,
        port=PORT,
        n_workers=1,
        web_components_version=P.WEB_COMPONENTS_VERSION
    )

    optim = Adam(model.parameters(), lr=P.LEARNING_RATE)
    guard = P.TrainingGuard(mode, model, optim, model_kwargs)
    if resume:
        guard.resume(resume)

    for batch in batches:
        optim.zero_grad()
        inputs, losses, report = {}, {}, []

        # each half is backpropagated on its own, which gives the same
        # gradients as their sum would, but frees the first's graph before
        # building the second's

        # --- real examples: identical to train_ae ---
        if real_examples:
            batch = batch.view(-1, 1, n_samples).to(device)
            orig_audio(batch[0, ...])
            est, recon = model.forward(batch)
            real_loss, real_info = reconstruction_loss(batch, recon)
            real_loss.backward()

            recon_audio(max_norm(recon[0, ...].detach()))
            log_control(model, est, forces_logger, positions_logger)
            inputs.update(batch=batch, recon=recon.detach())
            losses.update(real=real_loss.detach())
            report += [
                'real_info', real_info.item(),
                'real_norm', P.avg_norm(batch).item(),
                'recon_norm', P.avg_norm(recon.detach()).item(),
                tree_summary(est)]
            del est, recon, real_loss, real_info

        # --- synthetic examples: known params/events -> known audio ---
        example = make_synthetic_example(model, batch_size)
        synthetic_audio = example['synthetic_audio']
        synth_audio(synthetic_audio[0, ...])

        synth_recon_loss, param_loss, synth = synthetic_example_loss(model, example)
        (synth_recon_loss + param_loss).backward()

        synth_recon = synth['recon'].detach()
        synth_recon_audio(max_norm(synth_recon[0, ...]))
        log_synthetic_control(synth_control_loggers, example, synth['est'], model.n_frames)
        inputs.update(synth_recon=synth_recon, **example)
        losses.update(synth_recon=synth_recon_loss.detach(), param=param_loss.detach())
        report += [
            'synth_info', synth['info_loss'].item(),
            'synth_norm', P.avg_norm(synthetic_audio).item(),
            'synth_recon_norm', P.avg_norm(synth_recon).item(),
            'synth', tree_summary(synth['est'])]

        if not guard(inputs, losses):
            continue

        print(
            guard.step,
            *(f'{name} {value.item():.5g}' for name, value in losses.items()),
            f'(unweighted: events {synth["event_loss"].item():.4g}, '
            f'instrument {synth["instrument_loss"].item():.4g})',
            *report,
            guard.format_diagnostics())


def overfit_autoencoder(n_nodes: int, n_samples: int, n_layers: int, args):
    model = HierarchicalInstrumentAutoencoder(
        **make_model_kwargs(n_samples, n_nodes, n_layers, args)).to(device)
    print(
        f'{model.n_leaves} events ({args.n_levels} levels x branching {args.branching}), '
        f'each a vector of {n_nodes} forces, struck at audio rate; '
        f'excitation {P.FIXED_EXCITATION or "learned"}')

    def logger_factory(collection):
        # (no name may be a prefix of another, including overfit_model's
        # 'target' and 'recon')
        rnd, = conjure.loggers(
            ['random'],
            SupportedContentType.Audio.value,
            encode_audio,
            collection,
            IdentitySerializer(),
            IdentityDeserializer())
        return [*control_loggers(collection), rnd]

    def training_loop_hook(
            iteration: int,
            loggers: List[conjure.Conjure],
            model: HierarchicalInstrumentAutoencoder,
            optim: Optimizer,
            target: torch.Tensor):

        forces_logger, positions_logger, rnd_logger = loggers

        with torch.no_grad():
            est = model.estimate_params(target)
            log_control(model, est, forces_logger, positions_logger)
            rnd = model.random_forward(target)
            rnd_logger(max_norm(rnd))
            print(tree_summary(est))

    def model_eval(model: HierarchicalInstrumentAutoencoder, _, target: torch.Tensor):
        _est, recon = model.forward(target)
        loss, info_loss = reconstruction_loss(target, recon)
        print('info', info_loss.item())
        return recon, loss

    overfit_model(
        n_samples=n_samples,
        model=model,
        loss_func=loss_func,
        logger_factory=logger_factory,
        training_loop_hook=training_loop_hook,
        model_eval=model_eval,
        collection=P.make_collection(COLLECTION),
        learning_rate=P.LEARNING_RATE,
        web_components_version=P.WEB_COMPONENTS_VERSION,
        port=PORT
    )


if __name__ == '__main__':

    parser = ArgumentParser()
    parser.add_argument(
        '--mode', choices=['train', 'overfit', 'self_supervised', 'self_supervised_only'], required=True)

    # the event tree
    parser.add_argument('--branching', type=int, default=BRANCHING)
    parser.add_argument(
        '--n-levels', type=int, default=N_LEVELS,
        help='tree depth; there are branching ** n_levels events')
    parser.add_argument(
        '--shift-decay', type=float, default=SHIFT_DECAY,
        help="level l's shift range (relative to its parent), l >= 2: +- decay ** (l - 1) of the segment")
    parser.add_argument('--tree-dim', type=int, default=TREE_DIM, help="each tree node's vector size")
    parser.add_argument('--tree-width', type=int, default=TREE_WIDTH, help="each tree level's MLP hidden width")
    parser.add_argument(
        '--strike-width', type=float, default=STRIKE_WIDTH,
        help="each event's strike: a unit-area gaussian pulse of this std, in samples (0: an impulse)")

    # passed through to parallel.py's globals, as in its own CLI
    parser.add_argument(
        '--no-reverb', action='store_true',
        help="drop the reverb's wet branch, keeping only the dry signal at its learned dry gain")
    parser.add_argument(
        '--excitation', choices=P.EXCITATIONS, default=None,
        help="pin the excitation mix to this one excitation (one-hot) instead of learning it "
             "('impulse' gives the event positions the cleanest gradients, see parallel_cont.py)")
    parser.add_argument(
        '--loss', choices=['blur', 'multiband', 'pointcloud', 'hybrid', 'texture_stft'], default=LOSS,
        help="reconstruction loss: 'blur' (multiscale blurred mel L1, see the module docstring), "
             "or one of parallel.py's (see parallel.LOSS)")
    parser.add_argument(
        '--blur', choices=['both', 'time', 'freq', 'none'], default=BLUR,
        help="--loss blur only: which axes the loss levels blur")
    parser.add_argument(
        '--mass-preserving', action=BooleanOptionalAction, default=MASS_PRESERVING,
        help='--loss blur only: rescale each blurred level to the unblurred total (undo edge leakage)')
    parser.add_argument(
        '--mp-dict-path', default=None,
        help='--loss pointcloud/hybrid and --encoder mp only: .npz of dictionaries')
    parser.add_argument(
        '--encoder', choices=['conv', 'unet', 'transformer', 'mp'], default=P.ENCODER_ARCH,
        help='the encoder (see parallel.ENCODER_ARCH)')
    parser.add_argument('--pointcloud-weight', type=float, default=P.POINTCLOUD_WEIGHT)
    parser.add_argument(
        '--texture-weight', type=float, default=P.TEXTURE_WEIGHT,
        help='--loss texture_stft only: weight of the texture loss, added to the spectrogram L1 loss')
    parser.add_argument(
        '--param-weight', type=float, default=PARAM_WEIGHT,
        help='self_supervised/self_supervised_only: weight of the parameter loss, relative to the '
             "reconstruction loss, whose gradients are much larger (see PARAM_WEIGHT)")
    parser.add_argument(
        '--event-weight', type=float, default=EVENT_WEIGHT,
        help="self_supervised/self_supervised_only: weight of the events' positions and forces within "
             'the parameter loss (see event_loss)')
    parser.add_argument('--level-weight', type=float, default=P.LEVEL_WEIGHT)
    parser.add_argument('--relation-weight', type=float, default=P.RELATION_WEIGHT)
    parser.add_argument('--relation-pairs', choices=['local', 'random', 'all'], default=P.RELATION_PAIRS)
    parser.add_argument('--relation-k', type=int, default=P.RELATION_K)
    parser.add_argument(
        '--resume', default=None,
        help='every mode but overfit: a checkpoint .pt (see parallel.TrainingGuard) to restore from')

    args = parser.parse_args()

    if args.branching < 1 or args.n_levels < 1:
        parser.error('--branching and --n-levels must be >= 1')
    if args.loss in ('pointcloud', 'hybrid') and args.mp_dict_path is None:
        parser.error(f'--loss {args.loss} requires --mp-dict-path')
    if args.encoder == 'mp' and args.mp_dict_path is None:
        parser.error('--encoder mp requires --mp-dict-path')

    LOSS = args.loss
    BLUR = args.blur
    MASS_PRESERVING = args.mass_preserving
    PARAM_WEIGHT = args.param_weight
    EVENT_WEIGHT = args.event_weight
    # parallel.py's own loss, when it's one of its
    if LOSS != 'blur':
        P.LOSS = LOSS
    P.MP_DICT_PATH = args.mp_dict_path
    P.POINTCLOUD_WEIGHT = args.pointcloud_weight
    P.TEXTURE_WEIGHT = args.texture_weight
    P.LEVEL_WEIGHT = args.level_weight
    P.RELATION_WEIGHT = args.relation_weight
    P.RELATION_PAIRS = args.relation_pairs
    P.RELATION_K = args.relation_k
    P.ENCODER_ARCH = args.encoder
    P.USE_REVERB = not args.no_reverb
    P.FIXED_EXCITATION = args.excitation
    # the audio-rate event drive only works with the per-sample integrator
    P.INTEGRATOR = 'sample_rate'
    P.CHECKPOINT_ROOT = f'checkpoints/{COLLECTION}'
    P.NAN_DUMP_ROOT = f'nan_dumps/{COLLECTION}'

    if args.mode == 'train':
        train_ae(
            batch_size=2,
            n_nodes=P.N_NODES,
            n_samples=N_SAMPLES,
            n_layers=N_LAYERS,
            args=args,
            resume=args.resume)
    elif args.mode in ('self_supervised', 'self_supervised_only'):
        # parallel.py's batch sizes
        real_examples = args.mode == 'self_supervised'
        self_supervised(
            batch_size=2 if real_examples else 1,
            n_nodes=P.N_NODES,
            n_samples=N_SAMPLES,
            n_layers=N_LAYERS,
            args=args,
            resume=args.resume,
            real_examples=real_examples)
    elif args.mode == 'overfit':
        overfit_autoencoder(
            n_nodes=P.N_NODES,
            n_samples=N_SAMPLES,
            n_layers=N_LAYERS,
            args=args)
