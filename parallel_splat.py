"""
"parallel splat": `parallel_hierarchical.py`, but with every control signal
-- the main force plane *and* the tension and damping modulation signals --
decoded from the bottleneck (the pooled instrument latent) as a flat set of
2D gaussian "splats" on the control plane, rather than a tree of strikes
(forces) and top-k rasters read off the encoder's per-frame features
(tension/damping mods).

  * N_EVENTS force events and N_MOD_EVENTS tension-mod and damping-mod
    events (each).  One MLP maps the latent to every event's parameters:

        time centre      sigmoid(.), a fraction of the segment
        channel centre   sigmoid(.), a fraction of the control plane's
                         channel axis (control channels for the forces,
                         which force_router then routes to nodes; nodes for
                         the mods)
        time spread      a std, log-uniform in [min, max]:
                         sigmoid(.) between them in log space
        channel spread   likewise
        amplitude        forces: softplus(.), >= 0
                         tension mods: linear (signed), times parallel.py's
                         TENSION_MOD_SCALE
                         damping mods: softplus(.), times its
                         DAMP_MOD_SCALE, which is negative, so they can
                         only make decays faster

    The max spread on each axis (MAX_TIME_SPREAD, MAX_CHANNEL_SPREAD, as
    fractions of the axis) is half the axis: one event can cover the whole
    control plane and/or the whole segment.
  * each 2D gaussian is separable, so it's rendered as the outer product of
    a channel profile and a time profile, each a gaussian placed by
    fft_shift: its spectrum (exp(-0.5 * (2 pi k sigma / L) ** 2)) times a
    phase ramp, the phase reduced mod 1 in float64 (as parallel_hierarchical
    does).  The buffer L is the axis plus WRAP_STDS max-spreads of padding,
    so even the widest event's wrapped copy is negligible inside the axis.
  * forces are rendered at audio rate (batch, channels, n_samples), and so
    need --integrator sample_rate, like parallel_hierarchical's.  A force
    event's time profile has unit area (so the narrowest one is exactly
    parallel_hierarchical's strike, and widening an event spreads the same
    total force over more time); its channel profile has peak 1, so its
    amplitude is the force on its centre channel.  The narrowest force
    event (MIN_TIME_SPREAD, 1 sample) is a strike; a wide one is a slow
    push, nearly silent through the 'impulse' excitation but heard through
    the noise/bow envelope (parallel.audio_rate_envelope).
  * mods are rendered at the control rate (batch, nodes, n_frames), where
    parallel.execute_parallel_layer consumes them.  Both profiles have peak
    1, so a mod event's amplitude is its peak value.
  * at init, the events tile time evenly and their channel centres are a
    stratified (latin-hypercube) spread over the channel axis; the force
    events start narrow in time (a few samples) and a channel or so wide,
    the mods start near zero.

There is no sparsity machinery: the number of events is fixed, and the
softplus on the force amplitudes is the only rectification.

Spread positions mean misplaced events need blur-based losses to find their
way: the reconstruction loss is parallel_hierarchical's (--loss, default
'blur', and --blur both: the multiscale blurred mel L1 -- see its module
docstring), used from there, not copied.

The model is parallel_hierarchical's HierarchicalInstrumentAutoencoder (and
through it parallel.py's encoders, hypernetworks, execute_parallel_layer,
reverb), with its tree decoder and modulation raster heads swapped for a
SplatDecoder.  Everything is imported, so it can't drift; the module-level
switches of both are set from this script's CLI.

The `random` monitor drives the estimated instrument with a few random
gaussians, drawn as the self-supervised modes' known forces are (see
SplatRenderer.random_forces), instead of the decoded events, with the
decoded mods.

--mode overfit_direct leaves the encoder, decoder MLP and hypernetworks out,
as parallel.py's does: every event's raw parameters, and the instrument's
(parallel.LayerController's), are optimized directly to fit one clip (see
SplatController).

The self-supervised modes mirror parallel_hierarchical's, but compare the
known and decoded events, forces and mods alike, as point clouds (event_cloud_loss): paired
one-to-one by the Hungarian algorithm, then compared by time centre, channel
centre, spreads and amplitude.  The known events are splats too, at random
continuous positions on both axes, and over a range of widths on both, from
strikes, as narrow as splats get, to slow pushes and bends many frames long
(random_synthetic_splats).

For a channel centre to be recoverable from audio, the channel axis has to
mean something, so the known instruments' nodes are sorted by pitch
(parallel.sort_nodes_by_pitch), and the decoded instrument is held to the
same order: its nodes and routers are compared with the known ones in place
(parallel.node_param_loss), with no matching.

    python parallel_splat.py --mode overfit
    python parallel_splat.py --mode overfit_direct
    python parallel_splat.py --mode train
    python parallel_splat.py --mode self_supervised
    python parallel_splat.py --mode self_supervised_only
"""
import math
from argparse import ArgumentParser, BooleanOptionalAction
from itertools import repeat
from random import randint
from typing import List, Tuple, Union

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import Adam, Optimizer

import conjure
from conjure import (
    SupportedContentType, IdentitySerializer, IdentityDeserializer, loggers, serve_conjure)
from conjure.logger import encode_audio

import parallel as P
import parallel_hierarchical as H
from data.audioiter import AudioIterator
from modules import max_norm
from util import device
from util.overfit import overfit_model


# how many events: force events, and tension-mod and damping-mod events (each)
N_EVENTS = 32
N_MOD_EVENTS = 8
# the decoder MLP's hidden width
SPLAT_WIDTH = 256

# each event's spread (std) along each axis: the min in that axis's units
# (samples for the forces' time axis, frames for the mods', channels/nodes
# for the channel axis), the max as a fraction of the axis
MIN_TIME_SPREAD = 1.0
MIN_MOD_TIME_SPREAD = 1.0
MIN_CHANNEL_SPREAD = 0.5
MAX_TIME_SPREAD = 0.5
MAX_CHANNEL_SPREAD = 0.5
# each fft_shift buffer is its axis plus this many of its max spread, so a
# (wrapped) gaussian's tail inside the axis is at most exp(-WRAP_STDS ** 2 / 2)
WRAP_STDS = 4

# where the spreads start, as sigmoid(.) between min and max (in log space):
# force events a few samples wide and a channel or so wide; mods about a
# frame or two wide and a few nodes wide
INIT_TIME_SPREAD = 0.1
INIT_MOD_TIME_SPREAD = 0.1
INIT_CHANNEL_SPREAD = 0.3
# force events' initial amplitude (the force on their centre channel), about
# parallel_hierarchical's leaves' total force per event at init, spread over
# a few channels
INIT_FORCE = 0.05
# damping mods' initial amplitude, before DAMP_MOD_SCALE.  Not 0, which a
# softplus only reaches where its gradient vanishes
INIT_DAMP_MOD = 0.05

# the self-supervised modes' known forces: the ranges their spreads are drawn
# from, log-uniformly: in samples, from a strike to the mods' longest, and in
# channels, as the mods'.  With unit area, the wider a force the quieter:
# through the noise and bow excitations, a node's level is within ~3 dB of a
# strike's up to a spread of 256 samples, and ~16 dB below it at 8192.
# Through the impulse excitation it's gone (-22 dB) by 16
SYNTHETIC_FORCE_TIME_SPREAD = (MIN_TIME_SPREAD, 16. * H.CONTROL_RATE)
SYNTHETIC_FORCE_CHANNEL_SPREAD = (MIN_CHANNEL_SPREAD, 2.)
# the known mods, for each of tension and damping: how
# many events (at most --n-mod-events), and the ranges their spreads are drawn
# from, log-uniformly: in frames, and in channels.  Amplitudes are drawn as
# the forces' are, from H.SYNTHETIC_EVENT_AMPLITUDE, and tension bends go up
# or down
SYNTHETIC_N_MOD_EVENTS = (4, 8)
SYNTHETIC_MOD_TIME_SPREAD = (MIN_MOD_TIME_SPREAD, 16.)
SYNTHETIC_MOD_CHANNEL_SPREAD = (MIN_CHANNEL_SPREAD, 2.)

# event_cloud_loss: what an event costs for being a whole axis away in time
# or channel, and for each spread being at its max rather than its min,
# relative to its being silent
TIME_WEIGHT = 1.
CHANNEL_WEIGHT = 1.
SPREAD_WEIGHT = 0.1
# the weights on event_cloud_loss, for the forces and for the mods, and on the
# in-place comparison of the nodes' parameters, relative to
# instrument_param_loss.
# Unweighted, their gradients into the (transformer) encoder have norms of
# ~0.01-0.1, ~0.05 and ~30-100 over the first ~80 self_supervised_only steps,
# where the instrument terms' are ~7-17: these put all four on about an equal
# footing
EVENT_WEIGHT = 1000.
MOD_WEIGHT = 300.
NODE_WEIGHT = 0.2

# overfit_direct's learning rate for the splats' raw parameters (the
# instrument's are at parallel.LEARNING_RATE).  They're logits, which have to
# move by whole units to take an event anywhere, and Adam moves each by about
# the learning rate per step.  Over 300 steps on two clips, the loss went from
# ~1.27 and ~1.31 to 1.26 and 1.25 at 1e-4, 1.24 and 1.20 at 1e-3, 0.95 and
# 1.06 at 1e-2, and 0.87 and 1.07 at 3e-2
SPLAT_LEARNING_RATE = 1e-2

COLLECTION = 'parallel_splat'
PORT = 9992
SHARE_HTML_PATH = 'parallel_splat.html'


def axis_length(n: int, max_spread: float) -> int:
    """an fft_shift buffer for an axis of n, with WRAP_STDS max spreads of padding"""
    return n + int(math.ceil(WRAP_STDS * max_spread * n))


def gaussian_spectra(
        centers: torch.Tensor, spreads: torch.Tensor, n: int, length: int, unit_area: bool) -> torch.Tensor:
    """
    centers: (..., events) as fractions of an axis of n, spreads: (...,
    events) stds in samples -> (..., events, length // 2 + 1) the rfft of
    each gaussian on a buffer of `length`, centred at centers * (n - 1).
    With unit_area, each sums to 1; otherwise each peaks at (about) 1.
    """
    s = centers * (n - 1)
    k = torch.arange(length // 2 + 1, device=s.device, dtype=torch.float64)
    # the phase ramp, k * s / length cycles, reduced mod 1 in float64: k * s
    # reaches ~1e10 on the audio-rate axis, far past float32's 24 bits
    cycles = torch.remainder(k * s.double()[..., None] / length, 1.).to(spreads.dtype)
    ramps = torch.polar(torch.ones_like(cycles), -2 * math.pi * cycles)
    sigma = spreads[..., None]
    envelope = torch.exp(-0.5 * (2 * math.pi * k.to(spreads.dtype) / length * sigma) ** 2)
    if not unit_area:
        envelope = envelope * (sigma * math.sqrt(2 * math.pi))
    return ramps * envelope


def gaussian_profiles(
        centers: torch.Tensor, spreads: torch.Tensor, n: int, length: int, unit_area: bool) -> torch.Tensor:
    """gaussian_spectra, rendered: (..., events, n)"""
    return torch.fft.irfft(gaussian_spectra(centers, spreads, n, length, unit_area), n=length, dim=-1)[..., :n]


def render_plane(
        time_centers: torch.Tensor, time_spreads: torch.Tensor,
        channel_weights: torch.Tensor, n: int, length: int, unit_area: bool) -> torch.Tensor:
    """
    time_centers, time_spreads: (batch, events), channel_weights: (batch,
    events, channels), each event's amplitude times its channel profile ->
    (batch, channels, n): the sum of the events' (separable) splats.  Summed
    over events in the frequency domain, so there's one inverse FFT per
    channel rather than per event.
    """
    spectra = gaussian_spectra(time_centers, time_spreads, n, length, unit_area)
    spec = torch.einsum('bec,bek->bck', channel_weights.to(spectra.dtype), spectra)
    return torch.fft.irfft(spec, n=length, dim=-1)[..., :n]


def log_spread(raw: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """raw -> a spread in [lo, hi], sigmoid(raw) of the way between them in log space"""
    return lo * (hi / lo) ** torch.sigmoid(raw)


def logit(p: np.ndarray) -> np.ndarray:
    return np.log(p / (1 - p))


class SplatGroup:
    """
    one group of events' parameters, as the decoder lays them out: the raw
    (pre-squashing) time centre, channel centre, time spread, channel spread
    and amplitude of each event
    """
    N_PARAMS = 5

    @staticmethod
    def init_biases(n_events: int, init_time_spread: float, init_channel_spread: float, amplitude: float) -> np.ndarray:
        """(n_events, N_PARAMS): time tiled, channels stratified (a random permutation of the same tiling)"""
        cells = (np.arange(n_events) + 0.5) / n_events
        return np.stack([
            logit(cells),
            logit(np.random.permutation(cells)),
            np.full(n_events, logit(np.array(init_time_spread))),
            np.full(n_events, logit(np.array(init_channel_spread))),
            np.full(n_events, amplitude),
        ], axis=-1)


class SplatRenderer(nn.Module):
    """
    everything about the splats but where their raw parameters come from:
    how many there are, where they start, how raw parameters are squashed
    into events, and how events are rendered to the audio-rate force plane
    and the control-rate mod planes (see the module docstring).  Subclasses
    supply the raw parameters: SplatDecoder, from a latent, and
    DirectSplats, which are parameters themselves.
    """

    def __init__(
            self,
            n_channels: int,
            n_samples: int,
            n_frames: int,
            n_events: int = N_EVENTS,
            n_mod_events: int = N_MOD_EVENTS):

        super().__init__()
        self.n_channels = n_channels
        self.n_samples = n_samples
        self.n_frames = n_frames
        self.n_events = n_events
        self.n_mod_events = n_mod_events

        self.time_length = axis_length(n_samples, MAX_TIME_SPREAD)
        self.mod_time_length = axis_length(n_frames, MAX_TIME_SPREAD)
        self.channel_length = axis_length(n_channels, MAX_CHANNEL_SPREAD)

        self.groups = [n_events, n_mod_events, n_mod_events]
        self.n_raw = sum(self.groups) * SplatGroup.N_PARAMS

    def init_raw(self) -> torch.Tensor:
        """(n_raw,): the raw parameters every event starts at"""
        return torch.from_numpy(np.concatenate([
            SplatGroup.init_biases(
                self.n_events, INIT_TIME_SPREAD, INIT_CHANNEL_SPREAD,
                amplitude=math.log(math.expm1(INIT_FORCE))),
            SplatGroup.init_biases(self.n_mod_events, INIT_MOD_TIME_SPREAD, INIT_CHANNEL_SPREAD, amplitude=0.),
            SplatGroup.init_biases(
                self.n_mod_events, INIT_MOD_TIME_SPREAD, INIT_CHANNEL_SPREAD,
                amplitude=math.log(math.expm1(INIT_DAMP_MOD))),
        ]).reshape(-1)).float()

    def channel_profiles(self, centers: torch.Tensor, spreads: torch.Tensor) -> torch.Tensor:
        """(batch, events) -> (batch, events, n_channels), each peaking at (about) 1"""
        return gaussian_profiles(centers, spreads, self.n_channels, self.channel_length, unit_area=False)

    def render_forces(
            self, time_centers: torch.Tensor, time_spreads: torch.Tensor,
            channel_weights: torch.Tensor) -> torch.Tensor:
        """-> (batch, n_channels, n_samples) audio-rate forces, each event's time profile of unit area"""
        return render_plane(
            time_centers, time_spreads, channel_weights, self.n_samples, self.time_length, unit_area=True)

    def render_mod(
            self, time_centers: torch.Tensor, time_spreads: torch.Tensor,
            channel_weights: torch.Tensor) -> torch.Tensor:
        """-> (batch, n_channels, n_frames) a control-rate mod, each event's time profile peaking at 1"""
        return render_plane(
            time_centers, time_spreads, channel_weights, self.n_frames, self.mod_time_length, unit_area=False)

    def squash(self, raw: torch.Tensor) -> List[dict]:
        """
        raw: (batch, n_raw) -> the force, tension-mod and damping-mod
        events, each a dict of (batch, events) time_center,
        channel_center, time_spread (in samples or frames), channel_spread
        (in channels), and amplitude (forces and damping: >= 0; mods: before
        scaling)
        """
        batch = raw.shape[0]
        groups = torch.split(raw, [g * SplatGroup.N_PARAMS for g in self.groups], dim=-1)
        time_axes = [
            (MIN_TIME_SPREAD, MAX_TIME_SPREAD * self.n_samples),
            (MIN_MOD_TIME_SPREAD, MAX_TIME_SPREAD * self.n_frames),
            (MIN_MOD_TIME_SPREAD, MAX_TIME_SPREAD * self.n_frames)]
        events = []
        for i, (group, (t_lo, t_hi)) in enumerate(zip(groups, time_axes)):
            tc, cc, ts, cs, amp = group.reshape(batch, -1, SplatGroup.N_PARAMS).unbind(-1)
            events.append(dict(
                time_center=torch.sigmoid(tc),
                channel_center=torch.sigmoid(cc),
                time_spread=log_spread(ts, t_lo, t_hi),
                channel_spread=log_spread(cs, MIN_CHANNEL_SPREAD, MAX_CHANNEL_SPREAD * self.n_channels),
                # only tension bends both ways
                amplitude=amp if i == 1 else F.softplus(amp)))
        return events

    def event_weights(self, ev: dict) -> torch.Tensor:
        """(batch, events, n_channels): each event's amplitude on each channel"""
        return ev['amplitude'][..., None] * self.channel_profiles(ev['channel_center'], ev['channel_spread'])

    def force_plane(self, ev: dict) -> torch.Tensor:
        return self.render_forces(ev['time_center'], ev['time_spread'], self.event_weights(ev))

    def tension_plane(self, ev: dict) -> torch.Tensor:
        return self.render_mod(ev['time_center'], ev['time_spread'], self.event_weights(ev)) * P.TENSION_MOD_SCALE

    def damp_plane(self, ev: dict) -> torch.Tensor:
        # clamped, since a narrow splat rings slightly below 0 around itself,
        # and damping mods must never lengthen a decay
        return torch.relu(
            self.render_mod(ev['time_center'], ev['time_spread'], self.event_weights(ev))) * P.DAMP_MOD_SCALE

    def render_events(self, force_ev: dict, tension_ev: dict, damp_ev: dict) -> dict:
        """
        squash()'s events -> dict(forces (batch, n_channels, n_samples),
        tension_mod and damp_mod (batch, n_channels, n_frames), events
        (force, tension, damp: see squash()), event_forces (batch, n_events,
        n_channels): each force event's force on each channel)
        """
        return dict(
            forces=self.force_plane(force_ev),
            tension_mod=self.tension_plane(tension_ev),
            damp_mod=self.damp_plane(damp_ev),
            events=dict(force=force_ev, tension=tension_ev, damp=damp_ev),
            event_forces=self.event_weights(force_ev))

    def random_forces(self, event_forces: torch.Tensor, n_events: int = None) -> torch.Tensor:
        """
        an audio-rate force plane of n_events random gaussians (random
        H.RANDOM_N_EVENTS when None), placed and shaped as the
        self-supervised modes' known forces are: each as hard as
        event_forces' (batch, events, n_channels) peak, per example, times a
        random factor in H.RANDOM_EVENT_AMPLITUDE
        """
        n_events = n_events or randint(*H.RANDOM_N_EVENTS)
        ev = random_synthetic_splats(
            event_forces.shape[0], n_events, (n_events, n_events),
            SYNTHETIC_FORCE_TIME_SPREAD, SYNTHETIC_FORCE_CHANNEL_SPREAD,
            amplitude_range=H.RANDOM_EVENT_AMPLITUDE)
        ev['amplitude'] = ev['amplitude'] * event_forces.amax(dim=(1, 2))[:, None]
        return self.force_plane(ev)


class SplatDecoder(SplatRenderer):
    """
    the instrument latent -> N_EVENTS force splats and N_MOD_EVENTS tension-
    and damping-mod splats (each), rendered (see the module docstring)
    """

    def __init__(self, latent_dim: int, width: int = SPLAT_WIDTH, **kwargs):
        super().__init__(**kwargs)
        self.net = nn.Sequential(
            nn.Linear(latent_dim, width),
            nn.LeakyReLU(0.2),
            nn.Linear(width, width),
            nn.LeakyReLU(0.2),
            nn.Linear(width, self.n_raw),
        )

        # the outputs start (nearly) at their biases, so the events start
        # where init_raw puts them whatever the latent
        last = self.net[-1]
        with torch.no_grad():
            last.weight.mul_(0.1)
            last.bias.copy_(self.init_raw())

    def events(self, latents: torch.Tensor) -> List[dict]:
        """latents: (batch, latent_dim) -> the events (see squash())"""
        return self.squash(self.net(latents))

    def forward(self, latents: torch.Tensor) -> dict:
        """latents: (batch, latent_dim) -> the rendered events (see render_events())"""
        return self.render_events(*self.events(latents))


class DirectSplats(SplatRenderer):
    """one example's splats, whose raw parameters are optimized directly"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.raw = nn.Parameter(self.init_raw()[None])

    def events(self) -> List[dict]:
        return self.squash(self.raw)

    def forward(self) -> dict:
        return self.render_events(*self.events())


class SplatInstrumentAutoencoder(H.HierarchicalInstrumentAutoencoder):
    """
    parallel_hierarchical.HierarchicalInstrumentAutoencoder, with its tree
    decoder and modulation raster heads replaced by a SplatDecoder (see the
    module docstring).  Built by the parent's constructor (with a one-leaf
    tree, discarded) so the encoder, hypernetworks, reverb and their init
    are exactly its own.
    """

    def __init__(
            self,
            n_samples: int,
            n_nodes: int,
            control_rate: int,
            n_layers: int,
            channels: int,
            filter_size: int,
            base_resonance: float = 0.5,
            tension_dict_seed: int = 0,
            n_events: int = N_EVENTS,
            n_mod_events: int = N_MOD_EVENTS,
            splat_width: int = SPLAT_WIDTH):

        super().__init__(
            n_samples=n_samples, n_nodes=n_nodes, control_rate=control_rate, n_layers=n_layers,
            channels=channels, filter_size=filter_size, base_resonance=base_resonance,
            tension_dict_seed=tension_dict_seed, branching=1, n_levels=1)
        del self.control, self.tension, self.damp
        self.splat = SplatDecoder(
            latent_dim=channels,
            n_channels=n_nodes,
            n_samples=n_samples,
            n_frames=self.n_frames,
            n_events=n_events,
            n_mod_events=n_mod_events,
            width=splat_width)

    @property
    def n_leaves(self) -> int:
        # parallel_hierarchical's name for the number of force events
        return self.splat.n_events

    def estimate_params(self, x: torch.Tensor) -> dict:
        """
        everything synthesize() needs: the decoded force and mod planes (and
        the events behind them), each layer's instrument definition, and the
        reverb settings
        """
        if P.INTEGRATOR != 'sample_rate':
            raise ValueError('the audio-rate event drive needs --integrator sample_rate')
        latents, _features = self.encode(x)
        splat = self.splat(latents)

        excitation_mix, bow_tension = self.compute_excitation(latents)
        params_list = []
        for layer in self.hyper_networks:
            params: P.InstrumentDefinitionTensors = layer.forward(latents)
            params.excitation_mix = excitation_mix
            params.bow_tension = bow_tension
            params.damping = P.compute_damping(params.damping, self.hyper_params.base_resonance)
            params_list.append(params)

        return dict(
            **splat,
            params_list=params_list,
            rooms=torch.relu(self.room_mix.forward(latents)),
            wet_dry=self.wet_dry.forward(latents))

    def random_forward(self, x: torch.Tensor, n_events: int = None) -> torch.Tensor:
        """
        the instrument estimated from x, driven by n_events random
        gaussians (see SplatRenderer.random_forces) instead of its decoded force
        events, with its decoded mods
        """
        est = self.estimate_params(x)
        return self.synthesize(est, forces=self.splat.random_forces(est['event_forces'], n_events))


class SplatController(P.LayerController):
    """
    parallel.LayerController (overfit_direct's model: the instrument's own
    parameters, optimized directly, with no encoder or hypernetworks), with
    its raster forces and mods replaced by DirectSplats, whose parameters
    are optimized directly too.  The parent's forward() drives its layers
    with whatever the materialize_* methods return.
    """

    def __init__(
            self, n_layers: int, n_nodes: int, n_samples: int, control_rate: int,
            n_events: int = N_EVENTS, n_mod_events: int = N_MOD_EVENTS):

        if P.INTEGRATOR != 'sample_rate':
            raise ValueError('the audio-rate event drive needs --integrator sample_rate')
        super().__init__(n_layers=n_layers, n_nodes=n_nodes, n_samples=n_samples, control_rate=control_rate)
        del self.forces, self.damp_mod, self.tension_mod
        # what the parent's forward() passes to materialize_forces by default
        self.forces = None
        self.splat = DirectSplats(
            n_channels=n_nodes,
            n_samples=n_samples,
            n_frames=self.n_frames,
            n_events=n_events,
            n_mod_events=n_mod_events)

    @property
    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def compression_ratio(self) -> float:
        return self.total_params / self.n_samples

    def param_groups(self, splat_lr: float) -> List[dict]:
        """Adam's groups: the splats at splat_lr, everything else at the default learning rate"""
        splats = list(self.splat.parameters())
        ids = {id(p) for p in splats}
        return [
            dict(params=[p for p in self.parameters() if id(p) not in ids]),
            dict(params=splats, lr=splat_lr)]

    def materialize_forces(
            self, forces: torch.Tensor = None, do_upsample: bool = True, n_to_keep: int = None) -> torch.Tensor:
        """the audio-rate force plane: `forces`, as they are, when given (nothing here is sparsified)"""
        return self.splat.force_plane(self.splat.events()[0]) if forces is None else forces

    def materialize_tension_mod(self) -> torch.Tensor:
        return self.splat.tension_plane(self.splat.events()[1])

    def materialize_damping_mod(self) -> torch.Tensor:
        return self.splat.damp_plane(self.splat.events()[2])

    def event_forces(self) -> torch.Tensor:
        """(1, n_events, n_nodes): each force event's (total) force on each channel"""
        return self.splat.event_weights(self.splat.events()[0])

    def peak_force(self) -> float:
        # not the force plane's peak, which falls as an event widens: the
        # force of the strike the web demo's press stands in for
        return self.event_forces().max().item()

    def random_forward(self, sum_output: bool = True, n_events: int = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """driven by random gaussians instead of its own force events, with its own mods"""
        return self.forward(sum_output=sum_output, forces=self.splat.random_forces(self.event_forces(), n_events))


def splat_summary(est: dict) -> str:
    """median/max spreads (time: forces in samples, mods in frames; channels) and peak |amplitude|"""
    def stats(ev: dict) -> str:
        return (
            f'time spread {ev["time_spread"].median().item():.3g} (max {ev["time_spread"].max().item():.3g}), '
            f'channel spread {ev["channel_spread"].median().item():.3g}, '
            f'|amp| max {ev["amplitude"].abs().max().item():.3g}')

    ev = est['events']
    return (
        f'forces: onset std {ev["force"]["time_center"].std(dim=-1).mean().item():.3f}, {stats(ev["force"])}; '
        f'tension: {stats(ev["tension"])}; damp: {stats(ev["damp"])}')


def make_model_kwargs(n_samples: int, n_nodes: int, n_layers: int, args) -> dict:
    """SplatInstrumentAutoencoder's constructor args, as every mode builds it"""
    return dict(
        n_samples=n_samples,
        n_nodes=n_nodes,
        control_rate=H.CONTROL_RATE,
        n_layers=n_layers,
        channels=P.CHANNELS,
        filter_size=P.FILTER_SIZE,
        base_resonance=P.BASE_RESONANCE,
        tension_dict_seed=randint(0, int(1e5)),
        n_events=args.n_events,
        n_mod_events=args.n_mod_events,
        splat_width=args.splat_width)


# the control planes, for the first example.  (conjure looks entries up by
# name prefix, so no name may be a prefix of another's, including
# overfit_model's 'target' and 'recon', and the synthetic modes'
# P.SYNTHETIC_CONTROL_LOGGERS)
CONTROL_LOGGERS = ['forces', 'tensionmod', 'dampmod']


def log_control(model: nn.Module, est: dict, control_loggers: List[conjure.Conjure]):
    forces_logger, tension_logger, damp_logger = control_loggers
    with torch.no_grad():
        forces_logger(H.forces_image(est['forces'][:1].detach(), model.n_frames))
        tension_logger(P.signed_control_image(est['tension_mod'][:1].detach()))
        damp_logger(P.signed_control_image(est['damp_mod'][:1].detach()))


def describe(model: Union[SplatInstrumentAutoencoder, SplatController]) -> str:
    return (
        f'loss {H.LOSS}' + (f' (blur {H.BLUR})' if H.LOSS == 'blur' else '') + '; '
        f'{model.splat.n_events} force splats, {model.splat.n_mod_events} tension and damping splats each; '
        f'excitation {P.FIXED_EXCITATION or "learned"}')


def train_ae(batch_size: int, n_nodes: int, n_samples: int, n_layers: int, args, resume: str = None):
    model_kwargs = make_model_kwargs(n_samples, n_nodes, n_layers, args)
    model = SplatInstrumentAutoencoder(**model_kwargs).to(device)
    print(describe(model))

    stream = AudioIterator(
        batch_size=batch_size,
        n_samples=n_samples,
        samplerate=H.SAMPLERATE,
        normalize=True)

    collection = P.make_collection(COLLECTION)
    recon_audio, orig_audio, random_audio = loggers(
        ['recon', 'orig', 'random'], 'audio/wav', encode_audio, collection)
    control_loggers = P.image_loggers(CONTROL_LOGGERS, collection)

    serve_conjure(
        [orig_audio, recon_audio, random_audio, *control_loggers],
        port=PORT,
        n_workers=1,
        web_components_version=P.WEB_COMPONENTS_VERSION)

    optim = Adam(model.parameters(), lr=P.LEARNING_RATE)
    guard = P.TrainingGuard('train', model, optim, model_kwargs)
    if resume:
        guard.resume(resume)

    for batch in iter(stream):
        optim.zero_grad()
        batch = batch.view(-1, 1, n_samples).to(device)
        orig_audio(batch[0, ...])

        est, recon = model.forward(batch)
        loss, info_loss = H.reconstruction_loss(batch, recon)

        recon_audio(max_norm(recon[0, ...]))
        log_control(model, est, control_loggers)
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
            splat_summary(est),
            guard.format_diagnostics())


def random_synthetic_splats(
        batch_size: int, max_events: int, n_events: Tuple[int, int],
        time_spread: Tuple[float, float], channel_spread: Tuple[float, float], signed: bool = False,
        amplitude_range: Tuple[float, float] = H.SYNTHETIC_EVENT_AMPLITUDE) -> dict:
    """
    known events, as SplatRenderer.squash lays them out: a random number of
    them in the n_events range, but never more than max_events, the number
    the decoder has.  Centres are uniform over both axes, spreads
    log-uniform in their ranges, and amplitudes uniform in amplitude_range,
    of random sign if `signed`.
    """
    lo, hi = n_events
    shape = batch_size, randint(min(lo, max_events), min(hi, max_events))

    def log_uniform(lo: float, hi: float) -> torch.Tensor:
        return lo * (hi / lo) ** torch.rand(shape, device=device)

    amplitude = torch.empty(shape, device=device).uniform_(*amplitude_range)
    if signed:
        amplitude = torch.where(torch.rand(shape, device=device) < 0.5, -amplitude, amplitude)
    return dict(
        time_center=torch.rand(shape, device=device),
        channel_center=torch.rand(shape, device=device),
        time_spread=log_uniform(*time_spread),
        channel_spread=log_uniform(*channel_spread),
        amplitude=amplitude)


# the event groups, in SplatRenderer.squash's order
EVENT_GROUPS = ('force', 'tension', 'damp')


@torch.no_grad()
def make_synthetic_example(model: SplatInstrumentAutoencoder, batch_size: int) -> dict:
    """
    parallel.make_synthetic_example, driven by known force and mod splats, on
    an instrument whose nodes are sorted by pitch
    """
    push = SYNTHETIC_FORCE_TIME_SPREAD, SYNTHETIC_FORCE_CHANNEL_SPREAD
    gesture = SYNTHETIC_MOD_TIME_SPREAD, SYNTHETIC_MOD_CHANNEL_SPREAD
    n_mods = model.splat.n_mod_events
    events = [
        random_synthetic_splats(batch_size, model.splat.n_events, H.SYNTHETIC_N_EVENTS, *push),
        random_synthetic_splats(batch_size, n_mods, SYNTHETIC_N_MOD_EVENTS, *gesture, signed=True),
        random_synthetic_splats(batch_size, n_mods, SYNTHETIC_N_MOD_EVENTS, *gesture)]
    planes = model.splat.render_events(*events)
    example = P.make_synthetic_example(
        model, batch_size, device, known_cs=planes['forces'],
        known_mods=(planes['tension_mod'], planes['damp_mod']), sort_nodes=True)
    # flat, since TrainingGuard's dumps expect a dict of tensors
    return dict(
        **{f'known_{group}_{k}': v for group, ev in zip(EVENT_GROUPS, events) for k, v in ev.items()},
        **example)


def event_cloud_loss(known: dict, est: dict, n_time: int, n_channels: int) -> Tuple[torch.Tensor, dict]:
    """
    known, est: events of one group, as SplatRenderer.squash lays them out,
    with at least as many estimated as known, on a plane of n_time (samples
    or frames, as their time spreads are) x n_channels.  Returns (the loss,
    summed over the batch, {the pairs' median errors, for logging}).

    Every known event is paired with a different estimated one, whichever
    way costs least in total, where a pair costs

        |known amplitude| * (weighted distance in time, channel and spreads)
            + |known amplitude - estimated amplitude|

    and each estimated event left over costs its own |amplitude|, so spare
    events are pushed toward silence.  Distances are scaled by the known
    amplitude, not the estimated one, so an event can't get out of being
    misplaced by going quiet.
    """
    def coords(ev: dict) -> torch.Tensor:
        """(batch, events, 4), each a fraction of its range, times its weight"""
        def spread(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
            return torch.log(x / lo) / math.log(hi / lo)

        return torch.stack([
            TIME_WEIGHT * ev['time_center'],
            CHANNEL_WEIGHT * ev['channel_center'],
            SPREAD_WEIGHT * spread(ev['time_spread'], MIN_TIME_SPREAD, MAX_TIME_SPREAD * n_time),
            SPREAD_WEIGHT * spread(ev['channel_spread'], MIN_CHANNEL_SPREAD, MAX_CHANNEL_SPREAD * n_channels),
        ], dim=-1)

    known_amp, est_amp = known['amplitude'], est['amplitude']
    distance = torch.abs(coords(known)[:, :, None] - coords(est)[:, None]).sum(dim=-1)
    # (batch, known, est)
    cost = known_amp.abs()[..., None] * distance + torch.abs(known_amp[..., None] - est_amp[:, None])
    # pairing an event also saves what it would cost left over
    saving = cost - est_amp.abs()[:, None]
    pairs = P.assign(saving.detach())
    loss = torch.gather(saving, 2, pairs[..., None]).sum() + est_amp.abs().sum()

    with torch.no_grad():
        def error(key: str, scale=lambda x: x) -> torch.Tensor:
            return torch.abs(scale(known[key]) - scale(torch.gather(est[key], 1, pairs))).median()

        stats = dict(
            time=error('time_center'),
            channels=error('channel_center') * (n_channels - 1),
            # in octaves: 1 is twice or half as wide
            time_spread=error('time_spread', torch.log2),
            channel_spread=error('channel_spread', torch.log2),
            amplitude=error('amplitude'))
    return loss, stats


def synthetic_example_loss(
        model: SplatInstrumentAutoencoder, example: dict) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """
    (reconstruction loss, (weighted) parameter-recovery loss, {terms and
    outputs}) for a make_synthetic_example example
    """
    target = example['synthetic_audio']
    est, recon = model.forward(target)
    recon_loss, info_loss = H.reconstruction_loss(P.maybe_max_norm(target), recon)

    n_samples = target.shape[-1]
    clouds, event_stats = {}, {}
    for group, n_time in zip(EVENT_GROUPS, (n_samples, model.n_frames, model.n_frames)):
        est_events = est['events'][group]
        known_events = {k: example[f'known_{group}_{k}'] for k in est_events}
        clouds[group], stats = event_cloud_loss(known_events, est_events, n_time, model.n_nodes)
        stats['time_ms'] = stats.pop('time') * n_samples / H.SAMPLERATE * 1000
        event_stats[group] = stats
    events, mods = clouds['force'], clouds['tension'] + clouds['damp']

    # node for node: what holds the estimated instrument to the known one's
    # order, without which channel centres would point at the wrong nodes
    in_order = torch.arange(model.n_nodes, device=target.device).expand(target.shape[0], -1)
    nodes = P.node_param_loss(example['known_params'], est['params_list'], in_order, in_order)

    instrument = P.instrument_param_loss(
        None, None,
        example['known_tension_mod'], est['tension_mod'],
        example['known_damp_mod'], est['damp_mod'],
        example['known_params'], est['params_list'],
        example['known_rooms'], est['rooms'],
        example['known_wet_dry'], est['wet_dry'],
        # node_param_loss covers these, and they'd resist it
        node_terms=NODE_WEIGHT <= 0)
    param_loss = H.PARAM_WEIGHT * (
        EVENT_WEIGHT * events + MOD_WEIGHT * mods + NODE_WEIGHT * nodes + instrument)
    return recon_loss, param_loss, dict(
        est=est, recon=recon, info_loss=info_loss, event_loss=events, mod_loss=mods, node_loss=nodes,
        instrument_loss=instrument, event_stats=event_stats)


def self_supervised(
        batch_size: int, n_nodes: int, n_samples: int, n_layers: int, args,
        resume: str = None, real_examples: bool = True):
    """parallel_hierarchical.self_supervised, for splats"""
    mode = 'self_supervised' if real_examples else 'self_supervised_only'

    model_kwargs = make_model_kwargs(n_samples, n_nodes, n_layers, args)
    model = SplatInstrumentAutoencoder(**model_kwargs).to(device)
    print(f'{mode}; {describe(model)}; param weight {H.PARAM_WEIGHT:g}')

    collection = P.make_collection(f'{COLLECTION}_{mode}')

    synth_audio, synth_recon_audio = loggers(
        ['synth-orig', 'synth-recon'], 'audio/wav', encode_audio, collection)
    synth_control_loggers = P.image_loggers(P.SYNTHETIC_CONTROL_LOGGERS, collection)
    all_loggers = [synth_audio, synth_recon_audio, *synth_control_loggers]

    if real_examples:
        recon_audio, orig_audio = loggers(['recon', 'orig'], 'audio/wav', encode_audio, collection)
        control_loggers = P.image_loggers(CONTROL_LOGGERS, collection)
        all_loggers = [orig_audio, recon_audio, *control_loggers, *all_loggers]
        batches = iter(AudioIterator(
            batch_size=batch_size,
            n_samples=n_samples,
            samplerate=H.SAMPLERATE,
            normalize=True))
    else:
        batches = repeat(None)

    serve_conjure(
        all_loggers,
        port=PORT,
        n_workers=1,
        web_components_version=P.WEB_COMPONENTS_VERSION)

    optim = Adam(model.parameters(), lr=P.LEARNING_RATE)
    guard = P.TrainingGuard(mode, model, optim, model_kwargs)
    if resume:
        guard.resume(resume)

    for batch in batches:
        optim.zero_grad()
        inputs, losses, report = {}, {}, []

        # each half is backpropagated on its own (the same gradients as
        # their sum, but the first's graph is freed before the second's)
        if real_examples:
            batch = batch.view(-1, 1, n_samples).to(device)
            orig_audio(batch[0, ...])
            est, recon = model.forward(batch)
            real_loss, real_info = H.reconstruction_loss(batch, recon)
            real_loss.backward()

            recon_audio(max_norm(recon[0, ...].detach()))
            log_control(model, est, control_loggers)
            inputs.update(batch=batch, recon=recon.detach())
            losses.update(real=real_loss.detach())
            report += [
                'real_info', real_info.item(),
                'real_norm', P.avg_norm(batch).item(),
                'recon_norm', P.avg_norm(recon.detach()).item(),
                splat_summary(est)]
            del est, recon, real_loss, real_info

        example = make_synthetic_example(model, batch_size)
        synthetic_audio = example['synthetic_audio']
        synth_audio(synthetic_audio[0, ...])

        synth_recon_loss, param_loss, synth = synthetic_example_loss(model, example)
        (synth_recon_loss + param_loss).backward()

        synth_recon = synth['recon'].detach()
        synth_recon_audio(max_norm(synth_recon[0, ...]))
        H.log_synthetic_control(synth_control_loggers, example, synth['est'], model.n_frames)
        inputs.update(synth_recon=synth_recon, **example)
        losses.update(synth_recon=synth_recon_loss.detach(), param=param_loss.detach())
        report += [
            'synth_info', synth['info_loss'].item(),
            'synth_norm', P.avg_norm(synthetic_audio).item(),
            'synth_recon_norm', P.avg_norm(synth_recon).item(),
            'synth', splat_summary(synth['est'])]

        if not guard(inputs, losses):
            continue

        print(
            guard.step,
            *(f'{name} {value.item():.5g}' for name, value in losses.items()),
            f'(unweighted: events {synth["event_loss"].item():.4g}, mods {synth["mod_loss"].item():.4g}, '
            f'nodes {synth["node_loss"].item():.4g}, instrument {synth["instrument_loss"].item():.4g})',
            'event errors:', '; '.join(
                '{} time {time_ms:.4g} ms, channel {channels:.3g}, '
                'spread {time_spread:.3g} x {channel_spread:.3g} oct, amplitude {amplitude:.3g}'.format(
                    group, **{k: v.item() for k, v in stats.items()})
                for group, stats in synth['event_stats'].items()),
            *report,
            guard.format_diagnostics())


def overfit_autoencoder(n_nodes: int, n_samples: int, n_layers: int, args):
    model = SplatInstrumentAutoencoder(
        **make_model_kwargs(n_samples, n_nodes, n_layers, args)).to(device)
    print(describe(model))

    def logger_factory(collection):
        rnd, = conjure.loggers(
            ['random'],
            SupportedContentType.Audio.value,
            encode_audio,
            collection,
            IdentitySerializer(),
            IdentityDeserializer())
        return [*P.image_loggers(CONTROL_LOGGERS, collection), rnd]

    def training_loop_hook(
            iteration: int,
            loggers: List[conjure.Conjure],
            model: SplatInstrumentAutoencoder,
            optim: Optimizer,
            target: torch.Tensor):

        *control_loggers, rnd_logger = loggers
        with torch.no_grad():
            est = model.estimate_params(target)
            log_control(model, est, control_loggers)
            rnd_logger(max_norm(model.random_forward(target)))
            print(splat_summary(est))

    def model_eval(model: SplatInstrumentAutoencoder, _, target: torch.Tensor):
        _est, recon = model.forward(target)
        loss, info_loss = H.reconstruction_loss(target, recon)
        print('info', info_loss.item())
        return recon, loss

    overfit_model(
        n_samples=n_samples,
        model=model,
        loss_func=H.loss_func,
        logger_factory=logger_factory,
        training_loop_hook=training_loop_hook,
        model_eval=model_eval,
        collection=P.make_collection(COLLECTION),
        learning_rate=P.LEARNING_RATE,
        web_components_version=P.WEB_COMPONENTS_VERSION,
        port=PORT)


def overfit_direct(
        n_nodes: int, n_samples: int, n_layers: int, args,
        share_html: bool = False, share_bucket: Union[str, None] = None):
    """
    overfit_autoencoder without the encoder: parallel.overfit_osc's twin, for
    splats.  The instrument's parameters and the splats' are all optimized
    directly (see SplatController), which shows whether a problem lies in the
    parameterization itself or in the networks on top of it.
    """
    model = SplatController(
        n_layers=n_layers,
        n_nodes=n_nodes,
        n_samples=n_samples,
        control_rate=H.CONTROL_RATE,
        n_events=args.n_events,
        n_mod_events=args.n_mod_events).to(device)
    print(f'{describe(model)}; {model.total_params} parameters')

    share_uploader = P.ShareUploader(share_bucket) if share_bucket else None

    def logger_factory(collection):
        rnd, = conjure.loggers(
            ['random'],
            SupportedContentType.Audio.value,
            encode_audio,
            collection,
            IdentitySerializer(),
            IdentityDeserializer())
        return [*P.image_loggers(CONTROL_LOGGERS, collection), rnd]

    def training_loop_hook(
            iteration: int,
            loggers: List[conjure.Conjure],
            model: SplatController,
            optim: Optimizer,
            target: torch.Tensor):

        *control_loggers, rnd_logger = loggers
        with torch.no_grad():
            splat = model.splat()
            log_control(model, splat, control_loggers)
            rnd, _ = model.random_forward()
            rnd_logger(max_norm(rnd))
            mix = model.excitation_mix().reshape(-1).tolist()
            print(
                splat_summary(splat), '; excitation',
                ', '.join(f'{name} {weight:.3f}' for name, weight in zip(P.EXCITATIONS, mix)))

        if iteration > 0 and iteration % P.SHARE_EXPORT_EVERY == 0:
            P.export_share_link(model, iteration, share_uploader, SHARE_HTML_PATH if share_html else None)

    def model_eval(model: SplatController, _, target: torch.Tensor):
        recon, _forces = model.forward()
        loss, info_loss = H.reconstruction_loss(target, recon)
        print('info', info_loss.item())
        return recon, loss

    overfit_model(
        n_samples=n_samples,
        model=model,
        loss_func=H.loss_func,
        logger_factory=logger_factory,
        training_loop_hook=training_loop_hook,
        model_eval=model_eval,
        collection=P.make_collection(f'{COLLECTION}_direct'),
        learning_rate=P.LEARNING_RATE,
        param_groups=model.param_groups(args.splat_lr),
        web_components_version=P.WEB_COMPONENTS_VERSION,
        port=PORT)


if __name__ == '__main__':

    parser = ArgumentParser()
    parser.add_argument(
        '--mode', choices=['train', 'overfit', 'overfit_direct', 'self_supervised', 'self_supervised_only'],
        required=True)

    # the splats
    parser.add_argument('--n-events', type=int, default=N_EVENTS, help='force events')
    parser.add_argument('--n-mod-events', type=int, default=N_MOD_EVENTS, help='tension-mod and damping-mod events (each)')
    parser.add_argument('--splat-width', type=int, default=SPLAT_WIDTH, help="the splat decoder MLP's hidden width")

    # overfit_direct
    parser.add_argument(
        '--splat-lr', type=float, default=SPLAT_LEARNING_RATE,
        help="overfit_direct only: the learning rate of the splats' raw parameters (see SPLAT_LEARNING_RATE)")
    parser.add_argument(
        '--share-html', action='store_true',
        help=f'overfit_direct only: (over)write {SHARE_HTML_PATH} with a clickable share link each time one is exported')
    parser.add_argument(
        '--share-bucket', default=P.SHARE_S3_BUCKET,
        help='overfit_direct only: the public S3 bucket each exported instrument is also uploaded to, '
             "as in parallel.py; '' disables uploads")

    # passed through to parallel_hierarchical's and parallel.py's globals, as in their CLIs
    parser.add_argument(
        '--no-reverb', action='store_true',
        help="drop the reverb's wet branch, keeping only the dry signal at its learned dry gain")
    parser.add_argument(
        '--excitation', choices=P.EXCITATIONS, default=None,
        help='pin the excitation mix to this one excitation (one-hot) instead of learning it')
    parser.add_argument(
        '--loss', choices=['blur', 'multiband', 'pointcloud', 'hybrid', 'texture_stft'], default=H.LOSS,
        help="reconstruction loss: 'blur' (see parallel_hierarchical), or one of parallel.py's")
    parser.add_argument(
        '--blur', choices=['both', 'time', 'freq', 'none'], default=H.BLUR,
        help='--loss blur only: which axes the loss levels blur')
    parser.add_argument(
        '--mass-preserving', action=BooleanOptionalAction, default=H.MASS_PRESERVING,
        help='--loss blur only: rescale each blurred level to the unblurred total')
    parser.add_argument(
        '--mp-dict-path', default=None,
        help='--loss pointcloud/hybrid and --encoder mp only: .npz of dictionaries')
    parser.add_argument(
        '--encoder', choices=['conv', 'unet', 'transformer', 'mp'], default=P.ENCODER_ARCH,
        help='the encoder (see parallel.ENCODER_ARCH)')
    parser.add_argument('--pointcloud-weight', type=float, default=P.POINTCLOUD_WEIGHT)
    parser.add_argument('--texture-weight', type=float, default=P.TEXTURE_WEIGHT)
    parser.add_argument('--param-weight', type=float, default=H.PARAM_WEIGHT)
    parser.add_argument(
        '--event-weight', type=float, default=EVENT_WEIGHT,
        help='self-supervised modes: weight, within the parameter loss, of the matched force events')
    parser.add_argument('--mod-weight', type=float, default=MOD_WEIGHT, help='--event-weight, for the mods')
    parser.add_argument(
        '--spread-weight', type=float, default=SPREAD_WEIGHT,
        help='self-supervised modes: weight, within the event losses (forces and mods), of the errors in '
             "events' widths (see SPREAD_WEIGHT)")
    parser.add_argument(
        '--node-weight', type=float, default=NODE_WEIGHT,
        help="--event-weight, for the nodes' parameters and routers, in pitch order")
    parser.add_argument('--level-weight', type=float, default=P.LEVEL_WEIGHT)
    parser.add_argument('--relation-weight', type=float, default=P.RELATION_WEIGHT)
    parser.add_argument('--relation-pairs', choices=['local', 'random', 'all'], default=P.RELATION_PAIRS)
    parser.add_argument('--relation-k', type=int, default=P.RELATION_K)
    parser.add_argument(
        '--resume', default=None,
        help='every mode but overfit and overfit_direct: a checkpoint .pt (see parallel.TrainingGuard) to restore from')

    args = parser.parse_args()

    if args.n_events < 1 or args.n_mod_events < 1:
        parser.error('--n-events and --n-mod-events must be >= 1')
    if args.loss in ('pointcloud', 'hybrid') and args.mp_dict_path is None:
        parser.error(f'--loss {args.loss} requires --mp-dict-path')
    if args.encoder == 'mp' and args.mp_dict_path is None:
        parser.error('--encoder mp requires --mp-dict-path')

    H.LOSS = args.loss
    H.BLUR = args.blur
    H.MASS_PRESERVING = args.mass_preserving
    H.PARAM_WEIGHT = args.param_weight
    EVENT_WEIGHT = args.event_weight
    MOD_WEIGHT = args.mod_weight
    SPREAD_WEIGHT = args.spread_weight
    NODE_WEIGHT = args.node_weight
    if args.loss != 'blur':
        P.LOSS = args.loss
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
    # the audio-rate force splats only work with the per-sample integrator
    P.INTEGRATOR = 'sample_rate'
    P.CHECKPOINT_ROOT = f'checkpoints/{COLLECTION}'
    P.NAN_DUMP_ROOT = f'nan_dumps/{COLLECTION}'

    if args.mode == 'train':
        train_ae(
            batch_size=2, n_nodes=P.N_NODES, n_samples=H.N_SAMPLES, n_layers=H.N_LAYERS,
            args=args, resume=args.resume)
    elif args.mode in ('self_supervised', 'self_supervised_only'):
        real_examples = args.mode == 'self_supervised'
        self_supervised(
            batch_size=2 if real_examples else 1,
            n_nodes=P.N_NODES, n_samples=H.N_SAMPLES, n_layers=H.N_LAYERS,
            args=args, resume=args.resume, real_examples=real_examples)
    elif args.mode == 'overfit':
        overfit_autoencoder(n_nodes=P.N_NODES, n_samples=H.N_SAMPLES, n_layers=H.N_LAYERS, args=args)
    elif args.mode == 'overfit_direct':
        overfit_direct(
            n_nodes=P.N_NODES, n_samples=H.N_SAMPLES, n_layers=H.N_LAYERS, args=args,
            share_html=args.share_html, share_bucket=args.share_bucket or None)
