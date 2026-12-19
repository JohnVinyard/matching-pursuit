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
                         mods: linear (signed), times parallel.py's
                         TENSION_MOD_SCALE / DAMP_MOD_SCALE, as its raster
                         heads are scaled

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
strikes instead of the decoded events (parallel_hierarchical's), rendered
by this script's renderer, with the decoded mods.

The self-supervised modes mirror parallel_hierarchical's: known random
strikes (one channel each, MIN_TIME_SPREAD wide) are compared with the
decoded force events by parallel_hierarchical.event_loss (each event's
total force at its time centre: spread in time isn't compared), and the
decoded mods are compared with parallel.py's known (raster) mods by
parallel.instrument_param_loss, which compares node-summed time series, so
it doesn't need them to be splats.

    python parallel_splat.py --mode overfit
    python parallel_splat.py --mode train
    python parallel_splat.py --mode self_supervised
    python parallel_splat.py --mode self_supervised_only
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

COLLECTION = 'parallel_splat'
PORT = 9992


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


class SplatDecoder(nn.Module):
    """
    the instrument latent -> N_EVENTS force splats and N_MOD_EVENTS tension-
    and damping-mod splats (each), rendered to the audio-rate force plane
    and the control-rate mod planes (see the module docstring)
    """

    def __init__(
            self,
            latent_dim: int,
            n_channels: int,
            n_samples: int,
            n_frames: int,
            n_events: int = N_EVENTS,
            n_mod_events: int = N_MOD_EVENTS,
            width: int = SPLAT_WIDTH):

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
        n_out = sum(self.groups) * SplatGroup.N_PARAMS
        self.net = nn.Sequential(
            nn.Linear(latent_dim, width),
            nn.LeakyReLU(0.2),
            nn.Linear(width, width),
            nn.LeakyReLU(0.2),
            nn.Linear(width, n_out),
        )

        # the outputs start (nearly) at their biases, so the events start
        # where init_biases puts them whatever the latent
        biases = np.concatenate([
            SplatGroup.init_biases(
                n_events, INIT_TIME_SPREAD, INIT_CHANNEL_SPREAD,
                amplitude=math.log(math.expm1(INIT_FORCE))),
            SplatGroup.init_biases(n_mod_events, INIT_MOD_TIME_SPREAD, INIT_CHANNEL_SPREAD, amplitude=0.),
            SplatGroup.init_biases(n_mod_events, INIT_MOD_TIME_SPREAD, INIT_CHANNEL_SPREAD, amplitude=0.),
        ]).reshape(-1)
        last = self.net[-1]
        with torch.no_grad():
            last.weight.mul_(0.1)
            last.bias.copy_(torch.from_numpy(biases).float())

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

    def events(self, latents: torch.Tensor) -> List[dict]:
        """
        latents: (batch, latent_dim) -> the force, tension-mod and
        damping-mod events, each a dict of (batch, events) time_center,
        channel_center, time_spread (in samples or frames), channel_spread
        (in channels), and amplitude (forces: >= 0, mods: before scaling)
        """
        batch = latents.shape[0]
        out = self.net(latents)
        groups = torch.split(out, [g * SplatGroup.N_PARAMS for g in self.groups], dim=-1)
        time_axes = [
            (MIN_TIME_SPREAD, MAX_TIME_SPREAD * self.n_samples),
            (MIN_MOD_TIME_SPREAD, MAX_TIME_SPREAD * self.n_frames),
            (MIN_MOD_TIME_SPREAD, MAX_TIME_SPREAD * self.n_frames)]
        events = []
        for i, (raw, (t_lo, t_hi)) in enumerate(zip(groups, time_axes)):
            tc, cc, ts, cs, amp = raw.reshape(batch, -1, SplatGroup.N_PARAMS).unbind(-1)
            events.append(dict(
                time_center=torch.sigmoid(tc),
                channel_center=torch.sigmoid(cc),
                time_spread=log_spread(ts, t_lo, t_hi),
                channel_spread=log_spread(cs, MIN_CHANNEL_SPREAD, MAX_CHANNEL_SPREAD * self.n_channels),
                amplitude=F.softplus(amp) if i == 0 else amp))
        return events

    def forward(self, latents: torch.Tensor) -> dict:
        """
        latents: (batch, latent_dim) -> dict(forces (batch, n_channels,
        n_samples), tension_mod and damp_mod (batch, n_channels, n_frames),
        events (force, tension, damp: see events()), event_forces (batch,
        n_events, n_channels): each force event's force on each channel)
        """
        force_ev, tension_ev, damp_ev = self.events(latents)

        def weights(ev: dict) -> torch.Tensor:
            return ev['amplitude'][..., None] * self.channel_profiles(ev['channel_center'], ev['channel_spread'])

        event_forces = weights(force_ev)
        forces = self.render_forces(force_ev['time_center'], force_ev['time_spread'], event_forces)
        tension_mod = self.render_mod(
            tension_ev['time_center'], tension_ev['time_spread'], weights(tension_ev)) * P.TENSION_MOD_SCALE
        damp_mod = self.render_mod(
            damp_ev['time_center'], damp_ev['time_spread'], weights(damp_ev)) * P.DAMP_MOD_SCALE
        return dict(
            forces=forces, tension_mod=tension_mod, damp_mod=damp_mod,
            events=dict(force=force_ev, tension=tension_ev, damp=damp_ev),
            event_forces=event_forces)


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
        the instrument estimated from x, driven by n_events random strikes
        (random H.RANDOM_N_EVENTS when None) instead of its decoded force
        events, with its decoded mods: each at a random position, on one
        random channel, as hard as the decoded events' peak force (per
        example) times a random factor in H.RANDOM_EVENT_AMPLITUDE
        """
        est = self.estimate_params(x)
        batch = x.shape[0]
        n_events = n_events or randint(*H.RANDOM_N_EVENTS)

        scale = est['event_forces'].reshape(batch, -1).amax(dim=-1)            # (batch,)
        positions = torch.rand(batch, n_events, device=x.device)
        nodes = torch.randint(0, self.n_nodes, (batch, n_events), device=x.device)
        amps = F.one_hot(nodes, self.n_nodes).to(scale.dtype) \
            * torch.empty(batch, n_events, 1, device=x.device).uniform_(*H.RANDOM_EVENT_AMPLITUDE) \
            * scale[:, None, None]
        return self.synthesize(est, forces=self.render_strikes(positions, amps))

    def render_strikes(self, positions: torch.Tensor, amps: torch.Tensor) -> torch.Tensor:
        """positions: (batch, events), amps: (batch, events, n_nodes) -> the narrowest force events there"""
        return self.splat.render_forces(positions, torch.full_like(positions, MIN_TIME_SPREAD), amps)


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


def log_control(model: SplatInstrumentAutoencoder, est: dict, control_loggers: List[conjure.Conjure]):
    forces_logger, tension_logger, damp_logger = control_loggers
    with torch.no_grad():
        forces_logger(H.forces_image(est['forces'][:1].detach(), model.n_frames))
        tension_logger(P.signed_control_image(est['tension_mod'][:1].detach()))
        damp_logger(P.signed_control_image(est['damp_mod'][:1].detach()))


def describe(model: SplatInstrumentAutoencoder) -> str:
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


@torch.no_grad()
def make_synthetic_example(model: SplatInstrumentAutoencoder, batch_size: int) -> dict:
    """
    parallel.make_synthetic_example, driven by known strikes (as
    parallel_hierarchical's are: one random channel each, at a random
    position), rendered as the narrowest force splats.  The known mods are
    parallel.py's own (rasters).
    """
    positions, amps = H.random_synthetic_events(batch_size, model.n_nodes, model.n_leaves, device)
    example = P.make_synthetic_example(
        model, batch_size, device, known_cs=model.render_strikes(positions, amps))
    return dict(known_positions=positions, known_event_forces=amps, **example)


def synthetic_example_loss(
        model: SplatInstrumentAutoencoder, example: dict) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """
    (reconstruction loss, (weighted) parameter-recovery loss, {terms and
    outputs}) for a make_synthetic_example example
    """
    target = example['synthetic_audio']
    est, recon = model.forward(target)
    recon_loss, info_loss = H.reconstruction_loss(P.maybe_max_norm(target), recon)

    events = H.event_loss(
        example['known_positions'], example['known_event_forces'],
        est['events']['force']['time_center'], est['event_forces'])
    instrument = P.instrument_param_loss(
        None, None,
        example['known_tension_mod'], est['tension_mod'],
        example['known_damp_mod'], est['damp_mod'],
        example['known_params'], est['params_list'],
        example['known_rooms'], est['rooms'],
        example['known_wet_dry'], est['wet_dry'])
    param_loss = H.PARAM_WEIGHT * (H.EVENT_WEIGHT * events + instrument)
    return recon_loss, param_loss, dict(
        est=est, recon=recon, info_loss=info_loss, event_loss=events, instrument_loss=instrument)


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
            f'(unweighted: events {synth["event_loss"].item():.4g}, '
            f'instrument {synth["instrument_loss"].item():.4g})',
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


if __name__ == '__main__':

    parser = ArgumentParser()
    parser.add_argument(
        '--mode', choices=['train', 'overfit', 'self_supervised', 'self_supervised_only'], required=True)

    # the splats
    parser.add_argument('--n-events', type=int, default=N_EVENTS, help='force events')
    parser.add_argument('--n-mod-events', type=int, default=N_MOD_EVENTS, help='tension-mod and damping-mod events (each)')
    parser.add_argument('--splat-width', type=int, default=SPLAT_WIDTH, help="the splat decoder MLP's hidden width")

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
    parser.add_argument('--event-weight', type=float, default=H.EVENT_WEIGHT)
    parser.add_argument('--level-weight', type=float, default=P.LEVEL_WEIGHT)
    parser.add_argument('--relation-weight', type=float, default=P.RELATION_WEIGHT)
    parser.add_argument('--relation-pairs', choices=['local', 'random', 'all'], default=P.RELATION_PAIRS)
    parser.add_argument('--relation-k', type=int, default=P.RELATION_K)
    parser.add_argument(
        '--resume', default=None,
        help='every mode but overfit: a checkpoint .pt (see parallel.TrainingGuard) to restore from')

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
    H.EVENT_WEIGHT = args.event_weight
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
