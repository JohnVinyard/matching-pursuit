"""
Iterative refinement of a physical-model instrument toward a target: a hybrid
of `jax_refine.py`, which starts from a set of random events and repeatedly
nudges *all* of them toward the target, and `parallel.py`'s instrument, a
stack of layers of damped harmonic oscillators (nodes) with routing, filters,
FM between layers and reverb.

Here the "events" are the instrument's own parameters.  There is no encoder
and no hypernetwork: the state *is* the full set of parameters
`synthesize_known_signal` renders, drawn at the start from the same fixed
distributions the self-supervised modes' synthetic instruments use (see
`parallel.SYNTHETIC_*_RANGE`).  At every step a transformer sees the target,
the current rendering, and the residual (target - rendering), along with the
parameters, and outputs a delta for every parameter but the overall level.

State, all of it kept unconstrained, so a delta is just added and a zero
delta is exactly the identity (see BOUNDS for the clamps that keep it
finite):

    per layer, per node:
        mass, tension, gain     log10
        damping                 compute_damping's raw input
        taps                    compute_filters' taps
        fmix                    the (dry, filtered) mix
        frouter, trouter        the force and tension (FM) routers, node x node
    per layer:
        ogain                   log10 output gain
    per instrument:
        excitation              logits over parallel.EXCITATIONS
        bow                     log10 bow tension
        rooms                   room weights (through ste_relu)
        wetdry                  the (dry, wet) mix
        level                   log10 of an overall gain.  Not refined, but
                                solved for: after every step it's set so the
                                rendering is as loud as the target (see
                                match_level)
    performance, per node, per control frame:
        forces                  through ste_relu, then sparsify: only the
                                --n-to-keep largest per example are played.
                                What's stored stays dense, so events can
                                still move from one step to the next
        tmod                    tension modulation, in units of
                                TENSION_MOD_SCALE
        dmod                    damping modulation, through ste_relu, in
                                units of DAMP_MOD_SCALE, which is negative:
                                it can only make decays faster

One step:

    1. The current state's rendering and the residual are taken as given
       (from the previous step), and the target's, rendering's and
       residual's spectrograms are computed at the control rate (one frame
       per control frame).
    2. A transformer sees one token per frame (the three log spectrograms,
       relative to the target's level), one per control channel (its forces,
       tension and damping modulation over time), one per node (its scalars,
       filter taps, filter mix and incoming router weights), one per layer
       (its output gain) and one for the instrument (excitation, bow, rooms,
       wet/dry, level).  Attention is unmasked; frames, channels, nodes and
       layers have learned position embeddings.
    3. Heads give the deltas: per-node, per-layer and instrument-wide ones
       from their own tokens; the routers' from bilinear products of the
       tokens on either end of each connection (control channel -> node for
       forces, previous layer's node -> node for FM); and the control
       signals' from bilinear products of channel tokens with frame tokens.
       Every head's last layer starts at zero, so the untrained model is the
       identity.
    4. The new state is rendered, and its level set so the rendering's total
       STFT magnitude is the target's.

Loss: after each step, parallel.py's `patch_stft` loss between the target
and the new, level-matched rendering, backpropagated through the matching:
the STFT L1 (`dense_loss`) plus --patch-weight times the mel patch loss, which
compares local spectral shape.  Without it, the easiest way to a lower loss is to go silent, which
beats any audible but wrong guess; with it, playing quieter changes nothing.
As in jax_refine, steps are trained greedily: the state isn't differentiated through from one step to the next, so each step is
rewarded only for how close it gets from where it started.  Each batch
starts from a fresh random instrument, runs a random number (0 to
--max-warmup) of steps without gradients, so later states are trained too,
then --grad-steps steps with.  Only the refiner is trained: the synth has no
parameters of its own.

In --mode self_supervised_only, the targets are themselves rendered from
random states, so what each step should arrive at is known, and it's also
rewarded for getting the state there: parallel.py's losses between known and
estimated parameters and control signals (instrument_param_loss,
control_gram_loss and matched_param_loss, which find which node and control
channel is which), times --param-weight.  The noise excitation is the same in
every rendering, so the right state reproduces its target exactly.

Monitored with conjure: the target ('orig') and the rendering after the last
training step ('recon'); and, every --eval-every iterations, a fresh random
start ('noise') refined for --eval-steps steps ('refined'), its residual
('residual') and forces ('forces'), with the relative STFT error along the
way printed, to see whether it keeps improving and settles.  All audio is
peak-normalized for logging, so it's audible whatever its level; the printed
STFT norms are what show a silent guess (see norm_report).  With known
states, so are the parameter losses, and the refined and known control
signals are logged ('known-forces', 'est-forces', etc.).
"""
import math
from argparse import ArgumentParser
from random import randint
from typing import Dict, List, Tuple

import numpy as np
import torch
from conjure import SqliteCollection, loggers, serve_conjure
from conjure.logger import encode_audio
from torch import nn
from torch.nn import functional as F
from torch.optim import Adam

import parallel
from config.dotenv import Config
from data.audioiter import AudioIterator
from modules import max_norm, sparsify
from modules.reverb import NeuralReverb
from parallel import (
    BASE_RESONANCE, DAMP_MOD_SCALE, EXCITATIONS, FILTER_SIZE, MASS_COEFF, N_FILTER_TAPS,
    SYNTHETIC_DAMPING_RANGE, SYNTHETIC_EXCITATION_LOGIT_RANGE, SYNTHETIC_FILTERS_MIX_RANGE,
    SYNTHETIC_LOG10_GAIN_RANGE, SYNTHETIC_LOG10_MASS_RANGE, SYNTHETIC_LOG10_OUTPUT_GAIN_RANGE,
    SYNTHETIC_LOG10_ROUTER_SPREAD_RANGE, SYNTHETIC_ROOM_EXPONENT, SYNTHETIC_WET_DRY_RANGE,
    TENSION_EXPONENT_RANGE, TENSION_MOD_SCALE,
    HyperParameters, InstrumentDefinitionTensors,
    compute_damping, compute_filters, compute_mass, compute_tension, control_image, dense_loss,
    image_loggers, patch_loss, random_synthetic_control_signals, resolve_excitation_mix,
    soft_ceiling, ste_relu, stft, synthesize_known_signal, synthetic_dt, tension_ceiling,
)
from util import device

SAMPLERATE = 22050
CONTROL_RATE = 512

# the rectifier on forces and rooms: relu forward, leaky backward, as
# parallel's control head (see parallel.STE_RELU_SLOPE)
STE_SLOPE = 0.05

# clamps on the stored (raw) state, applied after every step, so no step can
# push the synth into overflow (10 ** a large mass or gain, say) or leave the
# network inputs it can't make sense of.  Values outside a clamp get no
# gradient, but the network still sees where they are.  Tension and the bow
# also go through soft_ceiling when rendered, so their upper bounds here only
# keep them from wandering far past it.
BOUNDS = dict(
    mass=(-4., 2.),
    tension=(2., 12.),
    damping=(-10., 10.),
    gain=(-3., 3.),
    taps=(-4., 4.),
    fmix=(-4., 4.),
    frouter=(-2., 2.),
    trouter=(-2., 2.),
    ogain=(-3., 2.),
    excitation=(-10., 10.),
    bow=(2., 12.),
    rooms=(-1., 4.),
    wetdry=(-4., 4.),
    level=(-6., 6.),
    forces=(-1., 4.),
    # +- ~10 semitones, and a one-frame mute, whatever the node's decay;
    # random_state draws both from 0.1 to 1
    tmod=(-5., 5.),
    dmod=(-1., 4.),
)

# centers subtracted from log10 tension / bow tension before they're fed to
# the network, so they're O(1) like everything else
TENSION_CENTER = sum(TENSION_EXPONENT_RANGE) / 2

# the synth's 'noise' excitation draws fresh noise on every call; every
# rendering draws it from this seed instead, so a state that doesn't change
# doesn't change its sound either (and a zero delta is exactly the identity)
NOISE_SEED = 1234

# self_supervised_only: the default weight on the parameter losses, relative to
# the reconstruction loss.  Unweighted, their gradients into the transformer's
# blocks have a norm of ~30-70 together, vs. the reconstruction's ~0.6-1.4e6
# (measured 11 and 36 steps in), so this leaves them ~2-9x smaller than it
PARAM_WEIGHT = 5000.

State = Dict[str, torch.Tensor]


def stft_norm(x: torch.Tensor) -> torch.Tensor:
    """(batch, 1, n_samples) -> (batch,): the total STFT magnitude, as dense_loss measures it"""
    return stft(x, 2048, 256, pad=False).flatten(1).sum(-1)


def detach_state(state: State) -> State:
    return {k: v.detach() for k, v in state.items()}


def clamp_state(state: State) -> State:
    return {k: v.clamp(*BOUNDS[k]) for k, v in state.items()}


# ---------------------------------------------------------------------------
# the transformer

class Block(nn.Module):
    """Pre-norm, unmasked attention with QK-norm, then an MLP."""

    def __init__(self, dim: int, n_heads: int, n_layers: int):
        super().__init__()
        self.n_heads = n_heads
        head_dim = dim // n_heads
        self.norm1 = nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.q_norm = nn.RMSNorm(head_dim)
        self.k_norm = nn.RMSNorm(head_dim)
        self.out = nn.Linear(dim, dim)
        self.norm2 = nn.RMSNorm(dim)
        self.up = nn.Linear(dim, 4 * dim)
        self.down = nn.Linear(4 * dim, dim)

        residual_std = dim ** -0.5 / math.sqrt(2 * n_layers)
        nn.init.normal_(self.out.weight, std=residual_std)
        nn.init.zeros_(self.out.bias)
        nn.init.normal_(self.down.weight, std=residual_std / 2)
        nn.init.zeros_(self.down.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, length, dim)"""
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.n_heads, d // self.n_heads).unbind(2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v.transpose(1, 2))
        x = x + self.out(attended.transpose(1, 2).reshape(b, n, d))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class Head(nn.Module):
    """A small MLP; with zero_out, its output layer starts at zero (so: zero deltas)."""

    def __init__(self, dim: int, n_out: int, zero_out: bool = True):
        super().__init__()
        self.norm = nn.RMSNorm(dim)
        self.hidden = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, n_out)
        nn.init.zeros_(self.out.bias)
        if zero_out:
            nn.init.zeros_(self.out.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.out(F.gelu(self.hidden(self.norm(h))))


class Bilinear(nn.Module):
    """
    out[..., i, j] = <src(a_i), dst(b_j)> / sqrt(rank), for n_out such
    products at once.  dst starts at zero, so the output does too (and src
    still gets gradient once dst has moved).
    """

    def __init__(self, dim: int, rank: int, n_out: int = 1):
        super().__init__()
        self.rank = rank
        self.n_out = n_out
        self.src = Head(dim, rank * n_out, zero_out=False)
        self.dst = Head(dim, rank * n_out, zero_out=True)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """a: (batch, n_a, dim), b: (batch, n_b, dim) -> (batch, n_out, n_a, n_b)"""
        sa = self.src(a).unflatten(-1, (self.n_out, self.rank))
        sb = self.dst(b).unflatten(-1, (self.n_out, self.rank))
        return torch.einsum('bikr,bjkr->bkij', sa, sb) / math.sqrt(self.rank)


# ---------------------------------------------------------------------------
# the refiner

class InstrumentRefiner(nn.Module):

    def __init__(
            self,
            n_samples: int,
            n_nodes: int,
            n_layers: int,
            dim: int,
            depth: int,
            n_heads: int,
            rank: int,
            window: int,
            n_to_keep: int = parallel.N_TO_KEEP):
        super().__init__()
        self.n_samples = n_samples
        self.n_to_keep = n_to_keep
        self.n_nodes = n_nodes
        self.n_layers = n_layers
        self.n_frames = n_samples // CONTROL_RATE
        self.n_taps = N_FILTER_TAPS
        self.window = window
        self.dt = synthetic_dt(n_samples)

        self.hyper = HyperParameters(
            n_samples=n_samples, n_frames=self.n_frames, base_resonance=BASE_RESONANCE, mass_coeff=MASS_COEFF)

        # the same rooms the parallel models use; fixed
        self.verb = NeuralReverb.from_directory(
            Config.impulse_response_path(), samplerate=SAMPLERATE, n_samples=n_samples)
        for p in self.verb.parameters():
            p.requires_grad_(False)
        self.n_rooms = self.verb.n_rooms

        n_coeffs = window // 2 + 1
        N, L, F_ = n_nodes, n_layers, self.n_frames

        # inputs
        # target, rendering and residual log spectrograms
        self.frame_in = nn.Linear(3 * n_coeffs, dim)
        # forces, tmod, dmod over time
        self.channel_in = nn.Linear(3 * F_, dim)
        # mass, tension, damping, gain, taps, fmix, incoming frouter and trouter
        self.node_in = nn.Linear(4 + self.n_taps + 2 + 2 * N, dim)
        # ogain
        self.layer_in = nn.Linear(1, dim)
        # excitation, bow, rooms, wetdry, level
        self.global_in = nn.Linear(len(EXCITATIONS) + 1 + self.n_rooms + 2 + 1, dim)

        self.frame_pos = nn.Parameter(0.02 * torch.randn(F_, dim))
        self.channel_pos = nn.Parameter(0.02 * torch.randn(N, dim))
        self.node_pos = nn.Parameter(0.02 * torch.randn(L, N, dim))
        self.layer_pos = nn.Parameter(0.02 * torch.randn(L, dim))
        self.global_pos = nn.Parameter(0.02 * torch.randn(dim))

        self.blocks = nn.ModuleList([Block(dim, n_heads, depth) for _ in range(depth)])

        # outputs
        self.to_node = Head(dim, 4 + self.n_taps + 2)
        self.to_layer = Head(dim, 1)
        # excitation, bow, rooms, wetdry (the level is solved for)
        self.to_global = Head(dim, len(EXCITATIONS) + 1 + self.n_rooms + 2)
        self.to_frouter = Bilinear(dim, rank)
        self.to_trouter = Bilinear(dim, rank)
        self.to_control = Bilinear(dim, rank, n_out=3)

    # --- the state ---------------------------------------------------------

    @torch.no_grad()
    def random_state(self, batch_size: int) -> Tuple[State, torch.Tensor]:
        """
        A random instrument and performance, as random_synthetic_instrument
        and random_synthetic_control_signals draw them, but kept raw, with
        `level` set so its rendering peaks at 1.  Returns (state, rendering).
        """
        B, N, L = batch_size, self.n_nodes, self.n_layers

        def uniform(lo_hi, *shape):
            return torch.empty(B, *shape, device=device).uniform_(*lo_hi)

        def per_node(lo_hi):
            """(B, L, N), uniform within a random sub-range of lo_hi per layer"""
            start, end = uniform(lo_hi, L, 1), uniform(lo_hi, L, 1)
            return start + (end - start) * uniform((0., 1.), L, N)

        eye = torch.eye(N, device=device)

        def router():
            spread = 10 ** uniform(SYNTHETIC_LOG10_ROUTER_SPREAD_RANGE, L, 1, 1)
            return eye + spread * uniform((-1., 1.), L, N, N)

        cs, tension_mod, damp_mod = random_synthetic_control_signals(B, N, self.n_frames, device)

        state = dict(
            mass=per_node(SYNTHETIC_LOG10_MASS_RANGE),
            tension=per_node(TENSION_EXPONENT_RANGE),
            damping=per_node(SYNTHETIC_DAMPING_RANGE),
            gain=per_node(SYNTHETIC_LOG10_GAIN_RANGE),
            taps=uniform((-1., 1.), L, N, self.n_taps),
            fmix=uniform(SYNTHETIC_FILTERS_MIX_RANGE, L, N, 2),
            frouter=router(),
            trouter=router(),
            ogain=uniform(SYNTHETIC_LOG10_OUTPUT_GAIN_RANGE, L),
            excitation=uniform(SYNTHETIC_EXCITATION_LOGIT_RANGE, len(EXCITATIONS)),
            bow=uniform(TENSION_EXPONENT_RANGE),
            rooms=uniform((0., 1.), self.n_rooms) ** SYNTHETIC_ROOM_EXPONENT,
            wetdry=uniform(SYNTHETIC_WET_DRY_RANGE, 2),
            level=torch.zeros(B, device=device),
            forces=cs,
            tmod=tension_mod / TENSION_MOD_SCALE,
            dmod=damp_mod / DAMP_MOD_SCALE,
        )
        state = clamp_state(state)

        audio = self.render(state)
        peak = audio.abs().amax(dim=(1, 2))
        state['level'] = (-torch.log10(peak + 1e-8)).clamp(*BOUNDS['level'])
        return state, self.render(state)

    def render(self, state: State) -> torch.Tensor:
        """state -> (batch, 1, n_samples), through parallel's synth, with fixed noise (see NOISE_SEED)"""
        dev = state['level'].device
        with torch.random.fork_rng(devices=[dev] if dev.type == 'cuda' else []):
            torch.manual_seed(NOISE_SEED)
            return self._render(state)

    def instrument(self, state: State) -> List[InstrumentDefinitionTensors]:
        """the state's instrument, one InstrumentDefinitionTensors per layer, as parallel's synth takes it"""
        excitation_mix = resolve_excitation_mix(torch.softmax(state['excitation'], dim=-1))[:, None, :]
        bow_tension = compute_tension(
            soft_ceiling(state['bow'], tension_ceiling(self.dt, nyquist_fraction=1.)))[:, None, None]
        node_ceiling = tension_ceiling(self.dt)

        params = []
        for l in range(self.n_layers):
            params.append(InstrumentDefinitionTensors(
                mass=compute_mass(10 ** state['mass'][:, l, :, None]),
                tension=compute_tension(soft_ceiling(state['tension'][:, l, :, None], node_ceiling)),
                filters=compute_filters(state['taps'][:, l], FILTER_SIZE),
                filters_mix=state['fmix'][:, l],
                force_router=state['frouter'][:, l],
                tension_router=state['trouter'][:, l],
                damping=compute_damping(state['damping'][:, l, :, None], BASE_RESONANCE),
                gains=10 ** state['gain'][:, l],
                output_gain=10 ** state['ogain'][:, l, None],
                excitation_mix=excitation_mix,
                bow_tension=bow_tension))
        return params

    def forces(self, state: State) -> torch.Tensor:
        """the forces as they're played: rectified, and all but the n_to_keep largest of each example zeroed"""
        forces = ste_relu(state['forces'], STE_SLOPE)
        if 0 < self.n_to_keep < forces[0].numel():
            forces = sparsify(forces, n_to_keep=self.n_to_keep)
        return forces

    def controls(self, state: State) -> Dict[str, torch.Tensor]:
        """the state's performance, as parallel's synth takes it"""
        return dict(
            cs=self.forces(state),
            tension_mod=state['tmod'] * TENSION_MOD_SCALE,
            damp_mod=ste_relu(state['dmod'], STE_SLOPE) * DAMP_MOD_SCALE)

    def _render(self, state: State) -> torch.Tensor:
        audio = synthesize_known_signal(
            hyper=self.hyper,
            **self.controls(state),
            params_list=self.instrument(state),
            rooms=ste_relu(state['rooms'], STE_SLOPE),
            wet_dry_mix=state['wetdry'],
            verb=self.verb,
            device=state['level'].device)
        return audio * 10 ** state['level'][:, None, None]

    def match_level(self, state: State, audio: torch.Tensor, target: torch.Tensor) -> Tuple[State, torch.Tensor]:
        """
        Set the state's level so its rendering (`audio`) has the target's STFT
        norm.  Differentiable, so the loss is blind to the rendering's overall
        gain, whichever parameters set it.  The level stays within BOUNDS, so
        a rendering that's silent, or all but, stays that way.
        """
        gain = torch.log10(stft_norm(target) + 1e-8) - torch.log10(stft_norm(audio) + 1e-8)
        level = (state['level'] + gain).clamp(*BOUNDS['level'])
        return {**state, 'level': level}, audio * 10 ** (level - state['level'])[:, None, None]

    def param_losses(self, known: State, est: State) -> Dict[str, torch.Tensor]:
        """
        parallel.synthetic_example_loss's parameter terms, between two states,
        summed over the batch
        """
        k, e = self.controls(known), self.controls(est)
        mods = k['tension_mod'], e['tension_mod'], k['damp_mod'], e['damp_mod']
        params = self.instrument(known), self.instrument(est)
        rooms = [ste_relu(s['rooms'], STE_SLOPE) for s in (known, est)]
        # the level is one more factor on the (linear) wet/dry mix, as in
        # parallel.normalize_synthetic
        wet_dry = [s['wetdry'] * 10 ** s['level'][:, None] for s in (known, est)]
        return dict(
            instr=parallel.instrument_param_loss(
                k['cs'], e['cs'], *mods, *params, *rooms, *wet_dry,
                # matching covers these, and they'd resist it
                node_terms=parallel.MATCH_NODE_WEIGHT <= 0),
            gram=parallel.control_gram_loss(k['cs'], e['cs'], *mods),
            match=parallel.matched_param_loss(k['cs'], e['cs'], *mods, *params))

    # --- the network -------------------------------------------------------

    def spectrogram(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, 1, n_samples) -> (batch, n_frames, n_coeffs), one frame per control frame"""
        return stft(x, self.window, CONTROL_RATE, pad=True)[:, 0]

    def deltas(self, state: State, audio: torch.Tensor, target: torch.Tensor) -> State:
        """
        state: the current (raw) state, audio: its rendering, target: the
        target, each (batch, 1, n_samples).  Returns a delta for every entry
        of the state but the level, the same shapes.
        """
        B, N, L = target.shape[0], self.n_nodes, self.n_layers

        target_spec = self.spectrogram(target)
        level = target_spec.mean(dim=(1, 2), keepdim=True) + 1e-8
        frames = torch.cat([
            torch.log1p(target_spec / level),
            torch.log1p(self.spectrogram(audio) / level),
            torch.log1p(self.spectrogram(target - audio) / level)], dim=-1)
        x_frames = self.frame_in(frames) + self.frame_pos

        channels = torch.cat([
            ste_relu(state['forces'], STE_SLOPE),
            state['tmod'],
            ste_relu(state['dmod'], STE_SLOPE)], dim=-1)
        x_channels = self.channel_in(channels) + self.channel_pos

        eye = torch.eye(N, device=target.device)
        nodes = torch.cat([
            state['mass'][..., None],
            state['tension'][..., None] - TENSION_CENTER,
            state['damping'][..., None],
            state['gain'][..., None],
            state['taps'],
            state['fmix'],
            # each node's incoming weights: column d of each router
            (state['frouter'] - eye).transpose(-1, -2),
            (state['trouter'] - eye).transpose(-1, -2)], dim=-1)
        x_nodes = (self.node_in(nodes) + self.node_pos).flatten(1, 2)

        x_layers = self.layer_in(state['ogain'][..., None]) + self.layer_pos

        instrument = torch.cat([
            state['excitation'],
            state['bow'][:, None] - TENSION_CENTER,
            state['rooms'],
            state['wetdry'],
            state['level'][:, None]], dim=-1)
        x_global = (self.global_in(instrument) + self.global_pos)[:, None]

        x = torch.cat([x_global, x_layers, x_nodes, x_channels, x_frames], dim=1)
        for block in self.blocks:
            x = block(x)

        sizes = [1, L, L * N, N, self.n_frames]
        h_global, h_layers, h_nodes, h_channels, h_frames = torch.split(x, sizes, dim=1)

        node = self.to_node(h_nodes).view(B, L, N, -1)
        mass, tension, damping, gain = node[..., :4].unbind(-1)
        taps = node[..., 4:4 + self.n_taps]
        fmix = node[..., 4 + self.n_taps:]

        g = self.to_global(h_global[:, 0])
        n_exc = len(EXCITATIONS)
        excitation = g[:, :n_exc]
        bow = g[:, n_exc]
        rooms = g[:, n_exc + 1:n_exc + 1 + self.n_rooms]
        wetdry = g[:, n_exc + 1 + self.n_rooms:n_exc + 3 + self.n_rooms]

        # routers: [c, d] is the weight from source c to node d
        h_nodes = h_nodes.view(B, L, N, -1)
        frouter = torch.stack(
            [self.to_frouter(h_channels, h_nodes[:, l])[:, 0] for l in range(L)], dim=1)
        # layer 0 has no FM input, so its tension router is never used
        trouter = torch.stack(
            [torch.zeros(B, N, N, device=target.device)]
            + [self.to_trouter(h_nodes[:, l - 1], h_nodes[:, l])[:, 0] for l in range(1, L)], dim=1)

        forces, tmod, dmod = self.to_control(h_channels, h_frames).unbind(1)

        return dict(
            mass=mass, tension=tension, damping=damping, gain=gain, taps=taps, fmix=fmix,
            frouter=frouter, trouter=trouter,
            ogain=self.to_layer(h_layers)[..., 0],
            excitation=excitation, bow=bow, rooms=rooms, wetdry=wetdry,
            forces=forces, tmod=tmod, dmod=dmod)

    def step(self, state: State, audio: torch.Tensor, target: torch.Tensor) -> Tuple[State, torch.Tensor, State]:
        """One refinement step: (new state, its level-matched rendering, the deltas)"""
        d = self.deltas(state, audio, target)
        new_state = clamp_state({k: v + d[k] if k in d else v for k, v in state.items()})
        new_state, new_audio = self.match_level(new_state, self.render(new_state), target)
        return new_state, new_audio, d


# ---------------------------------------------------------------------------
# training

def recon_loss(target: torch.Tensor, recon: torch.Tensor, patch_weight: float) -> Tuple[torch.Tensor, float]:
    """parallel's --loss patch_stft, and the (unweighted) patch loss on its own, for printing"""
    loss = dense_loss(target, recon)
    if patch_weight == 0:
        return loss, 0.
    patch, _ = patch_loss()(target, recon)
    return loss + patch_weight * target.shape[0] * patch, patch.item()


@torch.no_grad()
def relative_error(target: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
    """
    the STFT L1 relative to the target's L1, (batch,): 1 for silence, and, as
    levels are matched, up to 2 for a wrong guess
    """
    t = stft(target, 2048, 256, pad=False)
    r = stft(recon, 2048, 256, pad=False)
    return (t - r).abs().flatten(1).sum(-1) / (t.abs().flatten(1).sum(-1) + 1e-8)


@torch.no_grad()
def norm_report(target: torch.Tensor, audio: torch.Tensor, state: State, start_level: torch.Tensor) -> str:
    """
    The STFT norms (batch means) of the target and the refined rendering, and
    of the latter as it'd be at `start_level`, the level that matched the
    random start to the target.  Level matching hides an instrument that's
    fading; the last number doesn't.  `refined` itself only falls short of the
    target when there's too little left to match.
    """
    refined = stft_norm(audio)
    unmatched = refined * 10 ** (start_level - state['level'])
    return (f'stft norm target {stft_norm(target).mean().item():.4g} refined {refined.mean().item():.4g} '
            f'(at start level {unmatched.mean().item():.4g})')


def delta_penalty(d: State) -> torch.Tensor:
    return sum((v ** 2).mean() for v in d.values())


@torch.no_grad()
def delta_sizes(d: State) -> Dict[str, float]:
    """mean |delta|, for a few groups"""
    groups = dict(
        instr=['mass', 'tension', 'damping', 'gain', 'taps', 'fmix', 'frouter', 'trouter', 'ogain',
               'excitation', 'bow', 'rooms', 'wetdry'],
        perf=['forces', 'tmod', 'dmod'])
    return {
        name: float(torch.stack([d[k].abs().mean() for k in keys]).mean())
        for name, keys in groups.items()}


# parallel.py's module-level weights on the terms of param_losses
PARAM_LOSS_WEIGHTS = ('FORCE_WEIGHT', 'GRAM_WEIGHT', 'MOD_GRAM_WEIGHT', 'MATCH_SIGNAL_WEIGHT', 'MATCH_NODE_WEIGHT')


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['train', 'overfit', 'self_supervised_only'], required=True)
    parser.add_argument('--batch-size', type=int, default=2, help='ignored in overfit mode')
    parser.add_argument('--n-samples', type=int, default=2 ** 17)
    parser.add_argument('--n-nodes', type=int, default=parallel.N_NODES)
    parser.add_argument('--n-layers', type=int, default=2)
    parser.add_argument('--no-reverb', action='store_true', help='see parallel.USE_REVERB')
    parser.add_argument('--excitation', choices=EXCITATIONS, default=None,
                        help='pin the excitation mix to one excitation (see parallel.FIXED_EXCITATION)')

    parser.add_argument('--dim', type=int, default=256, help='transformer width')
    parser.add_argument('--depth', type=int, default=6, help='transformer blocks')
    parser.add_argument('--heads', type=int, default=8)
    parser.add_argument('--rank', type=int, default=32, help='rank of the bilinear router/control heads')
    parser.add_argument('--n-to-keep', type=int, default=parallel.N_TO_KEEP,
                        help='forces played per example, the largest ones; 0 plays them all')
    parser.add_argument('--window', type=int, default=2048, help="the network's input spectrogram window")

    parser.add_argument('--patch-weight', type=float, default=parallel.PATCH_WEIGHT,
                        help='weight of the mel patch loss, relative to the STFT L1 (see parallel.PATCH_WEIGHT); '
                             '0 disables it')
    parser.add_argument('--param-weight', type=float, default=PARAM_WEIGHT,
                        help='self_supervised_only: weight of the losses between the known and refined states, '
                             'relative to the reconstruction loss (see PARAM_WEIGHT)')
    # the balance among those losses: parallel.py's own flags and defaults
    for name in PARAM_LOSS_WEIGHTS:
        parser.add_argument(f'--{name.lower().replace("_", "-")}', type=float, default=getattr(parallel, name),
                            help=f'self_supervised_only: see parallel.{name}')
    parser.add_argument('--grad-steps', type=int, default=2, help='refinement steps trained per batch')
    parser.add_argument('--max-warmup', type=int, default=8,
                        help='at most this many refinement steps (uniformly 0..this) are run without '
                             'gradients first, so later states are trained too')
    parser.add_argument('--delta-coeff', type=float, default=0.,
                        help='penalty on the mean squared deltas')
    parser.add_argument('--eval-steps', type=int, default=16, help='steps refined from a random start when evaluating')
    parser.add_argument('--eval-every', type=int, default=50)

    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--clip', type=float, default=0., help='gradient norm clip; 0 disables it')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--collection', default='parallel_refine.sqlite')
    parser.add_argument('--collection-size-limit-mb', type=float, default=2048)
    parser.add_argument('--port', type=int, default=9996)
    parser.add_argument('--save-path', default=None, help="where to save the refiner's weights, if anywhere")
    parser.add_argument('--save-every', type=int, default=500)
    return parser


def batches(mode: str, batch_size: int, n_samples: int, model: InstrumentRefiner):
    """(targets, the states they were rendered from, or None for real audio)"""
    while mode == 'self_supervised_only':
        known, target = model.random_state(batch_size)
        yield target, known

    stream = iter(AudioIterator(
        batch_size=1 if mode == 'overfit' else batch_size,
        n_samples=n_samples,
        samplerate=SAMPLERATE,
        normalize=True))
    if mode == 'overfit':
        batch = next(stream).view(-1, 1, n_samples).to(device)
        while True:
            yield batch, None
    for batch in stream:
        yield batch.view(-1, 1, n_samples).to(device), None


def main():
    args = build_parser().parse_args()
    if args.n_samples % CONTROL_RATE != 0:
        raise ValueError(f'--n-samples must be divisible by {CONTROL_RATE}')
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    # parallel's functions read these module globals
    parallel.USE_REVERB = not args.no_reverb
    parallel.FIXED_EXCITATION = args.excitation
    for name in PARAM_LOSS_WEIGHTS:
        setattr(parallel, name, getattr(args, name.lower()))
    self_supervised = args.mode == 'self_supervised_only'

    model = InstrumentRefiner(
        n_samples=args.n_samples,
        n_nodes=args.n_nodes,
        n_layers=args.n_layers,
        dim=args.dim,
        depth=args.depth,
        n_heads=args.heads,
        rank=args.rank,
        window=args.window,
        n_to_keep=args.n_to_keep).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f'{sum(p.numel() for p in trainable):,} trainable parameters, device {device}')
    optim = Adam(trainable, lr=args.lr)

    size_limit_mb = args.collection_size_limit_mb if args.collection_size_limit_mb > 0 else None
    collection = SqliteCollection(path=args.collection, size_limit_mb=size_limit_mb)
    audio_loggers = loggers(
        ['orig', 'recon', 'noise', 'refined', 'residual'], 'audio/wav', encode_audio, collection)
    orig_audio, recon_audio, noise_audio, refined_audio, residual_audio = audio_loggers
    forces_logger, = image_loggers(['forces'], collection)
    known_loggers = image_loggers(parallel.SYNTHETIC_CONTROL_LOGGERS, collection) if self_supervised else []
    serve_conjure([*audio_loggers, forces_logger, *known_loggers], port=args.port, n_workers=1,
                  web_components_version=parallel.WEB_COMPONENTS_VERSION)

    for i, (target, known) in enumerate(batches(args.mode, args.batch_size, args.n_samples, model)):
        # a random start, then some steps without gradients
        n_warmup = randint(0, args.max_warmup)
        with torch.no_grad():
            state, audio = model.match_level(*model.random_state(target.shape[0]), target)
            start_level = state['level']
            for _ in range(n_warmup):
                state, audio, _ = model.step(state, audio, target)
        start_error = relative_error(target, audio).mean().item()

        # greedy steps: each one's graph is independent (the state between
        # them is detached), so each is backpropagated on its own
        optim.zero_grad()
        total, errors, params, finite = 0., [], {}, True
        for _ in range(args.grad_steps):
            new_state, new_audio, d = model.step(state, audio, target)
            loss, patch = recon_loss(target, new_audio, args.patch_weight)
            if known is not None:
                params = model.param_losses(known, new_state)
                loss = loss + args.param_weight * sum(params.values())
            if args.delta_coeff > 0:
                loss = loss + args.delta_coeff * delta_penalty(d)
            if not torch.isfinite(loss):
                finite = False
                break
            (loss / args.grad_steps).backward()
            total += loss.item() / args.grad_steps
            errors.append(relative_error(target, new_audio).mean().item())
            state, audio = detach_state(new_state), new_audio.detach()

        grads_finite = all(torch.isfinite(p.grad).all() for p in trainable if p.grad is not None)
        if not (finite and grads_finite):
            print(f'{i} non-finite {"loss" if not finite else "gradients"}, skipping (warmup {n_warmup})')
            optim.zero_grad()
            continue
        if args.clip > 0:
            torch.nn.utils.clip_grad_norm_(trainable, args.clip)
        optim.step()

        orig_audio(target[0])
        recon_audio(max_norm(audio[0]))

        sizes = delta_sizes(d)
        print(
            f'{i} loss {total:.1f}  warmup {n_warmup}  error {start_error:.3f} -> '
            + ' -> '.join(f'{e:.3f}' for e in errors)
            + f'  patch {patch:.3f}'
            + ''.join(f'  {k} {v.item() / target.shape[0]:.4g}' for k, v in params.items())
            + '  |d| ' + ' '.join(f'{k} {v:.4f}' for k, v in sizes.items())
            + '  ' + norm_report(target, audio, state, start_level))

        if args.save_path and i > 0 and i % args.save_every == 0:
            torch.save(model.state_dict(), args.save_path)

        if i % args.eval_every == 0:
            with torch.no_grad():
                t = target[:1]
                state, audio = model.match_level(*model.random_state(1), t)
                start_level = state['level']
                noise_audio(max_norm(audio[0]))
                history = [relative_error(t, audio).item()]
                known_one = None if known is None else {k: v[:1] for k, v in known.items()}
                param_history = [] if known is None else [model.param_losses(known_one, state)]
                for _ in range(args.eval_steps):
                    state, audio, d = model.step(state, audio, t)
                    history.append(relative_error(t, audio).item())
                if known is not None:
                    param_history.append(model.param_losses(known_one, state))
                    parallel.log_synthetic_control(
                        known_loggers,
                        {f'known_{k}': v for k, v in model.controls(known_one).items()},
                        {f'est_{k}': v for k, v in model.controls(state).items()})
                refined_audio(max_norm(audio[0]))
                residual_audio(max_norm((t - audio)[0]))
                forces_logger(control_image(model.forces(state)))
            shown = sorted({0, 1, 2, 4, 8, 16, args.eval_steps} & set(range(args.eval_steps + 1)))
            print(
                '  eval: ' + ' '.join(f'[{s}] {history[s]:.3f}' for s in shown)
                + ''.join(
                    f'  {k} {param_history[0][k].item():.4g} -> {param_history[-1][k].item():.4g}'
                    for k in (param_history[0] if param_history else {}))
                + '  last |d| ' + ' '.join(f'{k} {v:.4f}' for k, v in delta_sizes(d).items())
                + '  ' + norm_report(t, audio, state, start_level))


if __name__ == '__main__':
    main()
