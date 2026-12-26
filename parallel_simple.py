"""
`parallel.py`'s instrument autoencoder without the physical analogy.

There, a node's pitch comes from a mass and a tension, sqrt(|tension -
(damping / 2 mass) ** 2|), mass also scales how hard it's driven, and one
layer's output modulates the next's (log) tension.  Here a node has a single
frequency, in log2 Hz.  So `tension_router` becomes `frequency_router`: how
strongly each node of one layer modulates the frequency of each node of the
next, in octaves.

An encoder (parallel.py's transformer) turns audio into a sparse-ish control
signal, slow frequency and damping modulation, and a latent, from which
hypernetworks make each layer's parameters.  Then, per layer:

    drive   = excitation(control @ control_router)
    log2_hz = base + frequency_mod + previous_layer @ frequency_router
    z[n]    = decay[n] * exp(i * omega[n]) * z[n - 1] + drive[n]
    x       = Re(z), mixed with a filtered copy of itself
    output  = tanh(x * gains) * output_gain

Only the last layer is heard directly (summed over nodes, plus reverb); the
others are heard as FM.

Everything that doesn't involve mass or tension (encoder, heads, damping,
filters, excitations, reverb) is parallel.py's own code, imported so it can't
drift.  Left out: the other encoders, integrator and losses (this is STFT L1
plus the sparsity penalty), and the self-supervised and overfit_direct modes.

    python parallel_simple.py --mode train
    python parallel_simple.py --mode overfit
"""
import math
from argparse import ArgumentParser
from dataclasses import dataclass
from random import randint
from typing import List, Tuple

import torch
from conjure import loggers, serve_conjure
from conjure.logger import encode_audio
from torch import nn
from torch.optim import Adam

import parallel as P
from config.dotenv import Config
from data.audioiter import AudioIterator
from modules import interpolate_last_axis, max_norm, sparsify
from modules.normalization import unit_norm
from modules.reverb import NeuralReverb
from modules.transfer import fft_convolve
from modules.upsample import ensure_last_axis_length
from sample_rate_dho import impulse_excitation, linear_recurrence, noise_excitation, sawtooth_excitation
from util import device
from util.overfit import overfit_model

SAMPLERATE = 22050
N_SAMPLES = 2 ** 17
CONTROL_RATE = 512
N_LAYERS = 2
N_NODES = 32
CHANNELS = 256
BATCH_SIZE = 2
LEARNING_RATE = 1e-3

FILTER_SIZE = 256
N_FILTER_TAPS = 64
BASE_RESONANCE = 0.02

# where nodes' frequencies start, in Hz, spread evenly in log space:
# ~parallel.py's TENSION_EXPONENT_RANGE at N_SAMPLES
INIT_HZ_RANGE = (27., 8500.)
# modulated frequencies are clamped to this range, in Hz: aliasing above
# (0.95 of Nyquist, as parallel.py), inaudible as pitch below
MIN_HZ, MAX_HZ = 20., 0.95 * SAMPLERATE / 2

# scales on the encoder's (unbounded) modulation signals: octaves, and
# per-control-frame decay
FREQUENCY_MOD_SCALE = 0.001
DAMP_MOD_SCALE = 0.001
MOD_N_TO_KEEP = 16

# weight of the (scale-invariant) hoyer sparsity penalty on the control signal
SPARSITY_LOSS_COEFF = 1000

EXCITATIONS = ('impulse', 'noise', 'sawtooth')

PORT = 9990
COLLECTION = 'parallel_simple'
# where P.TrainingGuard writes
P.CHECKPOINT_ROOT = 'checkpoints/parallel_simple'
P.NAN_DUMP_ROOT = 'nan_dumps/parallel_simple'


@dataclass
class LayerParams:
    log2_hz: torch.Tensor           # (batch, nodes, 1)
    damping: torch.Tensor           # (batch, nodes, 1), decay per control frame
    filters: torch.Tensor           # (batch, nodes, FILTER_SIZE)
    filters_mix: torch.Tensor       # (batch, nodes, 2), (dry, filtered)
    control_router: torch.Tensor    # (batch, control channels, nodes)
    frequency_router: torch.Tensor  # (batch, previous layer's nodes, nodes), None for the first layer
    gains: torch.Tensor             # (batch, nodes)
    output_gain: torch.Tensor       # (batch, 1)


@dataclass
class InstrumentParams:
    layers: List[LayerParams]
    excitation_mix: torch.Tensor    # (batch, 1, len(EXCITATIONS)), sums to 1
    sawtooth_log2_hz: torch.Tensor  # (batch, 1, 1)
    rooms: torch.Tensor             # (batch, n_rooms)
    wet_dry: torch.Tensor           # (batch, 2), (dry, wet)


@dataclass
class Performance:
    control: torch.Tensor           # (batch, nodes, frames), >= 0
    frequency_mod: torch.Tensor     # (batch, nodes, frames), octaves
    damp_mod: torch.Tensor          # (batch, nodes, frames)


def to_hz(log2_hz: torch.Tensor) -> torch.Tensor:
    # clamped before exponentiating, so FM can't overflow it
    return 2 ** torch.clamp(log2_hz, math.log2(MIN_HZ), math.log2(MAX_HZ))


def excite(control: torch.Tensor, instrument: InstrumentParams, n_samples: int) -> torch.Tensor:
    """
    (batch, nodes, frames) routed control -> (batch, nodes, n_samples) drive:
    a blend of an impulse per frame, and noise and a sawtooth under the
    interpolated control, scaled so a frame of either carries an impulse's
    energy
    """
    scale = 1 / math.sqrt(n_samples // control.shape[-1])
    saw_hz = to_hz(instrument.sawtooth_log2_hz).expand(*control.shape[:2], 1)
    drives = torch.stack([
        impulse_excitation(control, n_samples),
        noise_excitation(control, n_samples) * scale,
        sawtooth_excitation(control, saw_hz, SAMPLERATE, n_samples) * (math.sqrt(3) * scale),
    ], dim=-1)
    return torch.einsum('bctm,bcm->bct', drives, instrument.excitation_mix.expand(-1, control.shape[1], -1))


def render_layer(
        layer: LayerParams,
        instrument: InstrumentParams,
        performance: Performance,
        previous: torch.Tensor,
        n_samples: int) -> torch.Tensor:
    """previous: the previous layer's (batch, nodes, n_samples) output, or None"""
    control = torch.einsum('bct,bcd->bdt', performance.control, layer.control_router)
    drive = excite(control, instrument, n_samples)

    modulation = interpolate_last_axis(performance.frequency_mod, desired_size=n_samples)
    if previous is not None:
        fm = torch.einsum('bct,bcd->bdt', previous, layer.frequency_router)
        P.record_diagnostic('fm_octaves', fm.abs(), reference=fm)
        modulation = modulation + fm
    omega = 2 * math.pi * to_hz(layer.log2_hz + modulation) / SAMPLERATE

    damping = torch.clamp(layer.damping + performance.damp_mod, 1e-6, 1)
    P.record_diagnostic('damping_max', damping)
    alpha = interpolate_last_axis(-torch.log(damping) / CONTROL_RATE, desired_size=n_samples)

    x = linear_recurrence(torch.complex(-alpha, omega), drive).real

    filtered = fft_convolve(x, ensure_last_axis_length(unit_norm(layer.filters), desired_size=n_samples))
    x = torch.einsum('bctm,bcm->bct', torch.stack([x, filtered], dim=-1), layer.filters_mix)
    return torch.tanh(x * layer.gains[..., None]) * layer.output_gain[..., None]


class LayerHyperNetwork(nn.Module):
    """latent -> one layer's parameters"""

    def __init__(self, latent_dim: int, n_nodes: int, is_first: bool):
        super().__init__()
        self.n_nodes = n_nodes
        self.log2_hz = P.ParameterGenerator(latent_dim, n_nodes)
        self.damping = P.ParameterGenerator(latent_dim, n_nodes)
        self.filters = P.ParameterGenerator(latent_dim, n_nodes * N_FILTER_TAPS)
        self.filters_mix = P.ParameterGenerator(latent_dim, n_nodes * 2)
        self.control_router = P.ParameterGenerator(latent_dim, n_nodes ** 2)
        # nothing modulates the first layer
        self.frequency_router = None if is_first else P.ParameterGenerator(latent_dim, n_nodes ** 2)
        self.gains = P.ParameterGenerator(latent_dim, n_nodes)
        self.output_gain = P.ParameterGenerator(latent_dim, 1)

    @torch.no_grad()
    def init_operating_point(self):
        """
        set the heads' biases, which dominate at init, to a plausible
        instrument (as parallel.InstrumentHyperNetwork.init_operating_point).
        There's no equivalent of parallel.FM_LAYER_GAIN: this encoder's control
        signal is already strong enough for FM of ~an octave at gains of ~1.
        """
        n = self.n_nodes
        eye = torch.eye(n).flatten()
        self.log2_hz.ln1.bias.uniform_(*(math.log2(hz) for hz in INIT_HZ_RANGE))
        self.filters_mix.ln1.bias.copy_(torch.tensor([1., 0.]).repeat(n))
        self.control_router.ln1.bias.copy_(eye)
        if self.frequency_router is not None:
            self.frequency_router.ln1.bias.copy_(eye)
        self.gains.ln1.bias.uniform_(0.5, 1.5)
        self.output_gain.ln1.bias.uniform_(0.5, 1.5)

    def forward(self, latent: torch.Tensor) -> LayerParams:
        b, n = latent.shape[0], self.n_nodes
        return LayerParams(
            log2_hz=self.log2_hz(latent).view(b, n, 1),
            damping=P.compute_damping(self.damping(latent).view(b, n, 1), BASE_RESONANCE),
            filters=P.compute_filters(self.filters(latent).view(b, n, N_FILTER_TAPS), FILTER_SIZE),
            filters_mix=self.filters_mix(latent).view(b, n, 2),
            control_router=self.control_router(latent).view(b, n, n),
            frequency_router=None if self.frequency_router is None else self.frequency_router(latent).view(b, n, n),
            gains=self.gains(latent),
            output_gain=self.output_gain(latent))


class SimpleAutoencoder(nn.Module):
    def __init__(self, n_samples: int, n_nodes: int, n_layers: int, channels: int):
        super().__init__()
        self.n_samples = n_samples

        self.analysis = P.TransformerAnalysis(
            n_samples, CONTROL_RATE, channels,
            n_layers=P.TRANSFORMER_N_LAYERS,
            n_heads=P.TRANSFORMER_N_HEADS,
            anticausal=P.TRANSFORMER_ANTICAUSAL,
            level_mode=P.TRANSFORMER_LEVEL_MODE)

        def head(out_channels: int, **kwargs) -> P.ControlSignalCreator:
            return P.ControlSignalCreator(channels, out_channels, **{'n_to_keep': None, 'sparsify': False, **kwargs})

        # attention pooling, features -> latent
        self.latents = head(channels)
        self.latents_attn = head(channels)

        self.control = head(n_nodes, rectify_slope=P.STE_RELU_SLOPE)
        self.frequency_mod = head(n_nodes, n_to_keep=MOD_N_TO_KEEP, sparsify=True)
        self.damp_mod = head(n_nodes, n_to_keep=MOD_N_TO_KEEP, sparsify=True)

        self.layers = nn.ModuleList([
            LayerHyperNetwork(channels, n_nodes, is_first=i == 0) for i in range(n_layers)])
        self.excitation_mix = P.ParameterGenerator(channels, len(EXCITATIONS))
        self.sawtooth_log2_hz = P.ParameterGenerator(channels, 1)

        self.verb = NeuralReverb.from_directory(
            Config.impulse_response_path(), samplerate=SAMPLERATE, n_samples=n_samples)
        self.room_mix = P.ParameterGenerator(channels, self.verb.n_rooms)
        self.wet_dry = P.ParameterGenerator(channels, 2)
        self.final_gain = nn.Parameter(torch.zeros(1).uniform_(0.5, 1.5))

        # small weights and zero biases, then the biases that matter
        self.apply(P.init_func)
        for layer in self.layers:
            layer.init_operating_point()
        with torch.no_grad():
            self.sawtooth_log2_hz.ln1.bias.uniform_(*(math.log2(hz) for hz in INIT_HZ_RANGE))
            self.room_mix.ln1.bias.uniform_(0, 1)
            self.wet_dry.ln1.bias.copy_(torch.tensor([1., 0.5]))

    def encode(self, audio: torch.Tensor) -> Tuple[Performance, InstrumentParams]:
        features, _log_level = self.analysis(audio)
        attn = unit_norm(self.latents_attn(features), dim=-1)
        latent = torch.mean(self.latents(features) * attn, dim=-1)

        performance = Performance(
            control=self.control(features),
            frequency_mod=self.frequency_mod(features) * FREQUENCY_MOD_SCALE,
            damp_mod=self.damp_mod(features) * DAMP_MOD_SCALE)
        instrument = InstrumentParams(
            layers=[layer(latent) for layer in self.layers],
            excitation_mix=torch.softmax(self.excitation_mix(latent), dim=-1)[:, None, :],
            sawtooth_log2_hz=self.sawtooth_log2_hz(latent)[:, None, :],
            rooms=torch.relu(self.room_mix(latent)),
            wet_dry=self.wet_dry(latent))
        return performance, instrument

    def render(self, performance: Performance, instrument: InstrumentParams) -> torch.Tensor:
        """-> (batch, 1, n_samples)"""
        x = None
        for layer in instrument.layers:
            x = render_layer(layer, instrument, performance, x, self.n_samples)
        dry = torch.sum(x, dim=1, keepdim=True)
        wet = self.verb(dry, instrument.rooms)
        mixed = torch.einsum('bctm,bm->bct', torch.stack([dry, wet], dim=-1), instrument.wet_dry)
        return mixed * self.final_gain

    def forward(self, audio: torch.Tensor) -> Tuple[Performance, InstrumentParams, torch.Tensor]:
        performance, instrument = self.encode(audio)
        return performance, instrument, self.render(performance, instrument)

    @torch.no_grad()
    def random_forward(self, audio: torch.Tensor, n_to_keep: int) -> torch.Tensor:
        """the instrument estimated from `audio`, played by n_to_keep random events"""
        performance, instrument = self.encode(audio)
        performance.control = sparsify(torch.rand_like(performance.control), n_to_keep=n_to_keep)
        return self.render(performance, instrument)


def stft_loss(target: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
    return torch.abs(P.stft(target, 2048, 256) - P.stft(recon, 2048, 256)).sum()


def compute_loss(
        model: SimpleAutoencoder,
        audio: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Performance, str]:
    """-> (loss, reconstruction, performance, a line describing them)"""
    performance, instrument, recon = model(audio)
    recon_loss = stft_loss(audio, recon)
    penalty = P.hoyer_penalty(performance.control) * SPARSITY_LOSS_COEFF
    active = (performance.control > 0).float().mean().item()
    damping = torch.cat([layer.damping for layer in instrument.layers], dim=1)
    report = ' '.join([
        f'stft {recon_loss.item():.1f} sparsity {penalty.item():.1f} active {active:.3f}',
        P.format_resonance_stats(P.resonance_stats(damping)),
        f'norm {P.avg_norm(audio).item():.2f} -> {P.avg_norm(recon).item():.2f}'])
    return recon_loss + penalty, recon, performance, report


def train(resume: str = None):
    model_kwargs = dict(n_samples=N_SAMPLES, n_nodes=N_NODES, n_layers=N_LAYERS, channels=CHANNELS)
    model = SimpleAutoencoder(**model_kwargs).to(device)
    optim = Adam(model.parameters(), lr=LEARNING_RATE)
    guard = P.TrainingGuard('train', model, optim, model_kwargs)
    if resume:
        guard.resume(resume)

    stream = AudioIterator(
        batch_size=BATCH_SIZE, n_samples=N_SAMPLES, samplerate=SAMPLERATE, normalize=True)

    collection = P.make_collection(COLLECTION)
    # random: see SimpleAutoencoder.random_forward
    orig_audio, recon_audio, random_audio = loggers(
        ['orig', 'recon', 'random'], 'audio/wav', encode_audio, collection)
    control_logger, = P.image_loggers(['control'], collection)
    serve_conjure(
        [orig_audio, recon_audio, random_audio, control_logger],
        port=PORT, n_workers=1, web_components_version=P.WEB_COMPONENTS_VERSION)

    for batch in stream:
        batch = batch.view(-1, 1, N_SAMPLES).to(device)
        optim.zero_grad()
        loss, recon, performance, report = compute_loss(model, batch)
        loss.backward()

        orig_audio(batch[0])
        recon_audio(max_norm(recon[0]))
        control_logger(P.control_image(performance.control[:1].detach()))
        random_audio(max_norm(model.random_forward(batch[:1], n_to_keep=randint(4, 8))[0]))

        if guard(dict(batch=batch, recon=recon), dict(loss=loss)):
            print(guard.step, report, guard.format_diagnostics())


def overfit():
    model = SimpleAutoencoder(
        n_samples=N_SAMPLES, n_nodes=N_NODES, n_layers=N_LAYERS, channels=CHANNELS).to(device)

    def logger_factory(collection):
        return [
            *loggers(['random'], 'audio/wav', encode_audio, collection),
            *P.image_loggers(['control'], collection)]

    def training_loop_hook(iteration, hook_loggers, model, optim, target):
        random_audio, control_logger = hook_loggers
        random_audio(max_norm(model.random_forward(target, n_to_keep=randint(4, 16))))
        control_logger(P.control_image(model.last_control))

    def model_eval(model, _, target):
        loss, recon, performance, report = compute_loss(model, target)
        model.last_control = performance.control.detach()
        print(report)
        return recon, loss

    overfit_model(
        n_samples=N_SAMPLES,
        model=model,
        loss_func=stft_loss,
        logger_factory=logger_factory,
        training_loop_hook=training_loop_hook,
        model_eval=model_eval,
        collection=P.make_collection(f'{COLLECTION}_overfit'),
        learning_rate=LEARNING_RATE,
        web_components_version=P.WEB_COMPONENTS_VERSION,
        port=PORT)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--mode', choices=['train', 'overfit'], required=True)
    parser.add_argument('--resume', default=None, help='train only: a checkpoint .pt to continue from')
    args = parser.parse_args()

    if args.mode == 'train':
        train(resume=args.resume)
    else:
        overfit()
