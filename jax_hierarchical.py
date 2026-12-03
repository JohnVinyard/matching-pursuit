"""
A hierarchical event autoencoder, trained with the multiscale blur loss
from `scalar_jax.py` on a multiband, ERB-spaced gammatone representation,
in which a change of frequency is (closer to) a translation along the
channel axis, as a change of time is along the frame axis.

Encoder
-------
A classic downsampling conv network over the representation of the input
segment (`--n-samples`, 2 ** 17 by default): channels (or bins) as the conv's
input channels, frames as its length, halved by each strided conv down to one
frame, then a linear layer to a single `--latent-dim` vector: the bottleneck.

Decoder: a tree of time shifts and gains
----------------------------------------
The latent becomes the root's vector, and sets a coarse, absolute log
amplitude for the whole segment.  Each of `--n-layers` layers expands every
node's vector into `--branching` (K) child vectors, each with a scalar time
position and a log amplitude, both refining its parent's:

    position, layer 1    absolute: sigmoid(.), in [0, 1] of the segment
    position, layer l    parent + shift_decay ** (l - 1) * tanh(.),
                         i.e. +- 0.5, then +- 0.25 ... with --shift-decay 0.5
    log amplitude        root: absolute (a linear head on the latent);
                         layer l: parent + gain_range * gain_decay ** (l - 1)
                         * tanh(.), i.e. each branch makes its subtree louder
                         or softer, by up to e ** 1 (~8.7 dB) per layer with
                         the defaults (--gain-range 1, --gain-decay 1)

So the coarse layers place (and level) groups of events, and each deeper
layer can only nudge its subtree by less (in time; for gain, by less if
--gain-decay < 1, though at 1 a leaf can still be all but silenced: -52 dB
over 6 layers).  Child vectors are RMS-normalized; they describe
shift-invariant detail.  At init, the shift heads' biases are set so the
leaves tile the segment evenly (a balanced K-ary split of time), the gain
heads' to make no change, and the root's so that each leaf's amplitude is
`--initial-amplitude` (by default 64 / sqrt(n_leaves): a MusicNet segment of
2 ** 17 samples, peak-normalized, has an L2 norm of ~50-75).

The K ** n_layers leaves are events.  The generator is the simplest
possible: a dense, linear combination of a learned dictionary of `--n-atoms`
raw-sample atoms of `--atom-size` samples (initialized as gamma-enveloped
noise, as in `jax_ae.py`), weighted per leaf by a linear map of its vector,
and then normalized to unit (L2) norm: the event's shape.  Its leaf's
amplitude, exp(log amplitude), is its loudness.  Each event starts at its
position (its onset), via `fft_shift`, computed for all leaves at once in
the frequency domain.

The buffer is circular but padded by an atom on each side: of length
n + 2 * atom_size, with the segment at [atom_size, atom_size + n).  So every
position is physical: an event that starts before the segment is heard with
its head cut off, one that runs past the end is cut off there, and one
placed in the padding is silent (and gets no gradient).  Nothing that's
audible wraps around.

Representation (`--representation`)
-----------------------------------
gammatone (default)
    The segment's spectrum is split into octave bands (as
    `fft_frequency_decompose` does, but keeping true amplitudes): a band of
    `size` samples holds everything below its rate's Nyquist, at a rate of
    samplerate * size / n.  `--n-channels` gammatone channels are spaced
    evenly on the ERB scale over [--low-hz, --high-hz]; each is computed in
    the smallest band whose Nyquist clears its centre by `--skirt`
    bandwidths, so low channels run at low rates.  A channel's response is a
    4th-order gammatone's magnitude, (1 + ((f - fc) / b) ** 2) ** -2, with
    b = 1.019 ERB(fc), zero-phase and analytic (positive frequencies only),
    so its output's magnitude is a carrier-free envelope.  Envelopes are
    averaged (to `--grid-exponent`) into frames of `--hop` samples, giving
    (frames, channels).
    Unlike `jax_spiking_loss.py`'s front end, this one is *not* causal: it's
    all FFTs, and the blur loss is non-causal anyway.
stft
    `hyper_rnn.stft` magnitudes, (frames, bins), `--window` / `--hop`.
texture
    Not a grid: `jax_sound_texture_loss.py`'s statistics (`--texture-stats`,
    McDermott & Simoncelli's by default: subband power and kurtosis, and the
    log envelopes' cross-band correlations and autocorrelations), compared
    group by group as that script does (its comparison kinds and default
    weights, overridden by `--texture-weights`), with its other settings at
    their defaults.  The blur levels don't apply, and the encoder hears the
    gammatone grid instead.
    The statistics are averages over time (and circular), so they can't see
    *absolute* timing: moving every event together changes nothing (but
    for the segment's edges).  Relative timing still matters (overlapping
    events change band power and envelope correlations; spacing shows up
    in the envelope autocorrelation), so the positions do get gradients,
    but toward matching the target's rhythm and density, not its onsets.

`--compression log` compresses the representation (log1p(x / --log-floor))
before the loss sees it; by default (`none`) it's linear.

Loss
----
L1 between the reconstruction's and the target's representations at
several scales (as in `scalar_jax.py`'s `spectrogram` blur levels): the
representation itself, then Gaussian blurs with std 1, 2, 4 ... frames,
up to a quarter of the frames, and (with `--blur both`) 1, 2, 4 ...
channels, up to a quarter of the channels.  Neither axis is circular, and
a blur zero-padded at the ends loses mass there, which rewards moving
energy off the edges when nothing overlaps; `--mass-preserving` (default)
rescales each blurred level back to the unblurred total.  Each level's L1 is
divided by the target's L1 at that level, and the levels are averaged.

`--alternate M` alternates which half of the decoder learns, every M steps,
starting with positions: in a "positions" phase, the leaves' atom weights
and the dictionary are held constant (stop_gradient), so the loss can only
move events; in a "content" phase the positions are held.  The encoder and
the amplitudes learn throughout (so a misplaced event can be turned down
while it moves).  (`scalar_jax.py`'s checks: frequency/content gradients
are unreliable until events are close in time.)

Monitoring (conjure): `orig` / `recon` audio, the two representations
(`inputgrid` / `outputgrid`), and `positions`: per layer, where its nodes are,
each weighted by its amplitude (relative to the layer's loudest).

    python jax_hierarchical.py --mode overfit
    python jax_hierarchical.py --mode train
    python jax_hierarchical.py --mode train --alternate 200
    python jax_hierarchical.py --mode train --representation stft
    python jax_hierarchical.py --mode train --representation texture
    python jax_hierarchical.py --mode train --compression log --blur time
"""
import argparse
import itertools
from typing import NamedTuple, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from conjure import SqliteCollection, SupportedContentType, NumpySerializer, NumpyDeserializer, loggers, serve_conjure
from conjure.logger import encode_audio

from hyper_rnn import batch_stream, max_norm, stft
from jax_ae import gamma_noise_dictionary
from jax_sound_texture_loss import erb_number_to_hz, hz_to_erb_number
from scalar_jax import gaussian_blur

# the encoder's input compression: log1p(x / ENCODER_FLOOR)
ENCODER_FLOOR = 1e-3

PHASE_BOTH, PHASE_POSITIONS, PHASE_CONTENT = 0, 1, 2
PHASE_NAMES = {PHASE_BOTH: 'both', PHASE_POSITIONS: 'positions', PHASE_CONTENT: 'content'}


# ---------------------------------------------------------------------------
# representation

class GammatoneBank(NamedTuple):
    n_samples: int
    n_frames: int
    centres_hz: np.ndarray
    # per band that holds channels (lowest first): (band size in samples,
    # (channels, size // 2 + 1) float32 magnitude responses on the first
    # size // 2 + 1 bins of the segment's rfft)
    groups: Tuple[Tuple[int, np.ndarray], ...]


def erb_hz(f):
    """Glasberg & Moore (1990)"""
    return 24.7 + 0.108 * f


def make_gammatone_bank(
        n_samples: int,
        samplerate: int,
        hop: int,
        n_channels: int,
        low_hz: float,
        high_hz: float,
        min_band_size: int,
        skirt: float) -> GammatoneBank:
    n_frames = n_samples // hop
    high_hz = min(high_hz, 0.95 * samplerate / 2)
    centres = erb_number_to_hz(np.linspace(hz_to_erb_number(low_hz), hz_to_erb_number(high_hz), n_channels))
    bandwidths = 1.019 * erb_hz(centres)

    sizes = []
    size = min_band_size
    while size <= n_samples:
        sizes.append(size)
        size *= 2

    # each channel in the smallest band whose Nyquist clears its upper skirt;
    # (centre + skirt * bandwidth) increases with the centre, so channels stay
    # in ascending order when the bands are concatenated
    nyquists = np.array([samplerate * s / n_samples / 2 for s in sizes])
    band_of = np.array([
        int(np.argmax(nyquists >= c + skirt * b)) if (nyquists >= c + skirt * b).any() else len(sizes) - 1
        for c, b in zip(centres, bandwidths)])

    groups = []
    for i, s in enumerate(sizes):
        members = np.nonzero(band_of == i)[0]
        if not len(members):
            continue
        freqs = np.arange(s // 2 + 1) * samplerate / n_samples
        x = (freqs[None, :] - centres[members, None]) / bandwidths[members, None]
        groups.append((s, ((1 + x ** 2) ** -2).astype(np.float32)))

    return GammatoneBank(n_samples=n_samples, n_frames=n_frames, centres_hz=centres, groups=tuple(groups))


def gammatone_grid(bank: GammatoneBank, x: jnp.ndarray, exponent: float) -> jnp.ndarray:
    """
    x: (n_samples,) -> (n_frames, n_channels): each channel's envelope
    (|analytic output| ** exponent), averaged over frames
    """
    n = bank.n_samples
    spec = jnp.fft.rfft(x)
    out = []
    for size, responses in bank.groups:
        # analytic: positive frequencies only, doubled; then an inverse FFT of
        # the band's size, scaled so amplitudes match the full-rate signal
        band = spec[None, :size // 2 + 1] * jnp.asarray(responses) * 2
        full = jnp.zeros((band.shape[0], size), dtype=band.dtype).at[:, :size // 2 + 1].set(band)
        z = jnp.fft.ifft(full, axis=-1) * (size / n)
        env = jnp.abs(z) ** exponent
        out.append(env.reshape(env.shape[0], bank.n_frames, -1).mean(axis=-1))
    return jnp.concatenate(out, axis=0).T


def make_representation(args):
    """
    Returns `represent(audio) -> (n_frames, n_features)`, before compression:
    what the encoder hears, and (but for `texture`) what the loss compares
    """
    if args.representation == 'stft':
        return lambda x: stft(x, args.window, args.hop, pad=True)
    bank = make_gammatone_bank(
        args.n_samples, args.samplerate, args.hop, args.n_channels,
        args.low_hz, args.high_hz, args.min_band_size, args.skirt)
    return lambda x: gammatone_grid(bank, x, args.grid_exponent)


# ---------------------------------------------------------------------------
# loss

class Texture(NamedTuple):
    """--representation texture: `jax_sound_texture_loss.py`'s statistics"""
    frontend: object
    statistics: object
    kinds: dict
    weights: dict


def make_texture(args, parser) -> Texture:
    import jax_sound_texture_loss as tl
    texture_args = tl.build_parser().parse_args([])
    texture_args.n_samples, texture_args.samplerate = args.n_samples, args.samplerate
    if args.n_samples % texture_args.pool_factor:
        parser.error(f'--representation texture: --n-samples must be divisible by {texture_args.pool_factor}')
    weights = dict(tl.DEFAULT_WEIGHTS)
    for item in args.texture_weights:
        name, _, value = item.partition('=')
        if name not in tl.GROUP_KINDS:
            parser.error(f'unknown texture group {name!r}; choose from {", ".join(tl.GROUP_KINDS)}')
        weights[name] = float(value)
    return Texture(
        frontend=tl.make_frontend(texture_args),
        statistics=tl.make_statistics(args.texture_stats),
        kinds=tl.GROUP_KINDS,
        weights=weights)


def texture_arrays(texture: Texture) -> dict:
    """
    The texture front end's large arrays, passed to the jitted step as
    arguments, not closed over (closed-over arrays are embedded in the
    compiled program as constants; see `jax_sound_texture_loss.py`)
    """
    if texture is None:
        return {}
    from jax_sound_texture_loss import frontend_arrays
    return frontend_arrays(texture.frontend)

def blur_levels(grid: jnp.ndarray, blur: str, mass_preserving: bool) -> list:
    """
    grid: (n_frames, n_features).  The grid, then gaussian blurs with std 1,
    2, 4 ... along time (up to a quarter of the frames) and/or features (up
    to a quarter of them), capped separately, as in
    `scalar_jax.spectrogram_blur_levels`, but zero-padded on both axes
    """
    n_frames, n_features = grid.shape
    n_time = int(np.log2(n_frames)) - 1 if blur in ('both', 'time') else 0
    n_freq = int(np.log2(n_features)) - 1 if blur in ('both', 'freq') else 0
    total = grid.sum()
    levels = [grid]
    for i in range(max(n_time, n_freq)):
        y = grid
        if n_time:
            y = gaussian_blur(y, 2.0 ** min(i, n_time - 1), 0, circular=False)
        if n_freq:
            y = gaussian_blur(y, 2.0 ** min(i, n_freq - 1), 1, circular=False)
        if mass_preserving:
            y = y * (total / (y.sum() + 1e-12))
        levels.append(y)
    return levels


def make_level_losses(args):
    def compress(g):
        return jnp.log1p(g / args.log_floor) if args.compression == 'log' else g

    def level_losses(recon_grid: jnp.ndarray, target_grid: jnp.ndarray) -> jnp.ndarray:
        """(n_levels,): each level's L1, relative to the target's"""
        r = blur_levels(compress(recon_grid), args.blur, args.mass_preserving)
        t = blur_levels(compress(target_grid), args.blur, args.mass_preserving)
        return jnp.stack([jnp.abs(a - b).sum() / (jnp.abs(b).sum() + 1e-8) for a, b in zip(r, t)])

    return level_losses


# ---------------------------------------------------------------------------
# model

def rms_norm(x: jnp.ndarray, epsilon: float = 1e-6) -> jnp.ndarray:
    return x / jnp.sqrt(jnp.mean(x ** 2, axis=-1, keepdims=True) + epsilon)


class Encoder(eqx.Module):
    project: eqx.nn.Conv1d
    downs: list
    out: eqx.nn.Linear

    def __init__(self, n_features: int, n_frames: int, channels: int, latent_dim: int, key):
        n_down = int(np.log2(n_frames))
        keys = jax.random.split(key, n_down + 2)
        self.project = eqx.nn.Conv1d(n_features, channels, 3, padding=1, key=keys[0])
        self.downs = [
            eqx.nn.Conv1d(channels, channels, 4, stride=2, padding=1, key=k) for k in keys[1:-1]]
        self.out = eqx.nn.Linear(channels, latent_dim, key=keys[-1])

    def __call__(self, grid: jnp.ndarray) -> jnp.ndarray:
        """grid: (n_frames, n_features) -> (latent_dim,)"""
        h = jnp.log1p(grid.T / ENCODER_FLOOR)
        h = jax.nn.leaky_relu(self.project(h), 0.2)
        for down in self.downs:
            h = jax.nn.leaky_relu(down(h), 0.2)
        return self.out(h[:, 0])


class TreeLayer(eqx.Module):
    """
    One node vector -> K child vectors, K raw (pre-squashing) shifts and K
    raw (pre-squashing) log-gain changes
    """
    mlp: eqx.nn.MLP
    branching: int = eqx.field(static=True)
    dim: int = eqx.field(static=True)

    def __init__(self, dim: int, branching: int, width: int, shift_bias: np.ndarray, key):
        mlp = eqx.nn.MLP(dim, branching * (dim + 2), width_size=width, depth=2,
                         activation=lambda x: jax.nn.leaky_relu(x, 0.2), key=key)
        # shift and gain outputs start (nearly) at their biases: shifts tile
        # time, and gains change nothing
        last = mlp.layers[-1]
        rows = slice(branching * dim, None)
        bias = jnp.concatenate([jnp.asarray(shift_bias, jnp.float32), jnp.zeros(branching)])
        mlp = eqx.tree_at(lambda m: m.layers[-1].weight, mlp, last.weight.at[rows].multiply(0.1))
        mlp = eqx.tree_at(lambda m: m.layers[-1].bias, mlp, last.bias.at[rows].set(bias))
        self.mlp = mlp
        self.branching = branching
        self.dim = dim

    def __call__(self, v: jnp.ndarray):
        out = self.mlp(v)
        k, d = self.branching, self.dim
        children = rms_norm(out[:k * d].reshape(k, d))
        return children, out[k * d:k * d + k], out[k * d + k:]


def initial_shift_biases(n_layers: int, branching: int, decay: float) -> list:
    """
    Biases for each layer's raw shifts so that, at init, the leaves tile the
    segment: child k of a node at layer l (0-based) sits at its parent's
    position + ((k + 0.5) / K - 0.5) * K ** -l, i.e. the centres of a K-ary
    split of the parent's cell (layer 0: the cells' centres themselves)
    """
    k = np.arange(branching)
    biases = []
    for layer in range(n_layers):
        if layer == 0:
            p = (k + 0.5) / branching
            biases.append(np.log(p / (1 - p)))
        else:
            offset = ((k + 0.5) / branching - 0.5) * branching ** -layer
            biases.append(np.arctanh(np.clip(offset / decay ** layer, -0.99, 0.99)))
    return biases


class TreeDecoder(eqx.Module):
    root: eqx.nn.Linear
    root_gain: eqx.nn.Linear
    layers: list
    to_weights: eqx.nn.Linear
    dictionary: jnp.ndarray
    n_samples: int = eqx.field(static=True)
    decay: float = eqx.field(static=True)
    gain_range: float = eqx.field(static=True)
    gain_decay: float = eqx.field(static=True)

    def __init__(
            self, latent_dim: int, dim: int, n_layers: int, branching: int, width: int, decay: float,
            gain_range: float, gain_decay: float, initial_amplitude: float,
            n_atoms: int, atom_size: int, n_samples: int, key):
        k_root, k_gain, k_layers, k_weights, k_dict = jax.random.split(key, 5)
        self.root = eqx.nn.Linear(latent_dim, dim, key=k_root)
        root_gain = eqx.nn.Linear(latent_dim, 1, key=k_gain)
        root_gain = eqx.tree_at(lambda l: l.weight, root_gain, root_gain.weight * 0.1)
        self.root_gain = eqx.tree_at(
            lambda l: l.bias, root_gain, jnp.full((1,), np.log(initial_amplitude), jnp.float32))
        self.layers = [
            TreeLayer(dim, branching, width, bias, k)
            for bias, k in zip(initial_shift_biases(n_layers, branching, decay),
                               jax.random.split(k_layers, n_layers))]
        # (events are normalized, so the weights' scale doesn't matter)
        self.to_weights = eqx.nn.Linear(dim, n_atoms, key=k_weights)
        self.dictionary = gamma_noise_dictionary(k_dict, n_atoms, atom_size)
        self.n_samples = n_samples
        self.decay = decay
        self.gain_range = gain_range
        self.gain_decay = gain_decay

    @property
    def atom_size(self) -> int:
        return self.dictionary.shape[-1]

    def tree(self, z: jnp.ndarray):
        """
        z: (latent_dim,) -> leaf vectors (n_leaves, dim), leaf positions
        (n_leaves,) as fractions of the segment, leaf log amplitudes
        (n_leaves,), and every layer's (positions, log amplitudes)
        """
        v = rms_norm(self.root(z))[None]
        positions = jnp.zeros(1)
        log_amps = self.root_gain(z)                         # (1,)
        per_layer = []
        for layer_index, layer in enumerate(self.layers):
            children, raw_shift, raw_gain = jax.vmap(layer)(v)    # (P, K, dim), (P, K), (P, K)
            if layer_index == 0:
                p = jax.nn.sigmoid(raw_shift)
            else:
                p = positions[:, None] + self.decay ** layer_index * jnp.tanh(raw_shift)
            g = log_amps[:, None] + self.gain_range * self.gain_decay ** layer_index * jnp.tanh(raw_gain)
            v = children.reshape(-1, children.shape[-1])
            positions = p.reshape(-1)
            log_amps = g.reshape(-1)
            per_layer.append((positions, log_amps))
        return v, positions, log_amps, per_layer

    def render(self, z: jnp.ndarray, phase: jnp.ndarray) -> Tuple[jnp.ndarray, list]:
        """
        z: (latent_dim,) -> (n_samples,), and every layer's (positions, log
        amplitudes)
        """
        leaves, positions, log_amps, per_layer = self.tree(z)
        weights = jax.vmap(self.to_weights)(leaves)          # (n_leaves, n_atoms)
        dictionary = self.dictionary

        # --alternate: hold one half of the decoder still
        hold_content = phase == PHASE_POSITIONS
        positions = jnp.where(phase == PHASE_CONTENT, jax.lax.stop_gradient(positions), positions)
        weights = jnp.where(hold_content, jax.lax.stop_gradient(weights), weights)
        dictionary = jnp.where(hold_content, jax.lax.stop_gradient(dictionary), dictionary)

        n, a = self.n_samples, self.atom_size
        length = n + 2 * a
        # unit-norm shapes, scaled by their leaves' amplitudes
        shapes = weights @ dictionary                        # (n_leaves, atom_size)
        shapes = shapes / (jnp.linalg.norm(shapes, axis=-1, keepdims=True) + 1e-8)
        events = jnp.fft.rfft(shapes * jnp.exp(log_amps)[:, None], n=length)   # (n_leaves, n_bins)
        onsets = a + positions * n
        k = jnp.arange(events.shape[-1])
        ramps = jnp.exp(-2j * jnp.pi * k[None, :] * onsets[:, None] / length)
        audio = jnp.fft.irfft((events * ramps).sum(axis=0), n=length)
        return audio[a:a + n], per_layer


class HierarchicalAutoencoder(eqx.Module):
    encoder: Encoder
    decoder: TreeDecoder


def build_model(args, n_features: int, key) -> HierarchicalAutoencoder:
    k_enc, k_dec = jax.random.split(key)
    n_frames = args.n_samples // args.hop
    return HierarchicalAutoencoder(
        encoder=Encoder(n_features, n_frames, args.channels, args.latent_dim, k_enc),
        decoder=TreeDecoder(
            latent_dim=args.latent_dim, dim=args.node_dim, n_layers=args.n_layers,
            branching=args.branching, width=args.mlp_width, decay=args.shift_decay,
            gain_range=args.gain_range, gain_decay=args.gain_decay,
            initial_amplitude=args.initial_amplitude or 64 / np.sqrt(args.branching ** args.n_layers),
            n_atoms=args.n_atoms, atom_size=args.atom_size, n_samples=args.n_samples, key=k_dec))


# ---------------------------------------------------------------------------
# training

def make_compute_loss(args, represent, texture: Texture = None):
    """
    Returns `compute_loss(model, batch, phase, arrays)`; `arrays` are the
    texture front end's (see `texture_arrays`), or empty
    """
    level_losses = make_level_losses(args)

    def texture_losses(recon: jnp.ndarray, batch: jnp.ndarray, arrays: dict) -> dict:
        """{group: its comparison, averaged over the batch}"""
        fe = texture.frontend._replace(**arrays)
        statistics = jax.vmap(lambda x: texture.statistics(fe, x))
        from jax_sound_texture_loss import group_loss
        target, synth = jax.lax.stop_gradient(statistics(batch)), statistics(recon)
        return {
            g: jax.vmap(lambda a, b: group_loss(texture.kinds[g], a, b))(synth[g], target[g]).mean()
            for g in target}

    def compute_loss(model: HierarchicalAutoencoder, batch: jnp.ndarray, phase: jnp.ndarray, arrays: dict):
        target_grids = jax.lax.stop_gradient(jax.vmap(represent)(batch))
        latents = jax.vmap(model.encoder)(target_grids)
        recon, per_layer = jax.vmap(lambda z: model.decoder.render(z, phase))(latents)
        aux = dict(recon=recon, target_grid=target_grids[0],
                   positions=[p[0] for p, _ in per_layer], log_amps=[g[0] for _, g in per_layer])
        if texture is not None:
            groups = texture_losses(recon, batch, arrays)
            # the grid is only for the encoder and for monitoring
            aux.update(groups=groups, recon_grid=jax.lax.stop_gradient(represent(recon[0])))
            return sum(texture.weights.get(g, 1.) * v for g, v in groups.items()), aux
        recon_grids = jax.vmap(represent)(recon)
        per_level = jax.vmap(level_losses)(recon_grids, target_grids).mean(axis=0)
        aux.update(per_level=per_level, recon_grid=recon_grids[0])
        return per_level.mean(), aux

    return compute_loss


def phase_schedule(alternate: int):
    """The phase for step i: always both, or positions / content in turn"""
    if alternate <= 0:
        return lambda i: PHASE_BOTH
    return lambda i: PHASE_POSITIONS if (i // alternate) % 2 == 0 else PHASE_CONTENT


def positions_image(positions, log_amps, n_frames: int) -> np.ndarray:
    """
    (n_frames, n_layers): for each layer, the amplitudes of the nodes that
    start in each frame, relative to the layer's loudest node
    """
    image = np.zeros((n_frames, len(positions)), dtype=np.float32)
    for layer, (p, g) in enumerate(zip(positions, log_amps)):
        frames = np.floor(np.asarray(p) * n_frames).astype(int)
        amps = np.exp(np.asarray(g) - np.max(g))
        keep = (frames >= 0) & (frames < n_frames)
        np.add.at(image[:, layer], frames[keep], amps[keep])
    return image / max(image.max(), 1e-12)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=['train', 'overfit'], required=True)
    parser.add_argument('--batch-size', type=int, default=2, help='ignored in overfit mode')
    parser.add_argument('--n-samples', type=int, default=2 ** 17)
    parser.add_argument('--samplerate', type=int, default=22050)
    parser.add_argument('--hop', type=int, default=256, help='frame size, in samples, of either representation')

    group = parser.add_argument_group('representation')
    group.add_argument('--representation', choices=['gammatone', 'stft', 'texture'], default='gammatone',
                       help="what the loss compares; 'texture' is not a grid (the encoder hears the gammatone grid)")
    group.add_argument('--n-channels', type=int, default=64, help='gammatone channels, ERB-spaced')
    group.add_argument('--low-hz', type=float, default=40.)
    group.add_argument('--high-hz', type=float, default=10000., help='clipped to 95%% of Nyquist')
    group.add_argument('--min-band-size', type=int, default=512,
                       help='the lowest octave band, in samples; at least the number of frames')
    group.add_argument('--skirt', type=float, default=3.,
                       help="bandwidths a channel's centre must clear its band's Nyquist by")
    group.add_argument('--grid-exponent', type=float, default=1.,
                       help='gammatone envelopes, averaged per frame: 1 magnitude, 2 power')
    group.add_argument('--window', type=int, default=2048, help='stft only')
    group.add_argument('--texture-stats', nargs='+', default=['mcdermott2009'],
                       choices=['mcdermott2009', 'gram', 'scattering', 'asymmetry', 'harmonic'],
                       help="texture only: jax_sound_texture_loss.py's statistic families")
    group.add_argument('--texture-weights', nargs='*', default=[], metavar='GROUP=WEIGHT',
                       help="texture only: override jax_sound_texture_loss.py's per-group weights")

    group = parser.add_argument_group('loss')
    group.add_argument('--blur', choices=['both', 'time', 'freq', 'none'], default='both',
                       help='which axes the loss levels blur (not texture)')
    group.add_argument('--mass-preserving', action=argparse.BooleanOptionalAction, default=True,
                       help='rescale each blurred level to the unblurred total (undo edge leakage)')
    group.add_argument('--compression', choices=['none', 'log'], default='none')
    group.add_argument('--log-floor', type=float, default=1e-3, help='--compression log: log1p(x / floor)')
    group.add_argument('--alternate', type=int, default=0,
                       help='alternate positions-only and content-only decoder updates every this many '
                            'steps, starting with positions; 0 (default) updates both')

    group = parser.add_argument_group('model')
    group.add_argument('--channels', type=int, default=128, help='encoder conv channels')
    group.add_argument('--latent-dim', type=int, default=128)
    group.add_argument('--node-dim', type=int, default=64, help="tree nodes' vectors")
    group.add_argument('--mlp-width', type=int, default=256)
    group.add_argument('--n-layers', type=int, default=6, help='tree depth; there are branching ** n_layers events')
    group.add_argument('--branching', type=int, default=2)
    group.add_argument('--shift-decay', type=float, default=0.5,
                       help="layer l's shift range (relative to its parent), l >= 2: +- decay ** (l - 1)")
    group.add_argument('--n-atoms', type=int, default=512)
    group.add_argument('--atom-size', type=int, default=8192)
    group.add_argument('--gain-range', type=float, default=1.,
                       help="the first layer's log-amplitude change (relative to the root's), at most +- this")
    group.add_argument('--gain-decay', type=float, default=1.,
                       help="layer l's log-amplitude range: +- gain_range * gain_decay ** (l - 1)")
    group.add_argument('--initial-amplitude', type=float, default=None,
                       help="every leaf's amplitude (unit-norm event's scale) at init; "
                            "default 64 / sqrt(n_leaves)")

    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--collection', type=str, default='jax_hierarchical.sqlite')
    parser.add_argument('--collection-size-limit-mb', type=float, default=2048, help='0 for no limit')
    parser.add_argument('--port', type=int, default=9997)
    parser.add_argument('--save-path', type=str, default=None)
    parser.add_argument('--save-every', type=int, default=500)
    return parser


def validate_args(parser, args):
    n = args.n_samples
    if n & (n - 1):
        parser.error('--n-samples must be a power of two')
    if n % args.hop or (n // args.hop) & (n // args.hop - 1):
        parser.error('--n-samples / --hop must be a power of two (the encoder halves the frames to one)')
    if args.representation in ('gammatone', 'texture'):
        if args.min_band_size < n // args.hop or n % args.min_band_size:
            parser.error('--min-band-size must divide --n-samples and be at least --n-samples / --hop')
        if (n // args.min_band_size) & (n // args.min_band_size - 1):
            parser.error('--n-samples / --min-band-size must be a power of two')
    if args.branching < 1 or args.n_layers < 1:
        parser.error('--branching and --n-layers must be >= 1')


def main():
    parser = build_parser()
    args = parser.parse_args()
    validate_args(parser, args)

    size_limit_mb = args.collection_size_limit_mb if args.collection_size_limit_mb > 0 else None
    collection = SqliteCollection(path=args.collection, size_limit_mb=size_limit_mb)
    orig_audio, recon_audio = loggers(
        ['orig', 'recon'], 'audio/wav', lambda x: encode_audio(x, samplerate=args.samplerate), collection)
    # (no name may be a prefix of another: see the conjure notes)
    input_grid, output_grid, positions_logger = loggers(
        ['inputgrid', 'outputgrid', 'positions'],
        SupportedContentType.Spectrogram.value,
        lambda x: x,
        collection,
        NumpySerializer(),
        NumpyDeserializer())
    serve_conjure(
        [orig_audio, recon_audio, input_grid, output_grid, positions_logger],
        port=args.port,
        n_workers=1,
        web_components_version='0.0.101')

    represent = make_representation(args)
    texture = make_texture(args, parser) if args.representation == 'texture' else None
    arrays = texture_arrays(texture)
    n_features = jax.eval_shape(represent, jax.ShapeDtypeStruct((args.n_samples,), jnp.float32)).shape[-1]
    n_frames = args.n_samples // args.hop

    model = build_model(args, n_features, jax.random.key(args.seed))
    optimizer = optax.apply_if_finite(
        optax.chain(optax.clip(0.5), optax.adam(args.lr)), max_consecutive_errors=100)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))
    compute_loss = make_compute_loss(args, represent, texture)
    phase_of = phase_schedule(args.alternate)

    @eqx.filter_jit
    def train_step(model, opt_state, batch, phase, arrays):
        (loss, aux), grads = eqx.filter_value_and_grad(compute_loss, has_aux=True)(model, batch, phase, arrays)
        updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_array))
        return eqx.apply_updates(model, updates), opt_state, loss, aux

    n_leaves = args.branching ** args.n_layers
    print(f'jax backend: {jax.default_backend()}  representation {args.representation} '
          f'({n_frames} frames x {n_features} features)  {n_leaves} events of {args.atom_size} samples')

    stream = batch_stream(args.mode, args.batch_size, args.n_samples, args.samplerate)
    for i, batch in zip(itertools.count(), stream):
        phase = phase_of(i)
        model, opt_state, loss, aux = train_step(model, opt_state, batch, jnp.asarray(phase), arrays)

        if args.save_path and i > 0 and i % args.save_every == 0:
            eqx.tree_serialise_leaves(args.save_path, model)

        orig_audio(max_norm(np.asarray(batch[0])))
        recon_audio(max_norm(np.asarray(aux['recon'][0])))
        for logger, grid in ((input_grid, aux['target_grid']), (output_grid, aux['recon_grid'])):
            g = np.asarray(grid)
            logger(g / (g.max() + 1e-12))
        positions_logger(positions_image(aux['positions'], aux['log_amps'], n_frames))

        if texture is not None:
            parts = '  '.join(f'{g} {float(v):.3g}' for g, v in aux['groups'].items())
        else:
            levels = np.asarray(aux['per_level'])
            parts = f'levels fine {levels[0]:.3f} coarse {levels[-1]:.3f}'
        leaves = np.asarray(aux['positions'][-1])
        audible = np.mean((leaves > -args.atom_size / args.n_samples) & (leaves < 1))
        amps_db = 20 * np.asarray(aux['log_amps'][-1]) / np.log(10)
        print(f'{i} loss {float(loss):.4f}  {parts}'
              f'  phase {PHASE_NAMES[phase]}  leaf onsets: spread {leaves.std():.3f}'
              f'  audible {audible:.2f}  leaf gain (dB) median {np.median(amps_db):.1f}'
              f' range {amps_db.min():.1f}..{amps_db.max():.1f}', flush=True)


if __name__ == '__main__':
    main()
