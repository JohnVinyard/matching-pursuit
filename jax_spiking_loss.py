"""
A spiking auditory-nerve loss, in jax, starting with population (level)
coding, tested by overfitting raw samples to a single target.

The torch `SpikingModel` (spiking.py) encodes *place* (a gammatone channel)
and *periodicity* (spike-train spectra over short windows), but its spikes
are `normalized > 0`: one binary unit per channel and sample, so loudness is
thrown away.  Here every channel gets a population of fibers instead.

Everything is causal: no activation depends on later input, exactly
(bit for bit), not just up to round-off.  The filters are recursive, the
spike process is a forward scan, and pooled or framed features depend only
on samples up to the end of their frame.

Front end
---------
    x -> gammatone bank (ERB-spaced; a cascade of complex one-pole filters,
         computed in causal blocks)
      -> half-wave rectify
      -> inner-hair-cell lowpass (`--ihc-cutoff-hz`; phase locking fades
         above it, as in the real IHC)
      -> level L(c, t) in dBFS

Population (level) coding
-------------------------
Each channel has `--n-fibers` fibers whose thresholds are evenly spaced over
[`--min-db`, `--max-db`] (cf. high/medium/low spontaneous-rate fibers, whose
thresholds stagger across the dynamic range).  Fiber k's drive is

    p(c, k, t) = p_spont + (p_max - p_spont) * sigmoid((L(c, t) - theta_k) / slope)

so a louder sound recruits more fibers (and, through the filters' skirts,
more channels).  `p_max` and `p_spont` are given as rates in Hz.

History (onsets)
----------------
p then passes through two history-dependent stages, in one forward scan:
    * synaptic adaptation (`--adapt-ms`, `--adapt-ratio`): a transmitter
      reservoir, drained by release and refilling slowly, so firing peaks at
      onsets and settles to 1 / --adapt-ratio of that for a sustained sound
      at saturation.  This is what makes pre-echo (energy before an onset,
      which meets unadapted fibers) cost more than an equal post-echo (which
      meets depleted ones), as it does perceptually; a time-symmetric
      spectrogram loss scores the two identically (see --mode probe).
    * refractoriness (`--refractory-ms` dead time, `--relative-ms`
      recovery): a fiber that just fired can't, then gradually can again.
      It caps instantaneous rates (~1/dead time) and regularizes spike timing.

`--population expected` compares expected firing (refractoriness by a mean-
field approximation, which runs ~10% above the sampled rate).
`--population sampled` draws spikes, with shared or independent uniforms
(`--noise`), and gradients through either a straight-through estimator or a
binary-concrete relaxation (`--estimator`).

Rates are compared pooled over `--population-pool-ms` blocks (the rate
code).  Sample by sample (0), the comparison is phase-sensitive below the IHC
cutoff: a 1 ms shift of a music clip costs almost as much as silence.

Things worth knowing before reading the results
-----------------------------------------------
    * With sharp sigmoids (and no history), the fibers that disagree between
      target and reconstruction are exactly those whose thresholds lie
      between the two levels, so the per-fiber L1 is |L_target - L_synth| /
      threshold spacing: an L1 in dB, clipped to the population's dynamic
      range.  The mean-field population is, in effect, a log-compressed,
      range-limited envelope; log-mel gets much of the same benefit.
    * Sampling with *shared* uniforms (`--noise shared`; common random
      numbers) makes E|s_t - s_r| = |p_t - p_r| and E[AND] / E[OR] =
      sum min / sum max, so without history the sampled loss is an unbiased,
      noisier estimate of the expected one.  With *independent* uniforms,
      E|s_t - s_r| = p_t + p_r - 2 p_t p_r, which is minimized at p_r in
      {0, 1}, not at p_t.  (With the straight-through estimator the
      *gradient* is linear in the spikes, so its expectation doesn't depend
      on the coupling; the bias shows up with `--estimator concrete`.)
    * Distances have zero gradient wherever target and synthesis agree (see
      `distance`); jax's conventions at ties otherwise push silent fibers up.

Losses
------
    `--distance l1`       mean |a - b| over fibers, channels and samples
    `--distance jaccard`  1 - sum min(a, b) / sum max(a, b); for spikes, 1 -
                          |AND| / |OR| (the "intersection" of firing fibers)
    `--periodicity-weight` (default 0, off) adds a periodicity term on each
    channel's population count (the PSTH, or NAP), either
      `--periodicity spectrum`: the torch model's |rfft| of overlapping
          windows, top-k sparsified on the way forward (`--periodicity-k`, 0
          for dense), dense on the way back; or
      `--periodicity sai`: a stabilized auditory image (Patterson's AIM, see
          acousticscale.org): strobes at local maxima (every spike, when
          sampled) add the preceding `--sai-max-lag-ms` of activity to a
          decaying image, normalized per frame by lag 0 (plus a fixed floor,
          `--sai-floor`, so near-silent frames fade out rather than being
          scaled up), so it describes temporal regularity (periodic vs.
          noisy) and not level.  Noisy with sampled spikes: a few spikes per
          frame make a sparse interval histogram.

Diagnostics, outside the loss: the error in channel levels (RMS over
`--diag-frame` samples, in dB, where the target is within the population's
range) and in overall RMS.

--mode vae
---------
Is the loss perceptually preferable to an STFT when the model is far too
small to fit either?  Trains one small VAE (`jax_mp_pointcloud_vae.VAE`) per
`--losses` entry on MusicNet, every one from the same initial weights on the
same batches, so the reconstructions (`recon<loss>`) and prior samples
(`prior<loss>`) can be A/B'd directly.  Each recon loss is divided by its
value at initialization, so `--kl-weight` and gradient clipping mean the same
thing for each.  The log prints every model under every loss (as a fraction
of its value at init, on the current training batch) and its output RMS
relative to the input's.  Audio is peak-normalized for listening.

--mode probe
------------
Scores pairs that sound the same (another take of the same noise, scrambled
harmonic phases, a 1 ms shift) and pairs that don't (-6 dB, +3% pitch,
pre- and post-echo, a softened attack) under the spiking loss, as
configured, and under stft, multiband and mel, each as a fraction of the
distance to silence.  Quick (seconds), so it's the place to try settings.

Usage
-----
    python jax_spiking_loss.py --mode probe --periodicity-weight 1 --periodicity sai
    python jax_spiking_loss.py --mode vae --losses spiking mel stft
    python jax_spiking_loss.py --mode vae                        # spiking vs. stft
    python jax_spiking_loss.py --mode vae --losses spiking stft multiband mel
    python jax_spiking_loss.py                                   # expected, l1
    python jax_spiking_loss.py --population sampled --noise shared
    python jax_spiking_loss.py --population sampled --noise independent
    python jax_spiking_loss.py --target-gain-db -30 --init-rms-db -10

Listen at http://localhost:<--port>.  Synthesis is logged without
normalization (clipped to [-1, 1]), so level is audible.
"""
import argparse
import itertools
import time
from typing import Dict, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from conjure import SqliteCollection, SupportedContentType, NumpySerializer, NumpyDeserializer, loggers, serve_conjure
from conjure.logger import encode_audio

from hyper_rnn import batch_stream, make_loss_func, max_norm, stft
from jax_sound_texture_loss import GAMMATONE_B_PER_SPACING, erb_number_to_hz, hz_to_erb_number, next_pow2

DB_FLOOR = -140.


# ---------------------------------------------------------------------------
# front end

class Frontend(NamedTuple):
    samplerate: int
    centres_hz: np.ndarray
    # (n_channels,), complex: each channel's gammatone pole (a cascade of
    # GAMMATONE_ORDER identical one-pole filters)
    cochlear: jnp.ndarray
    # (), real: the IHC lowpass's pole, or None
    ihc: jnp.ndarray
    # (n_fibers,), dBFS
    thresholds: jnp.ndarray
    slope_db: float
    p_spont: float
    p_max: float
    # synaptic adaptation: recovery per sample (1 / tau), and depletion per
    # unit of firing probability; 0 disables
    adapt_recovery: float
    adapt_depletion: float
    # refractoriness: recovery per sample (1 / tau), and the recovery level
    # that ends the absolute (dead) period; recovery 0 disables
    refr_recovery: float
    refr_dead_level: float
    # the SAI's lag-0 value for a reference tone (see `with_sai_reference`);
    # a fixed constant, so normalizing by it keeps the image causal
    sai_reference: float = 1.
    # (n_channels, taps), real: --filterbank fir's impulse responses (the
    # torch model's), used in place of `cochlear`; None for recursive
    fir: jnp.ndarray = None
    # --bands octave: the band-split lowpass (odd length, linear phase), and
    # per band (lowest first), its size and the scalar fields that depend on
    # the band's sample rate (samplerate, p_max, p_spont, history)
    band_lowpass: np.ndarray = None
    bands: tuple = ()


ARRAYS = ('cochlear', 'ihc', 'thresholds', 'fir')

SCALES = {
    'erb': (hz_to_erb_number, erb_number_to_hz),
    'linear': (lambda f: np.asarray(f, float), lambda c: np.asarray(c, float)),
    'geometric': (np.log, np.exp),
}


def fir_gammatones(centres_hz: np.ndarray, taps: int, sr: int) -> np.ndarray:
    """
    The torch SpikingModel's bank, exactly: scipy's 4th-order FIR gammatones
    (bandwidth 1.019 ERB of each centre), truncated to `taps`, max-normalized
    (modules/gammatone.py) and then unit (L2) normalized (spiking.py)
    """
    from scipy.signal import gammatone
    bank = np.stack([gammatone(f, 'fir', order=4, numtaps=taps, fs=sr)[0] for f in centres_hz])
    bank = bank / np.abs(bank).max(axis=-1, keepdims=True)
    bank = bank / (np.linalg.norm(bank, axis=-1, keepdims=True) + 1e-8)
    return bank.astype(np.float32)


def make_frontend(args) -> Frontend:
    sr, n = args.samplerate, args.n_samples
    # scipy's FIR gammatone needs centres below Nyquist; torch's go to 11 kHz
    high_hz = min(args.high_hz, (0.999 if args.filterbank == 'fir' else 0.95) * sr / 2)
    to_scale, from_scale = SCALES[args.spacing]
    lo, hi = to_scale(args.low_hz), to_scale(high_hz)
    centres = np.linspace(lo, hi, args.n_channels)
    spacing = (hi - lo) / (args.n_channels - 1)
    centres_hz = from_scale(centres)
    spacing_hz = from_scale(centres + spacing / 2) - from_scale(centres - spacing / 2)
    bandwidths = GAMMATONE_B_PER_SPACING * spacing_hz
    cochlear = np.exp((-2 * np.pi * bandwidths + 2j * np.pi * centres_hz) / sr).astype(np.complex64)
    fir = fir_gammatones(centres_hz, args.fir_taps, sr) if args.filterbank == 'fir' else None

    ihc = None
    if args.ihc_cutoff_hz > 0:
        ihc = np.float32(np.exp(-2 * np.pi * args.ihc_cutoff_hz / sr))

    return Frontend(
        samplerate=sr,
        centres_hz=centres_hz,
        cochlear=jnp.asarray(cochlear),
        ihc=None if ihc is None else jnp.asarray(ihc),
        thresholds=jnp.linspace(args.min_db, args.max_db, args.n_fibers),
        slope_db=args.slope_db,
        p_spont=args.spont_rate_hz / sr,
        p_max=args.max_rate_hz / sr,
        **history_parameters(args),
        fir=None if fir is None else jnp.asarray(fir),
        **band_parameters(args),
    )


def rate_dependent(args, rate: float) -> dict:
    """The Frontend's scalar fields that depend on the sample rate"""
    a = argparse.Namespace(**{**vars(args), 'samplerate': rate,
                              'max_rate_hz': min(args.max_rate_hz, rate),
                              'spont_rate_hz': min(args.spont_rate_hz, rate)})
    return dict(samplerate=rate, p_max=a.max_rate_hz / rate, p_spont=a.spont_rate_hz / rate,
                **history_parameters(a))


def band_parameters(args) -> dict:
    """--bands octave: see `split_bands`"""
    if args.bands == 'none':
        return {}
    from scipy.signal import firwin
    n, size = args.n_samples, args.min_band_size
    sizes = []
    while size <= n:
        sizes.append(size)
        size *= 2
    if not sizes or sizes[-1] != n:
        raise SystemExit('--bands octave: --n-samples must be --min-band-size times a power of 2')
    if args.band_taps % 2 == 0:
        raise SystemExit('--band-taps must be odd (a whole-sample delay for the complementary highpass)')
    # cutoff at a quarter of the rate: the bottom of each band's top octave
    lowpass = firwin(args.band_taps, 0.5, window=('kaiser', 8.)).astype(np.float32)
    bands = tuple(dict(size=s, **rate_dependent(args, args.samplerate * s / n)) for s in sizes)
    return dict(band_lowpass=lowpass, bands=bands)


def band_frontend(fe: Frontend, i: int) -> Frontend:
    if not fe.bands:
        return fe
    fields = dict(fe.bands[i])
    del fields['size']
    return fe._replace(**fields)


def history_parameters(args) -> dict:
    sr = args.samplerate
    p_max = args.max_rate_hz / sr
    out = dict(adapt_recovery=0., adapt_depletion=0., refr_recovery=0., refr_dead_level=0.)
    if args.adapt_ms > 0:
        tau = args.adapt_ms * sr / 1000
        # at a constant p, the reservoir settles at q = 1 / (1 + depletion * p * tau),
        # so at p_max the onset response is --adapt-ratio times the steady state
        depletion = (args.adapt_ratio - 1) / (p_max * tau)
        if 1 / tau + depletion * p_max > 1:
            raise SystemExit(f'--adapt-ratio is too large for --adapt-ms at {sr:.0f} Hz (the reservoir would '
                             f'go negative; with --bands octave, the lowest band\'s rate counts)')
        out.update(adapt_recovery=1 / tau, adapt_depletion=depletion)
    if args.refractory_ms > 0 or args.relative_ms > 0:
        tau = max(args.relative_ms, 1e-3) * sr / 1000
        recovery = 1 - np.exp(-1 / tau)
        dead = args.refractory_ms * sr / 1000
        out.update(refr_recovery=float(recovery), refr_dead_level=float(1 - (1 - recovery) ** dead))
    return out


GAMMATONE_ORDER = 4


FILTER_BLOCK = 128


def one_pole(x: jnp.ndarray, pole: jnp.ndarray) -> jnp.ndarray:
    """
    y[t] = (1 - |pole|) x[t] + pole * y[t - 1], along the last axis, from
    y[-1] = 0: unity gain at the pole's frequency.

    Computed in blocks of FILTER_BLOCK samples: within a block, a
    lower-triangular (causal) matrix of pole powers; across blocks, a short
    scan carries the state.  Every output is computed from inputs up to its
    own time only (later inputs meet exact zeros), so it's exactly causal
    even in floating point, where an FFT convolution mixes the future in at
    round-off level.  (An associative scan is too, but compiled ~10x slower.)

    x: (..., n); pole: broadcastable to x[..., :1], i.e. (..., 1)
    """
    n, b = x.shape[-1], FILTER_BLOCK
    total = -(-n // b) * b
    x = jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, total - n)])
    blocks = x.reshape(x.shape[:-1] + (total // b, b))            # (..., nb, b)

    pole = jnp.asarray(pole)[..., 0]                               # (...)
    gain = (1 - jnp.abs(pole)).astype(x.dtype)
    lags = np.arange(b)[:, None] - np.arange(b)[None, :]           # j - i
    log_pole = jnp.log(pole.astype(jnp.complex64))[..., None, None]
    powers = jnp.exp(jnp.maximum(lags, 0) * log_pole)
    if not jnp.iscomplexobj(x):
        powers = jnp.real(powers)
    toeplitz = jnp.where(lags >= 0, powers, 0).astype(x.dtype)     # (..., b, b)
    # full float32: the GPU's default matmul precision (TF32) is only ~1e-3
    local = jnp.einsum('...ji,...ki->...kj', toeplitz, blocks,
                       precision=jax.lax.Precision.HIGHEST) * gain[..., None, None]

    # state at the end of each block: Y_k = pole^b Y_{k-1} + local_k[-1]
    decay = jnp.exp(b * log_pole[..., 0, 0]).astype(x.dtype)
    ramp = jnp.exp((np.arange(b) + 1) * log_pole[..., 0]).astype(x.dtype)  # pole^(j + 1)
    if not jnp.iscomplexobj(x):
        decay, ramp = jnp.real(decay), jnp.real(ramp)

    def carry(state, last):
        state = decay * state + last
        return state, state
    ends = jnp.moveaxis(local[..., -1], -1, 0)                      # (nb, ...)
    _, states = jax.lax.scan(carry, jnp.zeros_like(ends[0]), ends)
    previous = jnp.concatenate([jnp.zeros_like(states[:1]), states[:-1]], axis=0)
    y = local + jnp.moveaxis(previous, 0, -1)[..., None] * ramp[..., None, :]
    return y.reshape(x.shape)[..., :n]


def causal_fir(x: jnp.ndarray, kernels: jnp.ndarray) -> jnp.ndarray:
    """
    (n,), (c, taps) -> (c, n): y[c, t] = sum_k kernels[c, k] x[t - k], by
    direct convolution (left zero-padded), so exactly causal
    """
    taps = kernels.shape[-1]
    lhs = jnp.pad(x, (taps - 1, 0))[None, None, :]
    rhs = kernels[:, None, ::-1]                    # conv is a correlation
    y = jax.lax.conv_general_dilated(lhs, rhs, (1,), 'VALID', precision=jax.lax.Precision.HIGHEST)
    return y[0]


def split_bands(fe: Frontend, x: jnp.ndarray) -> tuple:
    """
    --bands octave: a causal version of torch's `fft_frequency_decompose(x,
    --min-band-size)`.  Band sizes min, 2 min, ..., n (lowest first), each at
    its own sample rate (sr * size / n) and holding the top octave of that
    rate, [rate / 4, rate / 2], except the lowest, which holds everything
    below.  A pyramid: at each level, a linear-phase FIR lowpass at rate / 4;
    the band is the input (delayed to match) minus the lowpass, and the
    lowpass, decimated by 2, is the next level's input.

    Unlike torch's: causal (torch masks the whole clip's FFT); not a brick
    wall (aliasing near each band edge, from the decimation); each level
    delays by (taps - 1) / 2 of its own samples; and bands keep their true
    amplitude (torch's `norm='ortho'` irfft scales a band of `size` samples
    by sqrt(size / n), which its level-invariant spikes didn't notice, but
    absolute fiber thresholds would)
    """
    lowpass = jnp.asarray(fe.band_lowpass)[None]
    delay = (fe.band_lowpass.shape[0] - 1) // 2
    bands = []
    for _ in fe.bands[1:]:
        low = causal_fir(x, lowpass)[0]
        bands.append(jnp.pad(x, (delay, 0))[:x.shape[0]] - low)
        x = low[::2]
    bands.append(x)
    return tuple(bands[::-1])


def drive(fe: Frontend, x: jnp.ndarray) -> jnp.ndarray:
    """
    (n_channels, n): rectified, IHC-lowpassed basilar membrane motion.
    --filterbank recursive: complex gammatones, as a cascade of
    GAMMATONE_ORDER one-pole filters (impulse response ~ t^3 pole^t), so the
    output is (nearly) analytic, and its real part has unit gain at each
    centre frequency.  --filterbank fir: torch's real FIR gammatones
    """
    if fe.fir is not None:
        d = jax.nn.relu(causal_fir(x, fe.fir))
    else:
        z = jnp.broadcast_to(x.astype(jnp.complex64), fe.cochlear.shape + x.shape[-1:])
        for _ in range(GAMMATONE_ORDER):
            z = one_pole(z, fe.cochlear[:, None])
        d = jax.nn.relu(2 * jnp.real(z))
    if fe.ihc is not None:
        d = jax.nn.relu(one_pole(d, jnp.reshape(fe.ihc, (1, 1))))
    return d


def to_db(x: jnp.ndarray) -> jnp.ndarray:
    return 20 * jnp.log10(x + 10 ** (DB_FLOOR / 20))


def firing_probability(fe: Frontend, x: jnp.ndarray) -> jnp.ndarray:
    """(n_channels, n_fibers, n)"""
    level = to_db(drive(fe, x))
    recruited = jax.nn.sigmoid((level[:, None, :] - fe.thresholds[None, :, None]) / fe.slope_db)
    return fe.p_spont + (fe.p_max - fe.p_spont) * recruited


def encode(fe: Frontend, x: jnp.ndarray) -> tuple:
    """Firing probabilities, per band (lowest first; one band unless --bands octave)"""
    if not fe.bands:
        return (firing_probability(fe, x),)
    return tuple(firing_probability(band_frontend(fe, i), b) for i, b in enumerate(split_bands(fe, x)))


# ---------------------------------------------------------------------------
# spikes

def sample_spikes(p: jnp.ndarray, u: jnp.ndarray, estimator: str, temperature: float) -> jnp.ndarray:
    """Bernoulli(p) spikes, driven by uniforms `u`, with a gradient w.r.t. p"""
    hard = (u < p).astype(p.dtype)
    if estimator == 'st':
        return p + jax.lax.stop_gradient(hard - p)
    if estimator == 'concrete':
        eps = 1e-6
        logit_p = jnp.log(p + eps) - jnp.log1p(-p + eps)
        logit_u = jnp.log(u + eps) - jnp.log1p(-u + eps)
        return jax.nn.sigmoid((logit_p - logit_u) / temperature)
    if estimator == 'concrete-st':
        eps = 1e-6
        logit_p = jnp.log(p + eps) - jnp.log1p(-p + eps)
        logit_u = jnp.log(u + eps) - jnp.log1p(-u + eps)
        soft = jax.nn.sigmoid((logit_p - logit_u) / temperature)
        return soft + jax.lax.stop_gradient(hard - soft)
    raise ValueError(estimator)


def respond_history(fe: Frontend, p: jnp.ndarray, u, estimator: str, temperature: float) -> jnp.ndarray:
    """
    Firing probabilities -> spikes (`u` given: sampled with `estimator`) or
    expected firing (`u` None), through two history-dependent stages, both
    in one sequential (causal) lax.scan over samples:

    Synaptic adaptation (transmitter depletion), the main source of the
    auditory nerve's onset emphasis: a reservoir q (full, 1, at t = 0, so the
    clip's own start is an onset) is drained in proportion to the release
    p * q and refills toward 1 with time constant --adapt-ms:

        q[t + 1] = q[t] * (1 - recovery - depletion * p[t]) + recovery

    Deterministic in both --population modes: it models the synapse,
    upstream of the spikes.

    Refractoriness: each fiber has a recovery variable r, reset to 0 by a
    spike and recovering exponentially toward 1 (--relative-ms); it fires
    with probability p * q * R(r), where R is 0 for --refractory-ms (the dead
    time) and then rises to 1 as r does.  For expected firing, r tracks the
    expected recovery (a mean-field approximation, not exact).

    p, u: (n_channels, n_fibers, n) -> (n_channels, n_fibers, n)
    """
    sampled = u is not None
    adapting, refractory = bool(fe.adapt_recovery), bool(fe.refr_recovery)
    if not (adapting or refractory):
        return sample_spikes(p, u, estimator, temperature) if sampled else p
    dead = fe.refr_dead_level

    def step(state, inputs):
        q, r = state
        p_t, u_t = inputs
        hazard = p_t
        if adapting:
            hazard = hazard * q
            q = q * (1 - fe.adapt_recovery - fe.adapt_depletion * p_t) + fe.adapt_recovery
        if refractory:
            hazard = hazard * jax.nn.relu((r - dead) / (1 - dead))
        s = sample_spikes(hazard, u_t, estimator, temperature) if sampled else hazard
        if refractory:
            r = (1 - s) * (r + (1 - r) * fe.refr_recovery)
        return (q, r), s

    ps = jnp.moveaxis(p, -1, 0)
    us = jnp.moveaxis(u, -1, 0) if sampled else jnp.zeros_like(ps)
    ones = jnp.ones_like(ps[0])
    # rematerialize each step on the way back: only the carry is stored per
    # sample, not every intermediate (otherwise ~3 GB for a VAE batch)
    _, s = jax.lax.scan(jax.checkpoint(step), (ones, ones), (ps, us), unroll=16)
    return jnp.moveaxis(s, 0, -1)


def pool(x: jnp.ndarray, size: int) -> jnp.ndarray:
    """Mean over consecutive blocks of `size` along the last axis (zero-padded)"""
    if size <= 1:
        return x
    n = x.shape[-1]
    total = -(-n // size) * size
    x = jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, total - n)])
    return x.reshape(x.shape[:-1] + (-1, size)).mean(axis=-1)


def distance(name: str, a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """
    |a - b|, or 1 - sum min / sum max, with zero gradient wherever a == b.
    Ties are the common case with spikes, and jax's conventions there (d|x|/dx
    = 1 at 0; min / max split 0.5 / 0.5) make every fiber that's silent in
    both push its firing *up*.  Zero is the right subgradient: at a tie,
    moving either way increases the distance
    """
    tie = a == b
    if name == 'l1':
        return jnp.where(tie, 0., jnp.abs(a - b)).mean()
    if name == 'jaccard':
        held = jax.lax.stop_gradient(a)
        both = jnp.where(tie, held, jnp.minimum(a, b))
        either = jnp.where(tie, held, jnp.maximum(a, b))
        return 1 - both.sum() / (either.sum() + 1e-8)
    raise ValueError(name)


def population_count(s: jnp.ndarray) -> jnp.ndarray:
    """
    (n_channels, n_fibers, n) -> (n_channels, n), each channel's PSTH.  A
    contraction rather than `.sum(axis=1)`: under grad, XLA's GPU compiler
    spent ~4 minutes on the reduce fusion that the sum became
    """
    return jnp.einsum('ckt,k->ct', s, jnp.ones(s.shape[1], s.dtype))


def top_k_mask(x: jnp.ndarray, k: int) -> jnp.ndarray:
    """
    Keep the k largest values along the last axis, zeroing the rest (exact
    ties are all kept).  Finds the k-th largest with k max-and-remove passes,
    each a plain reduction.  `jax.lax.top_k` over millions of 33-bin rows
    becomes a sort, and was ~35x slower on the GPU (~240 vs ~7 ms, with
    the gradient)
    """
    kth = x.max(axis=-1, keepdims=True)
    rest = x
    for _ in range(k - 1):
        rest = jnp.where(rest >= kth, -jnp.inf, rest)
        kth = rest.max(axis=-1, keepdims=True)
    return jnp.where(x >= kth, x, 0.)


def frames_of(x: jnp.ndarray, hop: int, n_blocks: int, lead: int = 0) -> jnp.ndarray:
    """
    (c, n) -> (c, ceil(n / hop), n_blocks * hop): frame f starts at sample
    f * hop - lead (zero-padded at both ends).  `lead` must be a multiple of `hop`
    """
    c, n = x.shape
    n_frames = -(-n // hop)
    total = (n_frames + n_blocks - 1) * hop
    blocks = jnp.pad(x, ((0, 0), (lead, total - n - lead))).reshape(c, -1, hop)
    return jnp.concatenate([blocks[:, i:i + n_frames] for i in range(n_blocks)], axis=-1)


def periodicity_spectrum(counts: jnp.ndarray, window: int, k: int) -> jnp.ndarray:
    """
    The torch SpikingModel's second layer: |rfft| over windows of `window`
    samples, hop window // 4, top-k on the way forward (if k), dense on the
    way back

    counts: (n_channels, n)
    returns: (n_channels, n_frames, window // 2 + 1)
    """
    spec = jnp.abs(jnp.fft.rfft(frames_of(counts, window // 4, 4), axis=-1))
    if not k:
        return spec
    return spec + jax.lax.stop_gradient(top_k_mask(spec, k) - spec)


def strobed_image(nap: jnp.ndarray, hop: int, max_lag: int, half_life: float, normalize: bool,
                  eps: float = 1e-8) -> jnp.ndarray:
    """
    A stabilized auditory image (Patterson's AIM), per channel: every strobe
    (a local maximum of the activity, weighted by its height; with sampled
    spikes, every spike) adds the preceding `max_lag` samples of activity to
    the image, which decays with a `half_life` (in samples).  Sampled once
    per `hop`.  Periodic activity puts ridges at multiples of the period;
    noise smears out.  With spikes as strobes, it's the running all-order
    interspike interval histogram.

    If `normalize`, each frame's lags are divided by lag 0 (+ `eps`, and lag
    0 dropped), so the image describes temporal regularity only and level is
    left to the population term.

    Causal: a peak at t is only known once t + 1 has arrived, so the strobe
    fires then (one sample late), and frame f depends only on activity up to
    its end.

    nap: (n_channels, n)
    returns: (n_channels, n_frames, max_lag (- 1 if normalize))
    """
    # strobe at t for a peak at t - 1: nap[t - 2] < nap[t - 1] >= nap[t]
    prev = jnp.pad(nap, ((0, 0), (1, 0)))[:, :-1]
    prev2 = jnp.pad(nap, ((0, 0), (2, 0)))[:, :-2]
    peak = jax.lax.stop_gradient(((prev > prev2) & (prev >= nap)).astype(nap.dtype))
    strobes = prev * peak

    n_back = -(-max_lag // hop)
    lead = n_back * hop
    a = frames_of(strobes, hop, 1)                      # strobes at f * hop + j
    b = frames_of(nap, hop, n_back + 1, lead=lead)      # activity at f * hop - lead + i
    m = next_pow2(lead + hop)
    # r[d] = sum_j a[j] b[j + d], and lag tau is d = lead - tau (never negative,
    # so nothing wraps)
    r = jnp.fft.irfft(jnp.conj(jnp.fft.rfft(a, n=m, axis=-1)) * jnp.fft.rfft(b, n=m, axis=-1), n=m, axis=-1)
    image = r[..., lead - np.arange(max_lag)]

    if half_life:
        decay = 0.5 ** (hop / half_life)

        def integrate(carry, frame):
            carry = frame + decay * carry
            return carry, carry
        _, image = jax.lax.scan(integrate, jnp.zeros_like(image[:, 0]), jnp.moveaxis(image, 1, 0))
        image = jnp.moveaxis(image, 0, 1)

    if normalize:
        # a fixed eps: one derived from the signal (e.g. its mean) would let
        # the future change the past
        image = image[..., 1:] / (image[..., :1] + eps)
    return image


def sai_shape(args):
    sr = args.samplerate
    return args.sai_hop, int(round(args.sai_max_lag_ms * sr / 1000)), args.sai_half_life_ms * sr / 1000


def periodicity(args, fe: Frontend, counts: jnp.ndarray) -> jnp.ndarray:
    if args.periodicity == 'spectrum':
        return periodicity_spectrum(counts, args.periodicity_window, args.periodicity_k)
    # a soft floor: frames well above the reference are normalized (level-
    # invariant); frames well below it fade out, rather than having their
    # (nearly empty) images blown up to full weight
    return strobed_image(
        counts, *sai_shape(args), not args.sai_keep_level, eps=args.sai_floor * fe.sai_reference + 1e-12)


def with_sai_reference(args, fe: Frontend, arrays) -> Frontend:
    """
    The mean lag-0 value of the SAI of a 1 kHz tone at -20 dBFS RMS, in the
    loss's own --population mode (squared spike counts are on a very
    different scale from squared probabilities).  A constant, so causal
    """
    if args.periodicity != 'sai':
        return fe
    t = np.arange(args.n_samples) / args.samplerate
    tone = jnp.asarray(np.sin(2 * np.pi * 1000 * t) * np.sqrt(2) * 0.1, jnp.float32)

    def lag0(a):
        f = fe._replace(**a)
        p = firing_probability(f, tone)
        u = jax.random.uniform(jax.random.key(1234), p.shape) if args.population == 'sampled' else None
        counts = population_count(respond(args, f, p, u))
        return strobed_image(counts, *sai_shape(args), False)[..., 0].mean()
    return fe._replace(sai_reference=float(jax.jit(lag0)(arrays)))


def respond(args, fe: Frontend, p: jnp.ndarray, u=None, estimator: str = 'st') -> jnp.ndarray:
    """Firing probabilities -> adaptation, refractoriness -> (sampled or expected) firing"""
    return respond_history(fe, p, u, estimator, args.temperature)


def spiking_terms(args, fe: Frontend, target_p, synth_p, key,
                  target_fired=None, target_period=None) -> Dict[str, jnp.ndarray]:
    """
    The spiking loss, by term, for one example.  For --population expected,
    the target's firing and periodicity are deterministic and may be passed
    in, precomputed.

    Every argument but `key` is a tuple, one entry per band (see `encode`).
    Bands are compared as one long vector, as torch's multiband loss sums
    over all of them (so bigger bands weigh more)
    """
    n_bands = len(synth_p)
    target_fired = target_fired or (None,) * n_bands
    target_period = target_period or (None,) * n_bands
    pooled_t, pooled_s, period_t, period_s = [], [], [], []
    for i, (tp, sp, tf, tq, k) in enumerate(zip(
            target_p, synth_p, target_fired, target_period, jax.random.split(key, n_bands))):
        f = band_frontend(fe, i)
        if args.population == 'expected':
            t = respond(args, f, tp) if tf is None else tf
            s = respond(args, f, sp)
        else:
            k1, k2 = jax.random.split(k)
            u_t = jax.random.uniform(k1, sp.shape)
            u_s = u_t if args.noise == 'shared' else jax.random.uniform(k2, sp.shape)
            t = jax.lax.stop_gradient(respond(args, f, tp, u_t))
            s = respond(args, f, sp, u_s, args.estimator)
            tq = None
        if args.population_weight:
            size = max(1, int(round(args.population_pool_ms * f.samplerate / 1000)))
            pooled_t.append(pool(t, size).reshape(-1))
            pooled_s.append(pool(s, size).reshape(-1))
        if args.periodicity_weight:
            period_t.append((periodicity(args, f, population_count(t)) if tq is None else tq).reshape(-1))
            period_s.append(periodicity(args, f, population_count(s)).reshape(-1))

    terms = {}
    if args.population_weight:
        terms['population'] = args.population_weight * distance(
            args.distance, jnp.concatenate(pooled_t), jnp.concatenate(pooled_s))
    if args.periodicity_weight:
        terms['periodicity'] = args.periodicity_weight * jnp.abs(
            jnp.concatenate(period_t) - jnp.concatenate(period_s)).mean()
    return terms


# ---------------------------------------------------------------------------
# diagnostics

def channel_levels_db(fe: Frontend, x: jnp.ndarray, frame: int) -> jnp.ndarray:
    """(n_channels, n_frames): RMS of each channel's drive, per frame, in dBFS"""
    d = drive(fe, x)
    d = d[:, :d.shape[-1] // frame * frame].reshape(d.shape[0], -1, frame)
    return 10 * jnp.log10((d ** 2).mean(axis=-1) + 10 ** (DB_FLOOR / 10))


def rms_db(x) -> float:
    return float(10 * np.log10((np.asarray(x) ** 2).mean() + 1e-14))


def rate_image(args, fe: Frontend, x: jnp.ndarray, frame: int) -> np.ndarray:
    """(frames, channels) mean (expected) population firing, scaled to [0, 1]"""
    p = respond(args, fe, firing_probability(fe, x)).sum(axis=1)
    p = p[:, :p.shape[-1] // frame * frame].reshape(p.shape[0], -1, frame).mean(axis=-1)
    return np.asarray(p.T / (fe.p_max * fe.thresholds.shape[0]))


# ---------------------------------------------------------------------------
# generator

class IdentityGenerator(eqx.Module):
    """The samples themselves, initialized as Gaussian noise"""
    samples: jnp.ndarray

    def __init__(self, n_samples: int, std: float, key):
        self.samples = jax.random.normal(key, (n_samples,)) * std

    def __call__(self) -> jnp.ndarray:
        return self.samples


def load_target(args) -> np.ndarray:
    if args.wav:
        import librosa
        audio, _ = librosa.load(
            args.wav, sr=args.samplerate, mono=True,
            offset=args.offset_seconds, duration=args.n_samples / args.samplerate)
        if len(audio) < args.n_samples:
            raise ValueError(f'{args.wav} has fewer than {args.n_samples} samples after --offset-seconds')
        audio = audio[:args.n_samples]
    else:
        audio = np.asarray(next(iter(batch_stream('overfit', 1, args.n_samples, args.samplerate))))[0]
    return (max_norm(audio) * 10 ** (args.target_gain_db / 20)).astype(np.float32)


def log_spectrogram(x: np.ndarray) -> np.ndarray:
    """(frames, bins), 0 dBFS-ish at 1, over an 80 dB range (absolute, so level shows)"""
    spec = np.asarray(stft(jnp.asarray(x), 1024, 256, pad=True)) / (1024 / 4)
    db = 20 * np.log10(spec + 1e-12)
    return np.clip((db + 80) / 80, 0, 1)


# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=['overfit', 'vae', 'probe'], default='overfit',
                        help="'overfit': raw samples, one target.  'vae': a small VAE per --losses, on MusicNet.  "
                             "'probe': score same-sounding and audibly different pairs under each loss")
    parser.add_argument('--probe-draws', type=int, default=4, help="probe, --population sampled: draws averaged")
    parser.add_argument('--wav', type=str, default=None,
                        help='a recording to overfit; defaults to a random MusicNet segment')
    parser.add_argument('--offset-seconds', type=float, default=0., help='--wav only')
    parser.add_argument('--n-samples', type=int, default=None, help='default 2 ** 16 (overfit), 2 ** 15 (vae)')
    parser.add_argument('--samplerate', type=int, default=22050)
    parser.add_argument('--target-gain-db', type=float, default=0.,
                        help='the target is peak-normalized, then scaled by this')

    group = parser.add_argument_group('cochlea')
    group.add_argument('--n-channels', type=int, default=64)
    group.add_argument('--low-hz', type=float, default=40.)
    group.add_argument('--high-hz', type=float, default=10000., help='clipped to 95%% of Nyquist')
    group.add_argument('--spacing', choices=list(SCALES), default='erb',
                       help="channel centres evenly spaced on this scale (torch's SpikingModel: linear)")
    group.add_argument('--filterbank', choices=['recursive', 'fir'], default='recursive',
                       help="'recursive': causal complex one-pole cascades, bandwidths from the spacing.  "
                            "'fir': torch's scipy FIR gammatones (--fir-taps long, unit L2 norm)")
    group.add_argument('--fir-taps', type=int, default=64, help="--filterbank fir only (torch: 64)")
    group.add_argument('--bands', choices=['none', 'octave'], default='none',
                       help="'octave': split into octave bands, each at its own sample rate, and run the "
                            "whole model (filterbank and all) on each, like torch's compute_multiband_loss")
    group.add_argument('--min-band-size', type=int, default=512, help='--bands octave: the lowest band, in samples')
    group.add_argument('--band-taps', type=int, default=63, help='--bands octave: the band-split lowpass (odd)')
    group.add_argument('--ihc-cutoff-hz', type=float, default=3000., help='0 disables the IHC lowpass')

    group = parser.add_argument_group('population')
    group.add_argument('--n-fibers', type=int, default=16, help='per channel')
    group.add_argument('--min-db', type=float, default=-90., help='lowest fiber threshold, dBFS')
    group.add_argument('--max-db', type=float, default=-10., help='highest fiber threshold, dBFS')
    group.add_argument('--slope-db', type=float, default=3., help='sigmoid width of each rate-level function')
    group.add_argument('--max-rate-hz', type=float, default=1000.,
                       help='~1/absolute refractory period; per-sample p_max = this / samplerate')
    group.add_argument('--spont-rate-hz', type=float, default=0.)

    group = parser.add_argument_group('history (onsets): adaptation and refractoriness')
    group.add_argument('--adapt-ms', type=float, default=20.,
                       help='synaptic adaptation recovery time constant; 0 disables')
    group.add_argument('--adapt-ratio', type=float, default=8.,
                       help='onset / steady-state firing, for a sustained sound at saturation')
    group.add_argument('--refractory-ms', type=float, default=0.75, help='absolute (dead) period')
    group.add_argument('--relative-ms', type=float, default=1.,
                       help='relative refractory recovery time constant.  Refractoriness is off when '
                            'both this and --refractory-ms are 0')

    group = parser.add_argument_group('loss')
    group.add_argument('--population', choices=['expected', 'sampled'], default='expected')
    group.add_argument('--distance', choices=['l1', 'jaccard'], default='l1')
    group.add_argument('--population-pool-ms', type=float, default=10.,
                       help='compare firing rates averaged over blocks this long (the rate code); 0 compares '
                            'sample by sample, which is phase-sensitive below the IHC cutoff')
    group.add_argument('--noise', choices=['shared', 'independent'], default='shared',
                       help='sampled only: the same uniforms for target and synthesis, or not')
    group.add_argument('--estimator', choices=['st', 'concrete', 'concrete-st'], default='st',
                       help='sampled only: straight-through, binary concrete, or hard-forward concrete')
    group.add_argument('--temperature', type=float, default=0.5, help='concrete estimators only')
    group.add_argument('--population-weight', type=float, default=1.)
    group.add_argument('--periodicity-weight', type=float, default=0.)
    group.add_argument('--periodicity', choices=['spectrum', 'sai'], default='spectrum',
                       help="'spectrum': the torch model's windowed |rfft|.  'sai': a strobed auditory image")
    group.add_argument('--periodicity-window', type=int, default=64, help='spectrum only')
    group.add_argument('--periodicity-k', type=int, default=8, help='spectrum only: top-k bins forward; 0 is dense')
    group.add_argument('--sai-hop', type=int, default=256, help='sai only: samples per image frame')
    group.add_argument('--sai-max-lag-ms', type=float, default=35.)
    group.add_argument('--sai-half-life-ms', type=float, default=15., help='0: no integration across frames')
    group.add_argument('--sai-keep-level', action='store_true',
                       help="don't normalize each frame by its lag-0 value")
    group.add_argument('--sai-floor', type=float, default=0.05,
                       help="frames are divided by lag 0 + this times a reference tone's (1 kHz, -20 dBFS) lag 0, "
                            "so much quieter frames fade out instead of being normalized up")

    group = parser.add_argument_group('optimization')
    group.add_argument('--init-rms-db', type=float, default=-40.,
                       help='the noise the samples start as, dBFS RMS; deliberately not the target level')
    group.add_argument('--lr', type=float, default=1e-3)
    group.add_argument('--n-steps', type=int, default=0, help='0 runs until interrupted')
    group.add_argument('--log-every', type=int, default=50)
    group.add_argument('--diag-frame', type=int, default=256)
    group.add_argument('--seed', type=int, default=0)

    group = parser.add_argument_group('vae (--mode vae)')
    group.add_argument('--losses', nargs='+', choices=VAE_LOSSES, default=['spiking', 'stft'],
                       help="one VAE per loss, same initial weights, same batches.  'stft': L1 |STFT| (2048/256); "
                            "'multiband', 'mel': hyper_rnn's")
    group.add_argument('--batch-size', type=int, default=4)
    group.add_argument('--channels', type=int, default=32, help='deliberately small')
    group.add_argument('--latent-dim', type=int, default=16)
    group.add_argument('--n-layers', type=int, default=5, help='each down/upsamples by 4')
    group.add_argument('--kl-weight', type=float, default=1e-3, help='relative to the (normalized) recon loss')
    group.add_argument('--vae-lr', type=float, default=1e-4)

    parser.add_argument('--collection', type=str, default='jax_spiking_loss.sqlite')
    parser.add_argument('--collection-size-limit-mb', type=float, default=2048)
    parser.add_argument('--port', type=int, default=9994)
    parser.add_argument('--no-serve', action='store_true', help='just optimize and print')
    return parser


def run_overfit(args, fe: Frontend, arrays):
    target = load_target(args)
    print(f'target RMS {rms_db(target):.1f} dBFS')

    def bind(a):
        return fe._replace(**a)

    target_p = jax.jit(lambda a, x: encode(bind(a), x))(arrays, jnp.asarray(target))
    target_levels = jax.jit(lambda a, x: channel_levels_db(bind(a), x, args.diag_frame))(arrays, jnp.asarray(target))
    # fixed, for --population expected
    target_fired, target_period = None, None
    if args.population == 'expected':
        target_fired = jax.jit(lambda a, ps: tuple(
            respond(args, band_frontend(bind(a), i), p) for i, p in enumerate(ps)))(arrays, target_p)
        if args.periodicity_weight:
            target_period = jax.jit(lambda a, fs: tuple(
                periodicity(args, band_frontend(bind(a), i), population_count(f)) for i, f in enumerate(fs)))(
                arrays, target_fired)
    in_range = (target_levels > args.min_db) & (target_levels < args.max_db)
    print(f'target channel-frames within the population range: {float(in_range.mean()) * 100:.0f}%')

    def loss_fn(gen, a, target_p, target_fired, target_period, key):
        f = bind(a)
        terms = spiking_terms(args, f, target_p, encode(f, gen()), key, target_fired, target_period)
        return sum(terms.values()), terms

    optimizer = optax.adam(args.lr)

    @eqx.filter_jit
    def train_step(gen, opt_state, a, target_p, target_fired, target_period, key):
        (total, terms), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
            gen, a, target_p, target_fired, target_period, key)
        updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(gen, eqx.is_inexact_array))
        return eqx.apply_updates(gen, updates), opt_state, total, terms

    @jax.jit
    def level_error(a, x):
        synth_levels = channel_levels_db(bind(a), x, args.diag_frame)
        err = jnp.abs(jnp.clip(synth_levels, args.min_db, args.max_db) - target_levels)
        return jnp.where(in_range, err, 0.).sum() / jnp.maximum(in_range.sum(), 1)

    key = jax.random.key(args.seed)
    key, init_key = jax.random.split(key)
    generator = IdentityGenerator(args.n_samples, 10 ** (args.init_rms_db / 20), init_key)
    opt_state = optimizer.init(eqx.filter(generator, eqx.is_inexact_array))

    if not args.no_serve:
        size_limit_mb = args.collection_size_limit_mb if args.collection_size_limit_mb > 0 else None
        collection = SqliteCollection(path=args.collection, size_limit_mb=size_limit_mb)
        # no underscores, and no name may be a prefix of another
        target_audio, synth_audio = loggers(
            ['targetaudio', 'synthaudio'], 'audio/wav',
            lambda x: encode_audio(np.clip(x, -1, 1), samplerate=args.samplerate), collection)
        target_spec, synth_spec, target_rate, synth_rate = loggers(
            ['targetspec', 'synthspec', 'targetrate', 'synthrate'],
            SupportedContentType.Spectrogram.value, lambda x: x, collection,
            NumpySerializer(), NumpyDeserializer())
        serve_conjure(
            [target_audio, synth_audio, target_spec, synth_spec, target_rate, synth_rate],
            port=args.port, n_workers=1, web_components_version='0.0.102')
        target_audio(target)
        target_spec(log_spectrogram(target))
        target_rate(rate_image(args, fe, jnp.asarray(target), args.diag_frame))

    print(f'jax backend: {jax.default_backend()}')
    start = time.perf_counter()
    for i in itertools.count():
        if args.n_steps and i >= args.n_steps:
            break
        key, step_key = jax.random.split(key)
        generator, opt_state, total, terms = train_step(
            generator, opt_state, arrays, target_p, target_fired, target_period, step_key)

        if i % args.log_every == 0:
            synth = generator()
            parts = '  '.join(f'{k} {float(v):.3e}' for k, v in terms.items())
            print(f'{i:>6} {time.perf_counter() - start:>6.1f}s  loss {float(total):.3e}  {parts}  '
                  f'level err {float(level_error(arrays, synth)):.2f} dB  '
                  f'RMS {rms_db(synth):.1f} (target {rms_db(target):.1f}) dBFS')
            if not args.no_serve:
                synth = np.asarray(synth)
                synth_audio(synth)
                synth_spec(log_spectrogram(synth))
                synth_rate(rate_image(args, fe, jnp.asarray(synth), args.diag_frame))


# ---------------------------------------------------------------------------
# --mode vae: is the loss perceptually better than an STFT, when the model
# can't fit either?

def make_recon_loss(name: str, args, fe: Frontend):
    """(arrays, target, recon, key) -> scalar, for one example"""
    if name == 'spiking':
        def loss(a, t, r, key):
            f = fe._replace(**a)
            return sum(spiking_terms(
                args, f, encode(f, t), encode(f, r), key).values())
        return loss
    if name == 'stft':
        # the |STFT| L1 used across the other experiments (cf. spiking.py)
        return lambda a, t, r, key: jnp.abs(stft(t, 2048, 256, pad=True) - stft(r, 2048, 256, pad=True)).mean()
    batch_loss = make_loss_func(name, args.samplerate)
    return lambda a, t, r, key: batch_loss(t[None], r[None])


VAE_LOSSES = ('spiking', 'stft', 'multiband', 'mel')


def run_vae(args, fe: Frontend, arrays):
    from jax_mp_pointcloud_vae import VAE

    if args.n_samples % (4 ** args.n_layers):
        raise SystemExit('--n-samples must be divisible by 4 ** --n-layers')
    names = list(dict.fromkeys(args.losses))
    recon_losses = {n: make_recon_loss(n, args, fe) for n in VAE_LOSSES}

    def batch_losses(a, batch, recon, key):
        keys = jax.random.split(key, batch.shape[0])
        return {n: jax.vmap(f, in_axes=(None, 0, 0, 0))(a, batch, recon, keys).mean()
                for n, f in recon_losses.items()}

    key = jax.random.key(args.seed)
    key, model_key = jax.random.split(key)
    # identical initial weights for every loss
    init_model = VAE(args.channels, args.latent_dim, args.n_layers, model_key)
    optimizer = optax.apply_if_finite(
        optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.vae_lr)), max_consecutive_errors=100)

    stream = batch_stream('train', args.batch_size, args.n_samples, args.samplerate)
    first = next(stream)

    # each loss is divided by its value at initialization, so every model's
    # objective starts at ~1, and --kl-weight and gradient clipping mean the
    # same thing whichever loss it's trained with
    @eqx.filter_jit
    def evaluate(model, a, batch, key):
        vae_key, loss_key = jax.random.split(key)
        recon, kl = jax.vmap(model)(batch, jax.random.split(vae_key, batch.shape[0]))
        return batch_losses(a, batch, recon, loss_key), kl.mean(), recon

    init_values, _, _ = evaluate(init_model, arrays, first, jax.random.key(0))
    scales = {n: 1. / float(v) for n, v in init_values.items()}
    print('losses at initialization (each is divided by this):',
          {n: f'{float(v):.3e}' for n, v in init_values.items()})

    def make_train_step(name):
        f = recon_losses[name]

        def objective(model, a, batch, key):
            vae_key, loss_key = jax.random.split(key)
            recon, kl = jax.vmap(model)(batch, jax.random.split(vae_key, batch.shape[0]))
            keys = jax.random.split(loss_key, batch.shape[0])
            recon_loss = jax.vmap(f, in_axes=(None, 0, 0, 0))(a, batch, recon, keys).mean() * scales[name]
            kl = kl.mean()
            return recon_loss + args.kl_weight * kl, (recon_loss, kl)

        @eqx.filter_jit
        def step(model, opt_state, a, batch, key):
            (total, aux), grads = eqx.filter_value_and_grad(objective, has_aux=True)(model, a, batch, key)
            updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_array))
            return eqx.apply_updates(model, updates), opt_state, total, aux
        return step

    models = {n: init_model for n in names}
    opt_states = {n: optimizer.init(eqx.filter(init_model, eqx.is_array)) for n in names}
    steps = {n: make_train_step(n) for n in names}

    latent_frames = args.n_samples // (4 ** args.n_layers)

    @eqx.filter_jit
    def sample_prior(model, key):
        return model.decoder(jax.random.normal(key, (args.latent_dim, latent_frames)))

    if not args.no_serve:
        size_limit_mb = args.collection_size_limit_mb if args.collection_size_limit_mb > 0 else None
        collection = SqliteCollection(path=args.collection, size_limit_mb=size_limit_mb)
        # no underscores, and no name may be a prefix of another
        audio_loggers = loggers(
            ['orig'] + [f'recon{n}' for n in names] + [f'prior{n}' for n in names],
            'audio/wav', lambda x: encode_audio(x, samplerate=args.samplerate), collection)
        orig_audio = audio_loggers[0]
        recon_audio = dict(zip(names, audio_loggers[1:1 + len(names)]))
        prior_audio = dict(zip(names, audio_loggers[1 + len(names):]))
        serve_conjure(audio_loggers, port=args.port, n_workers=1, web_components_version='0.0.102')

    print(f'jax backend: {jax.default_backend()}; training {", ".join(names)}')
    print('every log line: each model (rows) under every loss (columns), as a fraction of its value at init')
    start = time.perf_counter()
    batches = itertools.chain([first], stream)
    for i, batch in zip(itertools.count(), batches):
        if args.n_steps and i >= args.n_steps:
            break
        key, step_key, eval_key, prior_key = jax.random.split(key, 4)
        for n in names:
            models[n], opt_states[n], _, _ = steps[n](models[n], opt_states[n], arrays, batch, step_key)

        if i % args.log_every == 0:
            print(f'{i:>6} {time.perf_counter() - start:>7.1f}s' + ''.join(f'{c:>11}' for c in VAE_LOSSES)
                  + f'{"kl":>9}{"RMS dB":>9}')
            batch_np = np.asarray(batch)
            if not args.no_serve:
                orig_audio(max_norm(batch_np[0]))
            for n in names:
                values, kl, recon = evaluate(models[n], arrays, batch, eval_key)
                recon = np.asarray(recon)
                print(f'{"  " + n:>15}' + ''.join(f'{float(values[c]) * scales[c]:>11.3f}' for c in VAE_LOSSES)
                      + f'{float(kl):>9.3f}{rms_db(recon) - rms_db(batch_np):>+9.1f}')
                if not args.no_serve:
                    recon_audio[n](max_norm(recon[0]))
                    prior_audio[n](max_norm(np.asarray(sample_prior(models[n], prior_key))))


# ---------------------------------------------------------------------------
# --mode probe: which differences does each loss see?

def probe_cases(args):
    """
    {group: (target, {candidate: signal or None (silence)})}.  '(same)'
    marks candidates that sound the same as the target; a loss that tracks
    perception should score those well below the audible changes.
    """
    n, sr = args.n_samples, args.samplerate
    rng = np.random.default_rng(args.seed)
    t = np.arange(n) / sr

    def rms_to(x, db):
        return (x / np.sqrt((x ** 2).mean() + 1e-20) * 10 ** (db / 20)).astype(np.float32)

    def pink(seed):
        r = np.random.default_rng(seed)
        spec = np.fft.rfft(r.standard_normal(n)) / np.sqrt(np.maximum(np.arange(n // 2 + 1), 1))
        return np.fft.irfft(spec, n=n)

    def harmonic(f0, phases, n_partials=20):
        return sum(np.sin(2 * np.pi * f0 * k * t + phases[k - 1]) / k for k in range(1, n_partials + 1))

    def gate(start, length, attack, release=0.001):
        """a raised-cosine-ramped gate, in seconds"""
        g = np.zeros(n)
        rel = t - start
        on = (rel >= 0) & (rel < length)
        g[on] = 1
        rise = on & (rel < attack)
        g[rise] = 0.5 - 0.5 * np.cos(np.pi * rel[rise] / attack)
        fall = on & (rel > length - release)
        g[fall] = 0.5 - 0.5 * np.cos(np.pi * (length - rel[fall]) / release)
        return g

    shift = int(round(0.001 * sr))
    phases0 = np.zeros(20)

    # tone bursts: the onset cases
    burst_len, echo_len, echo_db = 0.12, 0.02, -20
    starts = [s for s in np.arange(0.1, n / sr - burst_len - echo_len, 0.35)]
    tone = harmonic(300, phases0, 10)

    def bursts(attack=0.001, pre=False, post=False):
        g = sum(gate(s0, burst_len, attack) for s0 in starts)
        e = 10 ** (echo_db / 20)
        if pre:
            g = g + e * sum(gate(s0 - echo_len, echo_len, 0.001) for s0 in starts)
        if post:
            g = g + e * sum(gate(s0 + burst_len, echo_len, 0.001) for s0 in starts)
        return tone * g

    scale = 10 ** (-12 / 20) / np.sqrt((bursts() ** 2).mean())
    burst_target = (bursts() * scale).astype(np.float32)

    music = np.asarray(next(iter(batch_stream('overfit', 1, n, sr))))[0]
    music = rms_to(music, -15)
    return {
        'pink noise': (rms_to(pink(1), -12), {
            'other take (same)': rms_to(pink(2), -12),
            '1 ms shift (same)': np.roll(rms_to(pink(1), -12), shift),
            '-6 dB': rms_to(pink(1), -18),
            'silence': None}),
        'harmonic, 200 Hz': (rms_to(harmonic(200, phases0), -12), {
            'random phases (~same)': rms_to(harmonic(200, rng.uniform(0, 2 * np.pi, 20)), -12),
            '1 ms shift (same)': np.roll(rms_to(harmonic(200, phases0), -12), shift),
            '-6 dB': rms_to(harmonic(200, phases0), -18),
            '+3% pitch': rms_to(harmonic(206, phases0), -12),
            'silence': None}),
        'tone bursts (onsets)': (burst_target, {
            '1 ms shift (same)': np.roll(burst_target, shift),
            f'pre-echo, {echo_db} dB': (bursts(pre=True) * scale).astype(np.float32),
            f'post-echo, {echo_db} dB': (bursts(post=True) * scale).astype(np.float32),
            '30 ms attack': (bursts(attack=0.03) * scale).astype(np.float32),
            '-6 dB': burst_target * np.float32(0.5),
            'silence': None}),
        'musicnet clip': (music, {
            '1 ms shift (same)': np.roll(music, shift),
            '-6 dB': music * np.float32(0.5),
            'silence': None}),
    }


def run_probe(args, fe: Frontend, arrays):
    others = [n for n in VAE_LOSSES if n != 'spiking']
    recon_losses = {n: make_recon_loss(n, args, fe) for n in others}

    @jax.jit
    def evaluate(a, target, candidate, key):
        f = fe._replace(**a)
        tp, cp = encode(f, target), encode(f, candidate)
        keys = jax.random.split(key, args.probe_draws)
        terms = jax.vmap(lambda k: spiking_terms(args, f, tp, cp, k))(keys)
        out = {f'spiking {k}': v.mean() for k, v in terms.items()}
        out.update({n: g(a, target, candidate, key) for n, g in recon_losses.items()})
        return out

    silence_rng = np.random.default_rng(0)
    print('\ndistance from the target, as a fraction of its distance from silence (-100 dBFS noise)')
    print('"(same)" rows should be low, and well below the audible changes\n')
    header = None
    for group, (target, candidates) in probe_cases(args).items():
        silence = (silence_rng.standard_normal(args.n_samples) * 1e-5).astype(np.float32)
        key = jax.random.key(args.seed)
        reference = evaluate(arrays, jnp.asarray(target), jnp.asarray(silence), key)
        if header is None:
            header = list(reference)
            print(f'{"":>26}' + ''.join(f'{h:>21}' for h in header))
        print(group)
        for name, candidate in candidates.items():
            candidate = silence if candidate is None else candidate
            values = evaluate(arrays, jnp.asarray(target), jnp.asarray(candidate), key)
            print(f'{"  " + name:>26}' + ''.join(
                f'{float(values[h]) / (float(reference[h]) + 1e-30):>21.3f}' for h in header))


def main():
    args = build_parser().parse_args()
    if args.n_samples is None:
        args.n_samples = 2 ** 16 if args.mode == 'overfit' else 2 ** 15

    if args.bands != 'none' and args.periodicity == 'sai' and args.periodicity_weight:
        raise SystemExit('--bands octave supports --periodicity spectrum only')
    fe = make_frontend(args)
    arrays = {k: getattr(fe, k) for k in ARRAYS}
    fe = with_sai_reference(args, fe, arrays)
    spacing = (args.max_db - args.min_db) / max(1, args.n_fibers - 1)
    print(f'{args.n_channels} channels, {np.round(fe.centres_hz[0])}-{np.round(fe.centres_hz[-1])} Hz; '
          f'{args.n_fibers} fibers each, thresholds {args.min_db}..{args.max_db} dBFS every {spacing:.1f} dB; '
          f'p_max {fe.p_max:.4f}/sample; {args.filterbank} filterbank, {args.spacing} spacing')
    if fe.bands:
        print('octave bands (in each, the channels sit at the printed centres x rate / samplerate): ' +
              ', '.join(f'{b["size"]} @ {b["samplerate"]:.0f} Hz' for b in fe.bands))

    {'overfit': run_overfit, 'vae': run_vae, 'probe': run_probe}[args.mode](args, fe, arrays)


if __name__ == '__main__':
    main()
