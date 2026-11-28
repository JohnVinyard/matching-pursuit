"""
Sound texture synthesis by matching filter statistics, in jax.

Follows McDermott, Oxenham & Simoncelli, "Sound Texture Synthesis via Filter
Statistics" (WASPAA 2009), as closely as is convenient, and then overfits a
single example (MusicNet by default) by gradient descent on its statistics.

The paper's representation (`--stats mcdermott2009`, the default)
-----------------------------------------------------------------
    * 30 bandpass "cochlear" filters, equally spaced on an ERB-number scale
      from 20 Hz to 14 kHz.  Each frequency response is a half cycle of a
      cosine, adjacent filters overlap by 50%, and their *squared* responses
      sum to one (between the first and last centre frequencies), so the
      bank can be applied twice without colouring the signal.  Our audio is
      22050 Hz, so the top centre frequency is clipped to just under Nyquist
      (see `--high-hz`).
    * From each subband s_n (real) and its Hilbert envelope e_n = |analytic
      subband|:
        - `power`     the subband variance (the power spectrum, at the
                      bank's resolution)
        - `kurtosis`  E[s^4] / E[s^2]^2 (3 for Gaussian noise)
        - `envcorr`   correlation coefficients between the *log* envelopes
                      of each band and its 4 nearest neighbours above (and
                      so, by symmetry, below): (n_bands, 4)
        - `envacorr`  the normalized autocorrelation of each band's log
                      envelope at 25 lags, log-spaced from 2 to 500 ms:
                      (n_bands, 25)

    The paper imposes these with closed-form gradient projections, one
    statistic at a time, re-filtering and summing subbands between rounds.
    Here, the generator's output is simply pushed downhill on a weighted
    sum of per-group errors.  Because the statistics are measured through
    the filterbank on every step, there's no separate "recombine the
    subbands" step to undo the adjustments.  Everything is circular (the
    paper zero-pads its autocorrelations), which suits stationary textures.

    Convergence is reported the way the paper reports it: per statistic
    group, 10 * log10(|target|^2 / |synth - target|^2), in dB.  The paper
    typically reaches 30-40 dB.

Other statistic families, for comparison
----------------------------------------
Every family is measured on the same cochlear front end, so they're
comparable, and `--stats` takes several at once (e.g. `--stats
mcdermott2009 scattering`).  They're first sketches, to make the
comparison concrete:

    * `gram` (style transfer, cf. Ulyanov & Lebedev's random-network audio
      style transfer, and Gatys et al.): log envelopes are average-pooled
      to frames, passed through a fixed, random 1D convolution (over time,
      mixing all bands) and a ReLU, and the uncentered Gram matrix of the
      resulting features, averaged over time, is matched.  The paper's
      `envcorr` is a centered, normalized, banded (|n - m| <= 4) Gram matrix
      of the same envelopes with an identity "network".
    * `scattering` (Mallat; Anden & Mallat's time scattering): first-order
      coefficients S1[n] = <|x * psi_n|> (time-averaged envelopes), and
      second-order coefficients S2[n, m] = <||x * psi_n| * phi_m>> /
      S1[n], where phi_m is a bank of octave-spaced, half-cosine modulation
      filters applied to each (pooled) envelope.  S2 is close to McDermott
      & Simoncelli's (2011) per-band modulation power, which the 2009 paper
      only gets at through envelope autocorrelation.

Adding a family means writing a function `(frontend, x) -> {group: array}`,
registering it in `STAT_FAMILIES`, and giving each new group a comparison
in `GROUP_KINDS`.

Generators
----------
`--generator identity`, the default, is the sample-level "generator": its
parameters *are* the samples, initialized as Gaussian noise (as in the
paper) with the target's RMS.  Other differentiable synthesizers can be
registered in `GENERATORS`: any equinox module whose `__call__()` returns
`(n_samples,)`.

Usage
-----
    python jax_sound_texture_loss.py                       # a random MusicNet segment
    python jax_sound_texture_loss.py --wav rain.wav        # a specific recording
    python jax_sound_texture_loss.py --stats gram scattering

Listen at http://localhost:<--port>.
"""
import argparse
import itertools
import time
from typing import Callable, Dict, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from conjure import SqliteCollection, SupportedContentType, NumpySerializer, NumpyDeserializer, loggers, serve_conjure
from conjure.logger import encode_audio

from hyper_rnn import batch_stream, max_norm, stft


# ---------------------------------------------------------------------------
# filterbanks

def hz_to_erb_number(f):
    """Glasberg & Moore (1990): the number of ERBs below frequency `f`"""
    return 21.4 * np.log10(4.37e-3 * f + 1)


def erb_number_to_hz(e):
    return (10 ** (e / 21.4) - 1) / 4.37e-3


def half_cosine_bank(warped_bins: np.ndarray, lo: float, hi: float, n_filters: int) -> np.ndarray:
    """
    `n_filters` filters, each a half cycle of a cosine on a warped frequency
    axis, centred at equal intervals from `lo` to `hi` (inclusive), each
    spanning two intervals, so adjacent filters overlap by 50% and their
    squared responses sum to one between `lo` and `hi`.

    warped_bins: (n_bins,), each rfft bin's position on the warped axis
    returns: (n_filters, n_bins)
    """
    centers = np.linspace(lo, hi, n_filters)
    spacing = (hi - lo) / (n_filters - 1)
    d = (warped_bins[None, :] - centers[:, None]) / spacing
    return np.where(np.abs(d) < 1, np.cos(np.pi * d / 2), 0.).astype(np.float32)


def analytic_filter(x: jnp.ndarray, responses: jnp.ndarray) -> jnp.ndarray:
    """
    Filter `x` with each (real, zero-phase) frequency response, keeping only
    positive frequencies, which gives each band's analytic signal: its real
    part is the filtered signal and its magnitude is the Hilbert envelope.
    Circular.

    x: (..., n)
    responses: (n_filters, n // 2 + 1)
    returns: (..., n_filters, n), complex
    """
    n = x.shape[-1]
    spec = jnp.fft.rfft(x, axis=-1)[..., None, :] * responses
    # double the strictly positive frequencies; DC and Nyquist stay as they are
    weights = jnp.ones(n // 2 + 1).at[1:(n + 1) // 2].set(2.)
    spec = spec * weights
    negative = jnp.zeros(spec.shape[:-1] + (n - spec.shape[-1],), dtype=spec.dtype)
    return jnp.fft.ifft(jnp.concatenate([spec, negative], axis=-1), axis=-1)


def gammatone_spectra(
        centers_hz: np.ndarray, bandwidths_hz: np.ndarray, samplerate: float,
        length: int, n_fft: int, order: int = 4) -> np.ndarray:
    """
    Complex gammatone filters, t^(order - 1) exp(-2 pi b t) exp(2 pi i f t)
    for t >= 0: causal, and (nearly) analytic, so the magnitude of the output
    is an envelope that depends only on the past.  Each is scaled so its
    peak gain is 2, matching `analytic_filter`'s convention (so the real
    part has unit gain at the centre frequency).

    returns: (n_filters, n_fft), complex frequency responses
    """
    t = np.arange(length)[None, :] / samplerate
    b = bandwidths_hz[:, None]
    ir = t ** (order - 1) * np.exp(-2 * np.pi * b * t) * np.exp(2j * np.pi * centers_hz[:, None] * t)
    spectra = np.fft.fft(ir, n=n_fft, axis=-1)
    spectra = 2 * spectra / np.abs(spectra).max(axis=-1, keepdims=True)
    return spectra.astype(np.complex64)


def next_pow2(n: int) -> int:
    return 1 << (int(n) - 1).bit_length()


def causal_filter(x: jnp.ndarray, spectra: jnp.ndarray) -> jnp.ndarray:
    """
    Linear (zero-padded, not circular) convolution of `x` with each complex
    impulse response, cropped to `x`'s length, so output `t` depends only on
    input `<= t`.

    x: (..., n)
    spectra: (n_filters, n_fft), with n_fft >= n + the impulse responses' length
    returns: (..., n_filters, n), complex
    """
    n = x.shape[-1]
    spec = jnp.fft.fft(x, n=spectra.shape[-1], axis=-1)[..., None, :] * spectra
    return jnp.fft.ifft(spec, axis=-1)[..., :n]


def correlate(a: jnp.ndarray, b: jnp.ndarray, lags: np.ndarray, causal: bool) -> jnp.ndarray:
    """
    mean over t of a[t] * b[t + lag], for each (possibly negative) lag, along
    the last axis.  Circular, or (if `causal`) zero-padded, so nothing wraps
    around.  Divided by the full length either way, as the paper does.
    """
    n = a.shape[-1]
    m = 2 * n if causal else n
    spec = jnp.conj(jnp.fft.rfft(a, n=m, axis=-1)) * jnp.fft.rfft(b, n=m, axis=-1)
    full = jnp.fft.irfft(spec, n=m, axis=-1) / n
    return full[..., np.asarray(lags) % m]


def pool(x: jnp.ndarray, factor: int) -> jnp.ndarray:
    """Average-pool the last axis by `factor` (which must divide it)"""
    return x.reshape(x.shape[:-1] + (x.shape[-1] // factor, factor)).mean(axis=-1)


# ---------------------------------------------------------------------------
# the shared front end

class Frontend(NamedTuple):
    samplerate: int
    n_samples: int
    # causal filters and zero-padded (not circular) correlations
    causal: bool
    # compare level-dependent statistics (`power`, `scat1`) as shapes across
    # bands, divided by their sums, so the overall level doesn't matter
    scale_invariant: bool
    # (n_bands, n_samples // 2 + 1), real, zero-phase responses; or, if
    # `causal`, (n_bands, n_fft), complex gammatone responses
    cochlear: jnp.ndarray
    cochlear_hz: np.ndarray
    # log envelopes, for the envelope statistics, are average-pooled by this
    # much: enough to keep the widest band's envelope, so most bands' are
    # still oversampled, but far less than at the full rate
    env_pool: int
    # envelope autocorrelation (and increment skewness) lags, in pooled
    # envelope frames
    acorr_lags: np.ndarray
    # positive lags, in pooled envelope frames, for lagged cross-band
    # correlations (each is used with both signs)
    lagcorr_lags: np.ndarray
    n_neighbours: int
    # (n_bands, n_ratios): for each band and harmonic ratio, the band nearest
    # ratio * its centre, and whether that band is within half a band's
    # spacing of it (if not, the pair is zero in both target and synthesis)
    harmonic_partners: np.ndarray
    harmonic_valid: np.ndarray
    # envelopes are average-pooled by this much for `gram` and `scattering`
    pool_factor: int
    # (n_mod, n_pooled // 2 + 1); or, if `causal`, (n_mod, n_fft), complex
    modulation: jnp.ndarray
    modulation_hz: np.ndarray
    # (n_features, n_bands, width), fixed and random
    gram_kernels: jnp.ndarray


# gammatone `b` as a fraction of a band's spacing: 1.019 ERB / 1.2 ERB, i.e.,
# the usual 1.019 ERB gammatones on the paper's spacing
GAMMATONE_B_PER_SPACING = 1.019 / 1.2


def frequency_scale(args, high_hz: float):
    """
    The warped frequency axis on which bands are equally spaced.

    'erb': the paper's.  Glasberg & Moore's ERB number, `--n-bands` bands.
    'vqt': log2(f + gamma), `--bands-per-octave` per octave of (f + gamma).
        Constant-Q (gamma = 0) far above gamma, and widening toward constant
        bandwidth below it, as in Schoerkhuber et al.'s variable-Q
        transform.  (The ERB scale is nearly this, with gamma ~ 229 Hz.)

    returns (warp, unwarp, lo, hi, n_bands)
    """
    if args.bank == 'erb':
        lo, hi = hz_to_erb_number(args.low_hz), hz_to_erb_number(high_hz)
        return hz_to_erb_number, erb_number_to_hz, lo, hi, args.n_bands

    gamma = args.vqt_gamma

    def warp(f):
        return np.log2(np.maximum(f, 0) + gamma + 1e-9)

    def unwarp(w):
        return 2 ** w - gamma

    lo, top = warp(args.low_hz), warp(high_hz)
    n_bands = int(np.floor((top - lo) * args.bands_per_octave)) + 1
    hi = lo + (n_bands - 1) / args.bands_per_octave
    return warp, unwarp, lo, hi, n_bands


# the frontend's large arrays.  Jitted functions take these as arguments,
# rather than closing over them: closed-over arrays become constants embedded
# in the compiled program, which for a large causal bank (e.g. 87 x 262144
# complex responses) is too big to load on the GPU
FRONTEND_ARRAYS = ('cochlear', 'modulation', 'gram_kernels')


def frontend_arrays(fe: 'Frontend') -> Dict[str, jnp.ndarray]:
    return {k: getattr(fe, k) for k in FRONTEND_ARRAYS}


def make_frontend(args) -> Frontend:
    sr, n = args.samplerate, args.n_samples
    bin_hz = np.fft.rfftfreq(n, 1 / sr)

    high_hz = min(args.high_hz, 0.95 * sr / 2)
    warp, unwarp, lo, hi, n_bands = frequency_scale(args, high_hz)
    centres = np.linspace(lo, hi, n_bands)
    cochlear_hz = unwarp(centres)
    spacing = (hi - lo) / (n_bands - 1)
    # each band's spacing from its neighbours, in Hz (its -3 dB width, for the
    # half-cosine filters)
    spacing_hz = unwarp(centres + spacing / 2) - unwarp(centres - spacing / 2)

    if args.causal:
        # 1.019 ERB, the usual gammatone bandwidth, for the paper's 1.2 ERB
        # spacing; the same proportion for any other bank
        bandwidths = GAMMATONE_B_PER_SPACING * spacing_hz
        # long enough for the narrowest band to decay by ~70 dB
        length = args.gammatone_length or int(np.ceil(16 / (2 * np.pi * bandwidths.min()) * sr))
        cochlear = gammatone_spectra(cochlear_hz, bandwidths, sr, length, next_pow2(n + length))
    else:
        cochlear = half_cosine_bank(warp(bin_hz), lo, hi, n_bands)

    if args.envelope_pool:
        env_pool = args.envelope_pool
    else:
        # an envelope's bandwidth is about its band's; keep 2x the widest
        env_pool = 2 ** int(np.floor(np.log2(max(1., sr / (2 * spacing_hz.max())))))
    env_sr = sr / env_pool

    acorr_lags = np.unique(np.maximum(1, np.round(
        np.geomspace(args.acorr_min_ms, args.acorr_max_ms, args.n_acorr_lags) * env_sr / 1000)).astype(int))
    lagcorr_lags = np.unique(np.maximum(1, np.round(np.asarray(args.lagcorr_ms) * env_sr / 1000)).astype(int))

    # partners at harmonic ratios, matched on the warped axis
    partner_hz = cochlear_hz[:, None] * np.asarray(args.harmonic_ratios)[None, :]
    partner_warped = warp(partner_hz)
    harmonic_partners = np.clip(np.round((partner_warped - lo) / spacing), 0, n_bands - 1).astype(int)
    harmonic_valid = (np.abs(centres[harmonic_partners] - partner_warped) <= spacing / 2).astype(np.float32)

    pooled_sr = sr / args.pool_factor
    pooled_hz = np.fft.rfftfreq(n // args.pool_factor, 1 / pooled_sr)
    mod_lo, mod_hi = np.log2(args.mod_low_hz), np.log2(min(args.mod_high_hz, 0.9 * pooled_sr / 2))
    modulation_hz = 2 ** np.linspace(mod_lo, mod_hi, args.n_mod_bands)
    if args.causal:
        # roughly octave-wide: an order-4 gammatone's -3 dB bandwidth is ~0.87 b
        n_pooled = n // args.pool_factor
        modulation = gammatone_spectra(
            modulation_hz, 0.8 * modulation_hz, pooled_sr, n_pooled, 2 * n_pooled)
    else:
        modulation = half_cosine_bank(
            np.log2(np.maximum(pooled_hz, 1e-6)), mod_lo, mod_hi, args.n_mod_bands)

    gram_kernels = jax.random.normal(
        jax.random.key(args.gram_seed), (args.gram_features, n_bands, args.gram_width))
    gram_kernels = gram_kernels / np.sqrt(n_bands * args.gram_width)

    return Frontend(
        samplerate=sr, n_samples=n, causal=args.causal, scale_invariant=args.scale_invariant,
        cochlear=jnp.asarray(cochlear), cochlear_hz=cochlear_hz, env_pool=env_pool,
        acorr_lags=acorr_lags, lagcorr_lags=lagcorr_lags, n_neighbours=args.n_neighbours,
        harmonic_partners=harmonic_partners, harmonic_valid=harmonic_valid,
        pool_factor=args.pool_factor,
        modulation=jnp.asarray(modulation), modulation_hz=modulation_hz,
        gram_kernels=gram_kernels)


# log envelopes are floored this far below each band's mean envelope
# (-80 dB), rather than at a fixed value, so they're scale-invariant
ENVELOPE_FLOOR = 1e-4


def log_envelope(env: jnp.ndarray) -> jnp.ndarray:
    floor = ENVELOPE_FLOOR * env.mean(axis=-1, keepdims=True) + 1e-20
    return jnp.log(env + floor)


def subbands(fe: Frontend, x: jnp.ndarray):
    """
    returns (real subbands, envelopes, log envelopes): the first two
    (n_bands, n_samples), the last (n_bands, n_samples // env_pool),
    average-pooled before the log
    """
    if fe.causal:
        analytic = causal_filter(x, fe.cochlear)
    else:
        analytic = analytic_filter(x, fe.cochlear)
    env = jnp.abs(analytic)
    return analytic.real, env, log_envelope(pool(env, fe.env_pool))


def standardize(x: jnp.ndarray, axis: int = -1) -> jnp.ndarray:
    x = x - x.mean(axis=axis, keepdims=True)
    return x / (jnp.sqrt((x ** 2).mean(axis=axis, keepdims=True)) + 1e-8)


# ---------------------------------------------------------------------------
# statistic families: (frontend, x) -> {group name: array}

def mcdermott2009_stats(fe: Frontend, x: jnp.ndarray) -> Dict[str, jnp.ndarray]:
    sub, _, log_env = subbands(fe, x)

    power = (sub ** 2).mean(axis=-1)
    # floor power before squaring (1e-18 ** 2 is still a normal float32), so
    # quiet bands' kurtosis doesn't depend on level
    kurtosis = (sub ** 4).mean(axis=-1) / jnp.maximum(power, 1e-18) ** 2

    # correlation coefficients with the next `n_neighbours` bands up; pairs
    # past the top band are zero in both target and synthesis
    z = standardize(log_env)
    n_bands = z.shape[0]
    envcorr = []
    for d in range(1, fe.n_neighbours + 1):
        c = (z[:-d] * z[d:]).mean(axis=-1)
        envcorr.append(jnp.pad(c, (0, d)))
    envcorr = jnp.stack(envcorr, axis=-1)

    # normalized autocorrelation (circular, or zero-padded if causal)
    envacorr = correlate(z, z, fe.acorr_lags, fe.causal)

    assert envcorr.shape == (n_bands, fe.n_neighbours)
    if fe.scale_invariant:
        # the spectral shape: each band's share of the total power
        power = power / (power.sum() + 1e-12)

    return dict(power=power, kurtosis=kurtosis, envcorr=envcorr, envacorr=envacorr)


def pooled_envelopes(fe: Frontend, x: jnp.ndarray):
    _, env, _ = subbands(fe, x)
    env = pool(env, fe.pool_factor)
    return env, log_envelope(env)


def gram_stats(fe: Frontend, x: jnp.ndarray) -> Dict[str, jnp.ndarray]:
    _, log_env = pooled_envelopes(fe, x)
    # remove the per-band level (the spectrum is `power`'s job) but keep
    # each band's dynamics
    log_env = log_env - log_env.mean(axis=-1, keepdims=True)
    width = fe.gram_kernels.shape[-1]
    if fe.causal:
        # zeros before the start, so each feature sees only this frame and
        # the `width - 1` before it (the conv is a cross-correlation)
        padded = jnp.pad(log_env, ((0, 0), (width - 1, 0)))
    else:
        # circular padding, so every frame counts equally
        padded = jnp.concatenate([log_env, log_env[:, :width - 1]], axis=-1)
    features = jax.lax.conv_general_dilated(
        padded[None], fe.gram_kernels, window_strides=(1,), padding='VALID')[0]
    features = jax.nn.relu(features)
    gram = features @ features.T / features.shape[-1]
    return dict(gram=gram)


def scattering_stats(fe: Frontend, x: jnp.ndarray) -> Dict[str, jnp.ndarray]:
    env, _ = pooled_envelopes(fe, x)
    s1 = env.mean(axis=-1)
    # (n_bands, n_mod, n_frames)
    if fe.causal:
        modulated = jnp.abs(causal_filter(env, fe.modulation))
    else:
        modulated = jnp.abs(analytic_filter(env, fe.modulation))
    s2 = modulated.mean(axis=-1) / (s1[:, None] + 1e-8)
    if fe.scale_invariant:
        # s2 is already a ratio; normalize s1 after using it
        s1 = s1 / (s1.sum() + 1e-12)
    return dict(scat1=s1, scat2=s2)


def asymmetry_stats(fe: Frontend, x: jnp.ndarray) -> Dict[str, jnp.ndarray]:
    """
    Statistics that change when time is reversed (everything above is, or
    nearly is, blind to the direction of time):

        `envincskew` (n_bands, n_lags): the skewness of each band's log
            envelope *increments*, l(t + lag) - l(t), at the autocorrelation
            lags.  Sharp attacks and slow decays make large rises rare and
            small falls common: positive skew.  Reversal negates it.
        `envlagcorr` (n_bands, n_neighbours, 2 * n_lagcorr): correlations
            between band n's log envelope at t and band n + d's at t + lag,
            for negative and positive lags, i.e., which band leads.
            Reversal swaps the two signs of lag.
    """
    _, _, log_env = subbands(fe, x)

    skews = []
    for lag in fe.acorr_lags:
        if fe.causal:
            d = log_env[:, lag:] - log_env[:, :-lag]
        else:
            d = jnp.roll(log_env, -int(lag), axis=-1) - log_env
        d = d - d.mean(axis=-1, keepdims=True)
        skews.append((d ** 3).mean(axis=-1) / ((d ** 2).mean(axis=-1) ** 1.5 + 1e-12))
    envincskew = jnp.stack(skews, axis=-1)

    z = standardize(log_env)
    lags = np.concatenate([-fe.lagcorr_lags[::-1], fe.lagcorr_lags])
    lagcorr = []
    for d in range(1, fe.n_neighbours + 1):
        c = correlate(z[:-d], z[d:], lags, fe.causal)
        lagcorr.append(jnp.pad(c, ((0, d), (0, 0))))
    envlagcorr = jnp.stack(lagcorr, axis=1)

    return dict(envincskew=envincskew, envlagcorr=envlagcorr)


def harmonic_stats(fe: Frontend, x: jnp.ndarray) -> Dict[str, jnp.ndarray]:
    """
    `envharmcorr` (n_bands, n_ratios): the correlation coefficient between
    each band's log envelope and that of the band nearest `ratio` times its
    centre frequency, for each of `--harmonic-ratios`.  Partials of one note
    rise and fall together, so this measures harmonicity (comodulation),
    which `envcorr`'s nearest neighbours can't see.  Most useful with
    `--bank vqt`, where partials are resolved.  Pairs with no band near
    the ratio are zero in both target and synthesis.
    """
    _, _, log_env = subbands(fe, x)
    z = standardize(log_env)
    # (n_bands, n_ratios, n_frames) would be large; correlate ratio by ratio
    corrs = [(z * z[fe.harmonic_partners[:, r]]).mean(axis=-1) for r in range(fe.harmonic_partners.shape[1])]
    return dict(envharmcorr=jnp.stack(corrs, axis=-1) * fe.harmonic_valid)


STAT_FAMILIES: Dict[str, Callable[[Frontend, jnp.ndarray], Dict[str, jnp.ndarray]]] = {
    'mcdermott2009': mcdermott2009_stats,
    'gram': gram_stats,
    'scattering': scattering_stats,
    'asymmetry': asymmetry_stats,
    'harmonic': harmonic_stats,
}

# How each group is compared:
#   'log'       mean squared difference of logs (for positive statistics that
#               span orders of magnitude; 1.0 is a factor of e everywhere)
#   'linear'    mean squared difference (bounded statistics, e.g. correlations)
#   'relative'  squared error, relative to the target's squared norm
GROUP_KINDS = {
    'power': 'log',
    'kurtosis': 'log',
    'envcorr': 'linear',
    'envacorr': 'linear',
    'gram': 'relative',
    'scat1': 'log',
    'scat2': 'log',
    'envincskew': 'linear',
    'envlagcorr': 'linear',
    'envharmcorr': 'linear',
}

# defaults for --weights; the correlations' squared errors are small next to
# the log-domain groups', and are otherwise slow to converge
DEFAULT_WEIGHTS = {
    'envcorr': 10.,
    'envacorr': 10.,
    'envincskew': 10.,
    'envlagcorr': 10.,
    'envharmcorr': 10.,
}


def group_loss(kind: str, synth: jnp.ndarray, target: jnp.ndarray) -> jnp.ndarray:
    if kind == 'log':
        return ((jnp.log(synth + 1e-12) - jnp.log(target + 1e-12)) ** 2).mean()
    if kind == 'linear':
        return ((synth - target) ** 2).mean()
    if kind == 'relative':
        return ((synth - target) ** 2).sum() / ((target ** 2).sum() + 1e-12)
    raise ValueError(kind)


def stat_snr_db(synth: jnp.ndarray, target: jnp.ndarray) -> jnp.ndarray:
    """The paper's convergence measure: |target|^2 / |synth - target|^2, in dB"""
    return 10 * jnp.log10((target ** 2).sum() / (((synth - target) ** 2).sum() + 1e-20))


def make_statistics(families):
    def statistics(fe: Frontend, x: jnp.ndarray) -> Dict[str, jnp.ndarray]:
        out = {}
        for family in families:
            out.update(STAT_FAMILIES[family](fe, x))
        return out
    return statistics


# ---------------------------------------------------------------------------
# generators

class IdentityGenerator(eqx.Module):
    """The samples themselves, initialized as Gaussian noise"""
    samples: jnp.ndarray

    def __init__(self, n_samples: int, std: float, key):
        self.samples = jax.random.normal(key, (n_samples,)) * std

    def __call__(self) -> jnp.ndarray:
        return self.samples


GENERATORS = {
    'identity': IdentityGenerator,
}


# ---------------------------------------------------------------------------
# data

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
    return max_norm(audio).astype(np.float32)


def log_spectrogram(x: np.ndarray) -> np.ndarray:
    """(frames, bins), scaled to [0, 1] over a 60 dB range"""
    spec = np.asarray(stft(jnp.asarray(x), 1024, 256, pad=True))
    db = 20 * np.log10(spec / (spec.max() + 1e-12) + 1e-12)
    return np.clip((db + 60) / 60, 0, 1)


# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--wav', type=str, default=None,
                        help='a recording to overfit; defaults to a random MusicNet segment')
    parser.add_argument('--offset-seconds', type=float, default=0., help='--wav only')
    parser.add_argument('--n-samples', type=int, default=2 ** 17, help='~5.9 s at 22050 Hz (the paper used 5 s)')
    parser.add_argument('--samplerate', type=int, default=22050)

    parser.add_argument('--stats', nargs='+', choices=list(STAT_FAMILIES), default=['mcdermott2009'])
    parser.add_argument('--weights', nargs='*', default=[], metavar='GROUP=WEIGHT',
                        help=f'per-group loss weights (default {DEFAULT_WEIGHTS}, else 1); groups: {", ".join(GROUP_KINDS)}')

    group = parser.add_argument_group('cochlear filterbank (the paper)')
    group.add_argument('--bank', choices=['erb', 'vqt'], default='erb',
                       help="'erb': the paper's ERB-spaced bands (--n-bands).  'vqt': variable-Q, bands "
                            "equally spaced on log2(f + --vqt-gamma), --bands-per-octave of them, fine enough "
                            "to resolve partials")
    group.add_argument('--n-bands', type=int, default=30, help="'erb' only")
    group.add_argument('--bands-per-octave', type=float, default=12., help="'vqt' only")
    group.add_argument('--vqt-gamma', type=float, default=50.,
                       help="'vqt' only: Hz.  Bands approach constant bandwidth below this, so the lowest "
                            "aren't impractically narrow (and slow); 0 is constant-Q")
    group.add_argument('--low-hz', type=float, default=20.)
    group.add_argument('--high-hz', type=float, default=14000., help="clipped to 95%% of Nyquist")
    group.add_argument('--n-neighbours', type=int, default=4, help='envelope correlations with this many bands up')
    group.add_argument('--n-acorr-lags', type=int, default=25)
    group.add_argument('--acorr-min-ms', type=float, default=2.)
    group.add_argument('--acorr-max-ms', type=float, default=500.)
    group.add_argument('--scale-invariant', action='store_true',
                       help="ignore overall level: match `power` (and `scattering`'s `scat1`) as shapes across "
                            "bands, divided by their sums.  Every other statistic is already scale-invariant")
    group.add_argument('--causal', action='store_true',
                       help='causal complex gammatone filters (cochlear and modulation) instead of zero-phase '
                            'half-cosines, and zero-padded instead of circular correlations and convolutions')
    group.add_argument('--gammatone-length', type=int, default=None,
                       help='--causal: impulse response length, in samples; defaults to enough for the '
                            "narrowest band's to decay by ~70 dB")
    group.add_argument('--envelope-pool', type=int, default=None,
                       help='average-pool envelopes by this much (a power of two) before the envelope '
                            "statistics; defaults to the most that keeps the widest band's envelope.  "
                            "1 is the full rate, as in the paper")

    group = parser.add_argument_group('harmonic')
    group.add_argument('--harmonic-ratios', type=float, nargs='+', default=[2., 3., 4., 1.5, 4 / 3, 1.25],
                       help='correlate each band with the band nearest each of these multiples of its centre')

    group = parser.add_argument_group('asymmetry')
    group.add_argument('--lagcorr-ms', type=float, nargs='+', default=[2., 5., 10., 20., 50., 100., 200.],
                       help='lags for cross-band envelope correlations, each used with both signs')

    group = parser.add_argument_group('gram and scattering')
    group.add_argument('--pool-factor', type=int, default=32, help='envelope pooling (~689 Hz frames at 22050 Hz)')
    group.add_argument('--n-mod-bands', type=int, default=10)
    group.add_argument('--mod-low-hz', type=float, default=0.5)
    group.add_argument('--mod-high-hz', type=float, default=200.)
    group.add_argument('--gram-features', type=int, default=256)
    group.add_argument('--gram-width', type=int, default=64, help='random kernel width, in pooled frames')
    group.add_argument('--gram-seed', type=int, default=1234)

    group = parser.add_argument_group('optimization')
    group.add_argument('--generator', choices=list(GENERATORS), default='identity')
    group.add_argument('--lr', type=float, default=1e-2)
    group.add_argument('--n-steps', type=int, default=0, help='0 runs until interrupted')
    group.add_argument('--log-every', type=int, default=50)
    group.add_argument('--seed', type=int, default=0)

    parser.add_argument('--collection', type=str, default='jax_sound_texture_loss.sqlite')
    parser.add_argument('--collection-size-limit-mb', type=float, default=2048,
                        help='oldest results are deleted past this size; 0 for no limit')
    parser.add_argument('--port', type=int, default=9993)
    parser.add_argument('--no-serve', action='store_true', help='just optimize and print')
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.n_samples % args.pool_factor:
        parser.error('--pool-factor must divide --n-samples')
    if args.envelope_pool and args.n_samples % args.envelope_pool:
        parser.error('--envelope-pool must divide --n-samples')

    weights = dict(DEFAULT_WEIGHTS)
    for item in args.weights:
        name, _, value = item.partition('=')
        if name not in GROUP_KINDS:
            parser.error(f'unknown group {name!r}; choose from {", ".join(GROUP_KINDS)}')
        weights[name] = float(value)

    fe = make_frontend(args)
    statistics = make_statistics(args.stats)
    print(f'cochlear centres (Hz): {np.round(fe.cochlear_hz).astype(int).tolist()}')
    print(f'{len(fe.cochlear_hz)} bands; envelope statistics at {args.samplerate / fe.env_pool:.0f} Hz '
          f'(pooled by {fe.env_pool})')
    print(f'envelope autocorrelation lags (ms): '
          f'{np.round(fe.acorr_lags * fe.env_pool * 1000 / args.samplerate, 1).tolist()}')
    if 'harmonic' in args.stats:
        print(f'harmonic pairs found, per ratio {args.harmonic_ratios}: {fe.harmonic_valid.sum(axis=0).astype(int).tolist()}')
    if 'scattering' in args.stats:
        print(f'modulation centres (Hz): {np.round(fe.modulation_hz, 2).tolist()}')

    target = load_target(args)
    arrays = frontend_arrays(fe)
    target_stats = jax.jit(lambda a, x: statistics(fe._replace(**a), x))(arrays, jnp.asarray(target))
    groups = list(target_stats)
    print('groups:', {g: tuple(v.shape) for g, v in target_stats.items()})

    key = jax.random.key(args.seed)
    rms = float(np.sqrt((target ** 2).mean()))
    generator = GENERATORS[args.generator](args.n_samples, rms, key)

    optimizer = optax.adam(args.lr)
    opt_state = optimizer.init(eqx.filter(generator, eqx.is_inexact_array))

    def loss_fn(gen, arrays):
        synth_stats = statistics(fe._replace(**arrays), gen())
        losses = {g: group_loss(GROUP_KINDS[g], synth_stats[g], target_stats[g]) for g in groups}
        total = sum(weights.get(g, 1.) * losses[g] for g in groups)
        snrs = {g: stat_snr_db(synth_stats[g], target_stats[g]) for g in groups}
        return total, (losses, snrs)

    @eqx.filter_jit
    def train_step(gen, opt_state, arrays):
        (total, aux), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(gen, arrays)
        updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(gen, eqx.is_inexact_array))
        return eqx.apply_updates(gen, updates), opt_state, total, aux

    if not args.no_serve:
        size_limit_mb = args.collection_size_limit_mb if args.collection_size_limit_mb > 0 else None
        collection = SqliteCollection(path=args.collection, size_limit_mb=size_limit_mb)
        target_audio, synth_audio = loggers(
            # no name may be a prefix of another: conjure finds a function's
            # results by key prefix, so 'target' would also pick up
            # 'targetspec' results
            ['targetaudio', 'synthaudio'],
            'audio/wav',
            lambda x: encode_audio(x, samplerate=args.samplerate),
            collection)
        target_spec, synth_spec = loggers(
            ['targetspec', 'synthspec'],
            SupportedContentType.Spectrogram.value,
            lambda x: x,
            collection,
            NumpySerializer(),
            NumpyDeserializer())
        serve_conjure(
            [target_audio, synth_audio, target_spec, synth_spec],
            port=args.port,
            n_workers=1,
            web_components_version='0.0.101')
        target_audio(target)
        target_spec(log_spectrogram(target))

    print(f'jax backend: {jax.default_backend()}')
    start = time.perf_counter()
    for i in itertools.count():
        if args.n_steps and i >= args.n_steps:
            break
        generator, opt_state, total, (losses, snrs) = train_step(generator, opt_state, arrays)

        if i % args.log_every == 0:
            elapsed = time.perf_counter() - start
            parts = '  '.join(f'{g} {float(losses[g]):.2e} ({float(snrs[g]):.1f}dB)' for g in groups)
            print(f'{i:>6} {elapsed:>6.1f}s  loss {float(total):.3e}  {parts}')
            if not args.no_serve:
                synth = np.asarray(generator())
                synth_audio(max_norm(synth))
                synth_spec(log_spectrogram(synth))


if __name__ == '__main__':
    main()
