"""
A spiking auditory-nerve loss, in jax, starting with population (level)
coding, tested by overfitting raw samples to a single target.

The torch `SpikingModel` (spiking.py) encodes *place* (a gammatone channel)
and *periodicity* (spike-train spectra over short windows), but its spikes
are `normalized > 0`: one binary unit per channel and sample, so loudness is
thrown away.  Here every channel gets a population of fibers instead.

Front end
---------
    x -> causal gammatone bank (ERB-spaced) -> half-wave rectify
      -> inner-hair-cell lowpass (`--ihc-cutoff-hz`; phase locking fades
         above it, as in the real IHC)
      -> level L(c, t) in dBFS

Population (level) coding
-------------------------
Each channel has `--n-fibers` fibers whose thresholds are evenly spaced over
[`--min-db`, `--max-db`] (cf. high/medium/low spontaneous-rate fibers, whose
thresholds stagger across the dynamic range).  Fiber k fires at t with

    p(c, k, t) = p_spont + (p_max - p_spont) * sigmoid((L(c, t) - theta_k) / slope)

so a louder sound recruits more fibers (and, through the filters' skirts,
more channels).  `p_max` and `p_spont` are given as rates in Hz.

`--population expected` (mean field) compares p directly.
`--population sampled` draws Bernoulli spikes s = [u < p] each step and
compares spike sets, with gradients through either a straight-through
estimator or a binary-concrete relaxation (`--estimator`).

Things worth knowing before reading the results
-----------------------------------------------
    * With sharp sigmoids, the fibers that disagree between target and
      reconstruction are exactly those whose thresholds lie between the two
      levels, so the per-fiber L1 is |L_target - L_synth| / threshold spacing:
      an L1 in dB, clipped to the population's dynamic range, whose gradient
      doesn't shrink as the levels approach.  The mean-field population is,
      in effect, a log-compressed, range-limited envelope.
    * Sampling with *shared* uniforms (`--noise shared`; common random
      numbers) makes E|s_t - s_r| = |p_t - p_r| and E[AND] / E[OR] =
      sum min / sum max, so the sampled loss is an unbiased, noisier
      estimate of the expected one.  With *independent* uniforms,
      E|s_t - s_r| = p_t + p_r - 2 p_t p_r, which is minimized at p_r in
      {0, 1}, not at p_t: it pushes every fiber to fire always or never.
      `--noise independent` is there to see that.  (With the
      straight-through estimator the *gradient* is linear in the spikes, so
      its expectation doesn't depend on the coupling, only its variance does;
      the bias shows up with `--estimator concrete`.)
    * So sampling only buys something once the spike process is
      history-dependent (refractoriness, adaptation), where no closed-form
      mean field exists.  That's the next step.

Losses
------
    `--distance l1`       mean |a - b| over fibers, channels and samples
    `--distance jaccard`  1 - sum min(a, b) / sum max(a, b); for spikes, 1 -
                          |AND| / |OR| (the "intersection" of firing fibers)
    `--periodicity-weight` (default 0, off) adds the torch model's
    periodicity term on each channel's population count (the PSTH): |rfft|
    of overlapping windows, top-k sparsified on the way forward, dense on the
    way back.

Diagnostics, outside the loss: the error in channel levels (RMS over
`--diag-frame` samples, in dB, where the target is within the population's
range) and in overall RMS.

Usage
-----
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

from hyper_rnn import batch_stream, max_norm, stft
from jax_sound_texture_loss import (
    GAMMATONE_B_PER_SPACING, causal_filter, erb_number_to_hz, gammatone_spectra, hz_to_erb_number, next_pow2)

DB_FLOOR = -140.


# ---------------------------------------------------------------------------
# front end

class Frontend(NamedTuple):
    samplerate: int
    centres_hz: np.ndarray
    # (n_channels, n_fft), complex gammatone responses
    cochlear: jnp.ndarray
    # (n_fft2,), complex: a one-pole IHC lowpass, or None
    ihc: jnp.ndarray
    # (n_fibers,), dBFS
    thresholds: jnp.ndarray
    slope_db: float
    p_spont: float
    p_max: float


ARRAYS = ('cochlear', 'ihc', 'thresholds')


def make_frontend(args) -> Frontend:
    sr, n = args.samplerate, args.n_samples
    high_hz = min(args.high_hz, 0.95 * sr / 2)
    lo, hi = hz_to_erb_number(args.low_hz), hz_to_erb_number(high_hz)
    centres = np.linspace(lo, hi, args.n_channels)
    spacing = (hi - lo) / (args.n_channels - 1)
    centres_hz = erb_number_to_hz(centres)
    spacing_hz = erb_number_to_hz(centres + spacing / 2) - erb_number_to_hz(centres - spacing / 2)
    bandwidths = GAMMATONE_B_PER_SPACING * spacing_hz
    length = int(np.ceil(16 / (2 * np.pi * bandwidths.min()) * sr))
    cochlear = gammatone_spectra(centres_hz, bandwidths, sr, length, next_pow2(n + length))

    ihc = None
    if args.ihc_cutoff_hz > 0:
        a = np.exp(-2 * np.pi * args.ihc_cutoff_hz / sr)
        lp_len = int(np.ceil(np.log(1e-4) / np.log(a)))
        kernel = (1 - a) * a ** np.arange(lp_len)
        ihc = np.fft.fft(kernel, n=next_pow2(n + lp_len)).astype(np.complex64)

    return Frontend(
        samplerate=sr,
        centres_hz=centres_hz,
        cochlear=jnp.asarray(cochlear),
        ihc=None if ihc is None else jnp.asarray(ihc),
        thresholds=jnp.linspace(args.min_db, args.max_db, args.n_fibers),
        slope_db=args.slope_db,
        p_spont=args.spont_rate_hz / sr,
        p_max=args.max_rate_hz / sr,
    )


def drive(fe: Frontend, x: jnp.ndarray) -> jnp.ndarray:
    """(n_channels, n): rectified, IHC-lowpassed basilar membrane motion"""
    n = x.shape[-1]
    bm = jnp.real(causal_filter(x, fe.cochlear))
    d = jax.nn.relu(bm)
    if fe.ihc is not None:
        d = jnp.real(jnp.fft.ifft(jnp.fft.fft(d, n=fe.ihc.shape[-1], axis=-1) * fe.ihc, axis=-1))[..., :n]
        d = jax.nn.relu(d)  # ifft round-off
    return d


def to_db(x: jnp.ndarray) -> jnp.ndarray:
    return 20 * jnp.log10(x + 10 ** (DB_FLOOR / 20))


def firing_probability(fe: Frontend, x: jnp.ndarray) -> jnp.ndarray:
    """(n_channels, n_fibers, n)"""
    level = to_db(drive(fe, x))
    recruited = jax.nn.sigmoid((level[:, None, :] - fe.thresholds[None, :, None]) / fe.slope_db)
    return fe.p_spont + (fe.p_max - fe.p_spont) * recruited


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


def distance(name: str, a: jnp.ndarray, b: jnp.ndarray, spikes: bool) -> jnp.ndarray:
    """
    For probabilities, |a - b| and min / max.  For spikes, the forms that
    agree with those on {0, 1} but have the right gradient at ties, which
    are the common case: XOR = (a - b)^2, AND = ab, OR = a + b - ab.  (jax
    takes d|x|/dx = 1 at 0, and splits min / max gradients 0.5 / 0.5 at a
    tie, so with the plain forms every fiber that's silent in both pushes
    its firing probability *up*.)
    """
    if name == 'l1':
        return ((a - b) ** 2).mean() if spikes else jnp.abs(a - b).mean()
    if name == 'jaccard':
        if spikes:
            both, either = a * b, a + b - a * b
        else:
            both, either = jnp.minimum(a, b), jnp.maximum(a, b)
        return 1 - both.sum() / (either.sum() + 1e-8)
    raise ValueError(name)


def periodicity(counts: jnp.ndarray, window: int, k: int) -> jnp.ndarray:
    """
    The torch SpikingModel's second layer: |rfft| over windows of `window`
    samples, hop window // 4, top-k on the way forward, dense on the way back

    counts: (n_channels, n)
    returns: (n_channels, n_frames, window // 2 + 1)
    """
    hop = window // 4
    c, n = counts.shape
    n_frames = -(-n // hop)
    blocks = jnp.pad(counts, ((0, 0), (0, (n_frames + 3) * hop - n))).reshape(c, n_frames + 3, hop)
    frames = jnp.concatenate([blocks[:, i:i + n_frames] for i in range(4)], axis=-1)
    spec = jnp.abs(jnp.fft.rfft(frames, axis=-1))
    kth = jax.lax.top_k(spec, k)[0][..., -1:]
    sparse = jnp.where(spec >= kth, spec, 0.)
    return spec + jax.lax.stop_gradient(sparse - spec)


# ---------------------------------------------------------------------------
# diagnostics

def channel_levels_db(fe: Frontend, x: jnp.ndarray, frame: int) -> jnp.ndarray:
    """(n_channels, n_frames): RMS of each channel's drive, per frame, in dBFS"""
    d = drive(fe, x)
    d = d[:, :d.shape[-1] // frame * frame].reshape(d.shape[0], -1, frame)
    return 10 * jnp.log10((d ** 2).mean(axis=-1) + 10 ** (DB_FLOOR / 10))


def rms_db(x) -> float:
    return float(10 * np.log10((np.asarray(x) ** 2).mean() + 1e-14))


def rate_image(fe: Frontend, x: jnp.ndarray, frame: int) -> np.ndarray:
    """(frames, channels) mean population firing, scaled to [0, 1]"""
    p = firing_probability(fe, x).sum(axis=1)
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
    parser.add_argument('--wav', type=str, default=None,
                        help='a recording to overfit; defaults to a random MusicNet segment')
    parser.add_argument('--offset-seconds', type=float, default=0., help='--wav only')
    parser.add_argument('--n-samples', type=int, default=2 ** 16)
    parser.add_argument('--samplerate', type=int, default=22050)
    parser.add_argument('--target-gain-db', type=float, default=0.,
                        help='the target is peak-normalized, then scaled by this')

    group = parser.add_argument_group('cochlea')
    group.add_argument('--n-channels', type=int, default=64)
    group.add_argument('--low-hz', type=float, default=40.)
    group.add_argument('--high-hz', type=float, default=10000., help='clipped to 95%% of Nyquist')
    group.add_argument('--ihc-cutoff-hz', type=float, default=3000., help='0 disables the IHC lowpass')

    group = parser.add_argument_group('population')
    group.add_argument('--n-fibers', type=int, default=16, help='per channel')
    group.add_argument('--min-db', type=float, default=-90., help='lowest fiber threshold, dBFS')
    group.add_argument('--max-db', type=float, default=-10., help='highest fiber threshold, dBFS')
    group.add_argument('--slope-db', type=float, default=3., help='sigmoid width of each rate-level function')
    group.add_argument('--max-rate-hz', type=float, default=1000.,
                       help='~1/absolute refractory period; per-sample p_max = this / samplerate')
    group.add_argument('--spont-rate-hz', type=float, default=0.)

    group = parser.add_argument_group('loss')
    group.add_argument('--population', choices=['expected', 'sampled'], default='expected')
    group.add_argument('--distance', choices=['l1', 'jaccard'], default='l1')
    group.add_argument('--noise', choices=['shared', 'independent'], default='shared',
                       help='sampled only: the same uniforms for target and synthesis, or not')
    group.add_argument('--estimator', choices=['st', 'concrete', 'concrete-st'], default='st',
                       help='sampled only: straight-through, binary concrete, or hard-forward concrete')
    group.add_argument('--temperature', type=float, default=0.5, help='concrete estimators only')
    group.add_argument('--population-weight', type=float, default=1.)
    group.add_argument('--periodicity-weight', type=float, default=0.)
    group.add_argument('--periodicity-window', type=int, default=64)
    group.add_argument('--periodicity-k', type=int, default=8)

    group = parser.add_argument_group('optimization')
    group.add_argument('--init-rms-db', type=float, default=-40.,
                       help='the noise the samples start as, dBFS RMS; deliberately not the target level')
    group.add_argument('--lr', type=float, default=1e-3)
    group.add_argument('--n-steps', type=int, default=0, help='0 runs until interrupted')
    group.add_argument('--log-every', type=int, default=50)
    group.add_argument('--diag-frame', type=int, default=256)
    group.add_argument('--seed', type=int, default=0)

    parser.add_argument('--collection', type=str, default='jax_spiking_loss.sqlite')
    parser.add_argument('--collection-size-limit-mb', type=float, default=2048)
    parser.add_argument('--port', type=int, default=9994)
    parser.add_argument('--no-serve', action='store_true', help='just optimize and print')
    return parser


def main():
    args = build_parser().parse_args()

    fe = make_frontend(args)
    arrays = {k: getattr(fe, k) for k in ARRAYS}
    spacing = (args.max_db - args.min_db) / max(1, args.n_fibers - 1)
    print(f'{args.n_channels} channels, {np.round(fe.centres_hz[0])}-{np.round(fe.centres_hz[-1])} Hz; '
          f'{args.n_fibers} fibers each, thresholds {args.min_db}..{args.max_db} dBFS every {spacing:.1f} dB; '
          f'p_max {fe.p_max:.4f}/sample')

    target = load_target(args)
    print(f'target RMS {rms_db(target):.1f} dBFS')

    def bind(a):
        return fe._replace(**a)

    target_p = jax.jit(lambda a, x: firing_probability(bind(a), x))(arrays, jnp.asarray(target))
    target_levels = jax.jit(lambda a, x: channel_levels_db(bind(a), x, args.diag_frame))(arrays, jnp.asarray(target))
    in_range = (target_levels > args.min_db) & (target_levels < args.max_db)
    print(f'target channel-frames within the population range: {float(in_range.mean()) * 100:.0f}%')

    def loss_fn(gen, a, target_p, key):
        f = bind(a)
        synth_p = firing_probability(f, gen())

        if args.population == 'expected':
            t, s = target_p, synth_p
        else:
            k1, k2 = jax.random.split(key)
            u_t = jax.random.uniform(k1, synth_p.shape)
            u_s = u_t if args.noise == 'shared' else jax.random.uniform(k2, synth_p.shape)
            t = (u_t < target_p).astype(synth_p.dtype)
            s = sample_spikes(synth_p, u_s, args.estimator, args.temperature)

        terms = {}
        if args.population_weight:
            terms['population'] = args.population_weight * distance(args.distance, t, s, spikes=args.population == 'sampled')
        if args.periodicity_weight:
            pt = periodicity(t.sum(axis=1), args.periodicity_window, args.periodicity_k)
            ps = periodicity(s.sum(axis=1), args.periodicity_window, args.periodicity_k)
            terms['periodicity'] = args.periodicity_weight * jnp.abs(pt - ps).mean()
        return sum(terms.values()), terms

    optimizer = optax.adam(args.lr)

    @eqx.filter_jit
    def train_step(gen, opt_state, a, target_p, key):
        (total, terms), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(gen, a, target_p, key)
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
            port=args.port, n_workers=1, web_components_version='0.0.101')
        target_audio(target)
        target_spec(log_spectrogram(target))
        target_rate(rate_image(fe, jnp.asarray(target), args.diag_frame))

    print(f'jax backend: {jax.default_backend()}')
    start = time.perf_counter()
    for i in itertools.count():
        if args.n_steps and i >= args.n_steps:
            break
        key, step_key = jax.random.split(key)
        generator, opt_state, total, terms = train_step(generator, opt_state, arrays, target_p, step_key)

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
                synth_rate(rate_image(fe, jnp.asarray(synth), args.diag_frame))


if __name__ == '__main__':
    main()
