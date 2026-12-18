"""
A torch port of `jax_sound_texture_loss.py`'s `mcdermott2009` statistics, with
its `--causal` front end: the sound texture representation of McDermott,
Oxenham & Simoncelli, "Sound Texture Synthesis via Filter Statistics" (WASPAA
2009), as a loss between a target and a reconstruction.

Each signal goes through a bank of ERB-spaced gammatone filters, giving real
subbands and their envelopes, which are average-pooled and logged.  Then, per
example, averaged over the clip:

    within bands
        `power`     (n_bands,) the subband variance
        `kurtosis`  (n_bands,) E[s^4] / E[s^2]^2 (3 for Gaussian noise)
        `envacorr`  (n_bands, n_lags) the normalized autocorrelation of the
                    log envelope, at lags log-spaced from 2 to 500 ms
    between bands
        `envcorr`   (n_bands, n_neighbours) correlation coefficients between
                    the log envelopes of each band and the next few up

`power` and `kurtosis` are compared by the squared difference of their logs,
the correlations by their squared difference, each averaged over the group,
and the loss is the weighted sum over groups (see `DEFAULT_WEIGHTS`).

The statistics are averages over time, so they say nothing about *absolute*
timing: a reconstruction with the target's timbre, density and rhythm, but
with its events somewhere else entirely, has a low loss.

Causality: every subband, envelope and log envelope sample depends only on
input up to its own time (envelope frames, up to the frame's end).  Where this
differs from the jax version:

    * filters are applied in the time domain, rather than by FFT, whose
      round-off leaks (a very little of) the future into the past
    * envelopes have a fixed floor, rather than one relative to the band's
      mean envelope over the whole clip.  It's an amplitude, so this assumes
      (roughly) peak-normalized targets.

It also stays finite, with finite gradients, for silent signals.
"""
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

GROUPS = ('power', 'kurtosis', 'envcorr', 'envacorr')
LOG_GROUPS = ('power', 'kurtosis')

# the correlations' squared errors are small next to the log-domain groups'
DEFAULT_WEIGHTS = {'power': 1., 'kurtosis': 1., 'envcorr': 10., 'envacorr': 10.}

# gammatone `b` as a fraction of a band's spacing: the usual 1.019 ERB
# gammatones, on the paper's 1.2 ERB spacing
GAMMATONE_B_PER_SPACING = 1.019 / 1.2

# the envelopes' floor, -120 dB re: full scale
ENVELOPE_FLOOR = 1e-6
POWER_FLOOR = ENVELOPE_FLOOR ** 2


def hz_to_erb_number(f):
    """Glasberg & Moore (1990): the number of ERBs below frequency `f`"""
    return 21.4 * np.log10(4.37e-3 * f + 1)


def erb_number_to_hz(e):
    return (10 ** (e / 21.4) - 1) / 4.37e-3


def gammatone(center_hz: float, b: float, samplerate: int, order: int = 4) -> np.ndarray:
    """
    A complex gammatone's impulse response, long enough to decay by ~70 dB,
    scaled to a peak gain of 2, so that its output's real part has unit gain
    at the centre frequency, and its output's magnitude is the envelope
    """
    length = int(math.ceil(16 / (2 * np.pi * b) * samplerate))
    t = np.arange(length) / samplerate
    ir = t ** (order - 1) * np.exp(-2 * np.pi * b * t) * np.exp(2j * np.pi * center_hz * t)
    peak = np.abs(np.fft.fft(ir, n=max(2 ** 16, length))).max()
    return 2 * ir / peak


def standardize(x: torch.Tensor) -> torch.Tensor:
    """zero mean and unit variance over the last axis (all zeros, if constant)"""
    x = x - x.mean(dim=-1, keepdim=True)
    return x / torch.sqrt((x ** 2).mean(dim=-1, keepdim=True) + 1e-8)


class TextureLoss(nn.Module):

    def __init__(
            self,
            samplerate: int = 22050,
            n_bands: int = 30,
            low_hz: float = 20.,
            high_hz: float = 14000.,
            n_neighbours: int = 4,
            n_acorr_lags: int = 25,
            acorr_min_ms: float = 2.,
            acorr_max_ms: float = 500.,
            weights: Optional[Dict[str, float]] = None):

        super().__init__()
        self.n_bands = n_bands
        self.n_neighbours = n_neighbours
        self.weights = {**DEFAULT_WEIGHTS, **(weights or {})}
        unknown = set(self.weights) - set(GROUPS)
        if unknown:
            raise ValueError(f'unknown texture groups {sorted(unknown)}; choose from {GROUPS}')

        high_hz = min(high_hz, 0.95 * samplerate / 2)
        centers = np.linspace(hz_to_erb_number(low_hz), hz_to_erb_number(high_hz), n_bands)
        spacing = centers[1] - centers[0]
        centers_hz = erb_number_to_hz(centers)
        spacing_hz = erb_number_to_hz(centers + spacing / 2) - erb_number_to_hz(centers - spacing / 2)

        # an envelope's bandwidth is about its band's; keep 2x the widest
        self.env_pool = 2 ** int(np.floor(np.log2(max(1., samplerate / (2 * spacing_hz.max())))))
        env_sr = samplerate / self.env_pool
        lags_ms = np.geomspace(acorr_min_ms, acorr_max_ms, n_acorr_lags)
        self.acorr_lags: List[int] = np.unique(
            np.maximum(1, np.round(lags_ms * env_sr / 1000)).astype(int)).tolist()

        # impulse responses get shorter as bands get wider.  Neighbouring bands
        # with the same length, to the next power of two, share a convolution.
        irs = [gammatone(f, GAMMATONE_B_PER_SPACING * s, samplerate) for f, s in zip(centers_hz, spacing_hz)]
        groups: Dict[int, List[np.ndarray]] = {}
        for ir in irs:
            size = 2 ** math.ceil(math.log2(len(ir)))
            groups.setdefault(size, []).append(ir)
        self.filter_names = []
        for size, group in groups.items():
            padded = np.stack([np.pad(ir, (0, size - len(ir))) for ir in group])
            # (2 * n_filters, 1, size): real parts, then imaginary.  Flipped,
            # since conv1d is a cross-correlation
            bank = np.concatenate([padded.real, padded.imag])[:, None, ::-1]
            name = f'filters_{size}'
            self.register_buffer(name, torch.from_numpy(bank.copy()).float(), persistent=False)
            self.filter_names.append(name)

    def subbands(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (batch, 1, n_samples)
        returns (real subbands, log envelopes): (batch, n_bands, n_samples) and
        (batch, n_bands, n_samples // env_pool)
        """
        real, imag = [], []
        for name in self.filter_names:
            bank = getattr(self, name)
            # zeros before the start only, so nothing sees the future
            y = F.conv1d(F.pad(x, (bank.shape[-1] - 1, 0)), bank)
            re, im = y.chunk(2, dim=1)
            real.append(re)
            imag.append(im)
        real, imag = torch.cat(real, dim=1), torch.cat(imag, dim=1)
        # the floor also keeps the sqrt's and log's gradients finite at silence
        env = torch.sqrt(real ** 2 + imag ** 2 + ENVELOPE_FLOOR ** 2)
        return real, torch.log(F.avg_pool1d(env, self.env_pool))

    def statistics(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """x: (batch, 1, n_samples).  See the module docstring; each is (batch, n_bands, ...)"""
        sub, log_env = self.subbands(x)

        power = (sub ** 2).mean(dim=-1) + POWER_FLOOR
        # (E[s^4] + floor^2) / (E[s^2] + floor)^2, computed on the normalized
        # subband so nothing underflows.  1 for silence.
        normalized = sub / torch.sqrt(power)[..., None]
        kurtosis = (normalized ** 4).mean(dim=-1) + (POWER_FLOOR / power) ** 2

        z = standardize(log_env)
        # pairs past the top band are zero in both target and reconstruction
        envcorr = torch.stack([
            F.pad((z[:, :-d] * z[:, d:]).mean(dim=-1), (0, d))
            for d in range(1, self.n_neighbours + 1)], dim=-1)

        # not circular, and divided by the full length, as in the paper
        n_frames = z.shape[-1]
        envacorr = torch.stack([
            (z[..., :-lag] * z[..., lag:]).sum(dim=-1) / n_frames
            for lag in self.acorr_lags], dim=-1)

        return dict(power=power, kurtosis=kurtosis, envcorr=envcorr, envacorr=envacorr)

    def forward(self, target: torch.Tensor, recon: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        target, recon: (batch, 1, n_samples).  No gradients flow to the target.
        returns (loss, {group: its unweighted term}), averaged over the batch
        """
        with torch.no_grad():
            t = self.statistics(target)
        r = self.statistics(recon)

        terms = {}
        for group in GROUPS:
            a, b = t[group], r[group]
            if group in LOG_GROUPS:
                a, b = torch.log(a), torch.log(b)
            terms[group] = ((a - b) ** 2).mean()
        return sum(self.weights[g] * terms[g] for g in GROUPS), terms
