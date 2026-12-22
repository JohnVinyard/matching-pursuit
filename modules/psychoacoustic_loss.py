"""
An approximation of the psychoacoustic losses in Zhen et al., "Psychoacoustic
Calibration of Loss Functions for Efficient End-to-End Neural Audio Coding"
(https://arxiv.org/abs/2101.00054).

A psychoacoustic model (MPEG-1's PAM-1) estimates, for each frame of the
*target*, the global masking threshold: how loud something else has to be, at
each frequency, to be heard over it.  Two terms use it:

  priority weighting (L3): error between magnitude spectra, each bin
    weighted by log10(signal power / threshold + 1), so audible components
    have to be right, and masked ones hardly matter
  noise modulation (L4): the noise to mask ratio (NMR) at each frame's worst
    bin, and 0 for frames whose error is entirely below the threshold

Where this differs from the paper:
  - `noise` in L4 is the difference between magnitude spectra by default,
    where the paper uses the spectrum of the waveform's error.  That needs the
    reconstruction's phase to match, which a codec can do, and a physical
    model mostly can't.  phase_sensitive=True gives the paper's version.
  - L4 is log10(1 + relu(NMR - 1)) by default, where the paper uses
    relu(NMR - 1).  Same worst bin and same zero, but a codec's error starts
    out near the threshold, where a poor reconstruction's is 60+ dB over it,
    so a few frames would be the whole loss.  log_nmr=False gives the paper's.
  - L3 is absolute error by default, where the paper squares it.  Squared, its
    gradient grows with the error, so against an L1 spectrogram loss it's
    anywhere from negligible to ~50x too strong (worst for loud, tonal
    sounds), whatever its weight.  squared=True gives the paper's, and needs a
    much larger priority_weight (~500).
  - PAM-1 is simplified: at most one tonal masker per half Bark (standing in
    for its decimation step), noise maskers sit at the center of their Bark
    band, and the threshold is computed on a quarter Bark grid, then
    interpolated.

Like the paper's, this only models simultaneous masking.  Nothing is
normalized over the clip, so each frame depends only on its own samples.  But
errors within a frame (n_fft samples) aren't ordered in time: pre-echo shorter
than that costs no more than post-echo.
"""
from typing import Dict, Tuple

import torch
from torch import nn
from torch.nn import functional as F


def hz_to_bark(f: torch.Tensor) -> torch.Tensor:
    return 13 * torch.atan(0.00076 * f) + 3.5 * torch.atan((f / 7500) ** 2)


def absolute_threshold(f: torch.Tensor) -> torch.Tensor:
    """the threshold in quiet, in dB SPL (Terhardt)"""
    k = f.clamp(min=20.) / 1000
    return 3.64 * k ** -0.8 - 6.5 * torch.exp(-0.6 * (k - 3.3) ** 2) + 1e-3 * k ** 4


def spreading(dz: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
    """PAM-1's spreading function, in dB. dz: maskee - masker, in Bark; level: the masker's, in dB"""
    s = torch.where(dz < -1, 17 * dz - 0.4 * level + 11, (0.4 * level + 6) * dz)
    s = torch.where(dz >= 0, -17 * dz, s)
    s = torch.where(dz >= 1, (0.15 * level - 17) * dz - 0.15 * level, s)
    return torch.where((dz < -3) | (dz >= 8), torch.full_like(s, -200.), s)


class PsychoacousticLoss(nn.Module):

    def __init__(
            self,
            samplerate: int = 22050,
            n_fft: int = 1024,
            hop: int = 256,
            full_scale_db: float = 90.,
            priority_weight: float = 20.,
            nmr_weight: float = 0.1,
            phase_sensitive: bool = False,
            log_nmr: bool = True,
            squared: bool = False):
        """
        full_scale_db: the level (dB SPL) a sine with amplitude 1 is assumed to
            be played back at.  Sets where the threshold in quiet falls.
        priority_weight, nmr_weight: weights of the two terms.  The defaults
                are chosen by gradient, not value: the priority term does most
                of the work, and the NMR term, which only touches one bin per
                frame but has a large gradient near the target, stays a nudge.
        phase_sensitive, log_nmr, squared: see the module's docstring
        """
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.full_scale_db = full_scale_db
        self.priority_weight = priority_weight
        self.nmr_weight = nmr_weight
        self.phase_sensitive = phase_sensitive
        self.log_nmr = log_nmr
        self.squared = squared

        window = torch.hann_window(n_fft)
        # so a sine with amplitude 1 has a peak magnitude of 1
        self.register_buffer('window', window * 2 / window.sum(), persistent=False)

        freqs = torch.linspace(0, samplerate / 2, n_fft // 2 + 1)
        z = hz_to_bark(freqs)
        self.register_buffer('z', z, persistent=False)
        self.register_buffer('quiet', 10 ** (absolute_threshold(freqs) / 10), persistent=False)

        def one_hot_cells(width: float) -> torch.Tensor:
            """(bins, cells)"""
            cells = (z / width).long()
            return F.one_hot(cells, int(cells.max()) + 1).float()

        # which half Bark cell / critical band each bin belongs to
        self.register_buffer('tone_cells', one_hot_cells(0.5), persistent=False)
        noise_cells = one_hot_cells(1.)
        self.register_buffer('noise_cells', noise_cells, persistent=False)
        self.register_buffer('noise_z', torch.arange(noise_cells.shape[1]) + 0.5, persistent=False)

        # the threshold is computed on this grid, and interpolated to the bins
        step = 0.25
        n_grid = int(z[-1] / step) + 2
        self.register_buffer('grid', torch.arange(n_grid) * step, persistent=False)
        lo = (z / step).long().clamp(max=n_grid - 2)
        self.register_buffer('lo', lo, persistent=False)
        self.register_buffer('frac', z / step - lo, persistent=False)

    def spectrum(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, 1, n_samples) -> (batch, frames, n_fft // 2 + 1), complex"""
        x = x.reshape(x.shape[0], -1).unfold(-1, self.n_fft, self.hop)
        return torch.fft.rfft(x * self.window)

    def power(self, mag: torch.Tensor) -> torch.Tensor:
        """magnitude -> power relative to 0 dB SPL"""
        return mag ** 2 * 10 ** (self.full_scale_db / 10)

    @torch.no_grad()
    def masking_threshold(self, power: torch.Tensor) -> torch.Tensor:
        """(..., bins) power -> (..., bins), the global masking threshold, also as power"""
        db = 10 * torch.log10(power + 1e-10)

        # tonal maskers: local maxima, 7 dB above the bins just outside of the
        # window's main lobe
        n = db.shape[-1]
        p = F.pad(db, (3, 3), value=-100.)

        def shifted(k: int) -> torch.Tensor:
            return p[..., 3 + k: 3 + k + n]

        tonal = (db > shifted(-1)) & (db >= shifted(1))
        for k in (2, 3):
            tonal = tonal & (db > shifted(-k) + 7) & (db > shifted(k) + 7)
        tone_power = (F.pad(power, (1, 1)).unfold(-1, 3, 1).sum(dim=-1)) * tonal
        # (..., tone cells): the strongest in each cell, and where it is
        tone_power, where = (tone_power[..., None] * self.tone_cells).max(dim=-2)
        tone_z = self.z[where]

        # noise maskers: everything that's not part of a tone, per critical band
        near = F.pad(tonal.float(), (2, 2)).unfold(-1, 5, 1).amax(dim=-1)
        noise_power = (power * (1 - near)) @ self.noise_cells
        noise_z = self.noise_z.expand_as(noise_power)

        tone_db = 10 * torch.log10(tone_power + 1e-10)
        noise_db = 10 * torch.log10(noise_power + 1e-10)
        level = torch.cat([tone_db, noise_db], dim=-1)[..., None]
        z = torch.cat([tone_z, noise_z], dim=-1)[..., None]
        offset = torch.cat([
            -6.025 - 0.275 * tone_z,
            -2.025 - 0.175 * noise_z], dim=-1)[..., None]

        # (..., maskers, grid) -> (..., grid)
        t = level + offset + spreading(self.grid - z, level.clamp(min=0))
        # maskers which are inaudible themselves (or absent) don't mask
        t = torch.where(level > 0, t, torch.full_like(t, -200.))
        t = 10 * torch.log10((10 ** (t / 10)).sum(dim=-2) + 1e-10)

        t = t[..., self.lo] * (1 - self.frac) + t[..., self.lo + 1] * self.frac
        return 10 ** (t / 10) + self.quiet

    def forward(self, target: torch.Tensor, recon: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        target, recon: (batch, 1, n_samples).  No gradients flow to the target.
        returns (loss, {the unweighted terms}), averaged over batch and frames
        """
        with torch.no_grad():
            t_spec = self.spectrum(target)
            t_mag = torch.abs(t_spec)
            t_power = self.power(t_mag)
            threshold = self.masking_threshold(t_power)
            weight = torch.log10(t_power / threshold + 1)

        r_spec = self.spectrum(recon)
        sq_error = (t_mag - torch.abs(r_spec)) ** 2
        error = sq_error if self.squared else torch.abs(t_mag - torch.abs(r_spec))
        priority = (weight * error).sum(dim=-1).mean()

        if self.phase_sensitive:
            diff = t_spec - r_spec
            sq_error = diff.real ** 2 + diff.imag ** 2
        noise = sq_error * 10 ** (self.full_scale_db / 10)
        nmr = F.relu(noise / threshold - 1).amax(dim=-1)
        if self.log_nmr:
            nmr = torch.log10(1 + nmr)
        nmr = nmr.mean()

        loss = self.priority_weight * priority + self.nmr_weight * nmr
        return loss, dict(priority=priority, nmr=nmr)
