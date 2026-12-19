"""
A patch-based loss on mel spectrograms.

Each clip's (log) mel spectrogram is cut into overlapping 2D patches (mel
bins x frames), and each patch is scaled to unit norm, so it describes a
local spectro-temporal *shape*, not its level.  Each of the target's patches
is compared to the reconstruction's patch at the same position (as a
convolutional scan would visit them), and the loss is the Euclidean distance
between them, averaged over positions.

So, unlike dense_loss, each region's level doesn't matter, only its shape,
and quiet regions' shapes count as much as loud ones' (but see below).  It's
time- and frequency-aligned, like dense_loss: it's meant to be paired with
it.

Quiet patches: normalizing each patch on its own would blow numerical noise
in near-silent regions up to full-scale texture.  Instead, each patch is
divided by max(its norm, rel_floor * the largest patch norm in the target
clip), so patches far below the clip's loudest stay small (near the origin),
and cost little whatever their shape.
"""
from typing import Dict, Tuple

import librosa
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class PatchLoss(nn.Module):

    def __init__(
            self,
            samplerate: int = 22050,
            n_fft: int = 2048,
            hop: int = 256,
            n_mels: int = 128,
            patch_size: Tuple[int, int] = (16, 16),
            patch_step: Tuple[int, int] = (8, 8),
            rel_floor: float = 1e-2,
            log_amp: bool = True):
        """
        patch_size, patch_step: (mel bins, frames)
        log_amp: compare log(1 + mel magnitude) rather than mel magnitude
        """
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.patch_size = tuple(patch_size)
        self.patch_step = tuple(patch_step)
        self.rel_floor = rel_floor
        self.log_amp = log_amp

        fb = librosa.filters.mel(sr=samplerate, n_fft=n_fft, n_mels=n_mels)
        self.register_buffer('mel_basis', torch.from_numpy(fb.astype(np.float32)), persistent=False)
        self.register_buffer('window', torch.hann_window(n_fft), persistent=False)

    def mel_spectrogram(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, 1, n_samples) -> (batch, n_mels, frames)"""
        frames = x.reshape(x.shape[0], -1).unfold(-1, self.n_fft, self.hop) * self.window
        mag = torch.abs(torch.fft.rfft(frames, norm='ortho'))  # (batch, frames, n_fft // 2 + 1)
        mel = mag @ self.mel_basis.T  # (batch, frames, n_mels)
        if self.log_amp:
            mel = torch.log1p(mel)
        return mel.transpose(1, 2)

    def patches(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, 1, n_samples) -> (batch, n_patches, patch_dim), un-normalized"""
        spec = self.mel_spectrogram(x)[:, None]
        p = F.unfold(spec, kernel_size=self.patch_size, stride=self.patch_step)
        return p.transpose(1, 2)

    def forward(self, target: torch.Tensor, recon: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        target, recon: (batch, 1, n_samples).  No gradients flow to the target.
        returns (loss, {}), averaged over the batch: the mean distance between
        (at most) unit-norm patches at the same position, in [0, 2].
        """
        with torch.no_grad():
            t = self.patches(target)
            t_norm = torch.norm(t, dim=-1, keepdim=True)
            floor = self.rel_floor * t_norm.amax(dim=1, keepdim=True) + 1e-8
            t = t / torch.maximum(t_norm, floor)

        r = self.patches(recon)
        r_norm = torch.norm(r, dim=-1, keepdim=True)
        r = r / torch.maximum(r_norm, floor)

        # the epsilon keeps the gradient finite for an exact match
        dist = torch.sqrt(((t - r) ** 2).sum(dim=-1) + 1e-12)
        return dist.mean(), {}
