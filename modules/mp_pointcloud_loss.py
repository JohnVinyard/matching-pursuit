"""
A torch port of the matching pursuit "point cloud" loss from
`jax_mp_pointcloud_vae.py` (see that module's docstring for the idea), using
dictionaries learned by `jax_multiband_mp.py` / `jax_mp_pointcloud_vae.py`
(an .npz of `band_{size}` arrays, each (n_atoms, atom_size)).

Both signals are split into bands with `fft_frequency_decompose`, then, per
band:

    1. Matching pursuit (randomized, frequency-domain search; no gradients)
       chooses events for the target and the reconstruction.  With uniform
       bin sampling, both share the same bins at every step, so identical
       signals give identical events.
    2. With those (discrete) choices held fixed, each event's features are
       recomputed differentiably: the log-magnitude spectrum of the
       residual segment its atom explained, and the CDF of its atom's
       correlation envelope over the whole band, pooled into time bins.
    3. Points are matched with the Hungarian algorithm (scipy, on the CPU),
       and the loss is the squared distance between matched points,
       averaged over events and summed over bands.  With
       `amplitude_weighted`, each matched pair's distance is weighted by
       the larger of its two (detached) MP amplitudes, normalized to mean 1
       per example and band, so loud events (in either signal) dominate.
    4. Optionally (`relation_weight` > 0), a "relationship" or texture term:
       pairs of events in the same band, each represented by the joint
       feature vector [f_i, f_j], are compared as distributions (target
       pairs vs reconstruction pairs, no correspondence needed) with the
       sliced Wasserstein distance.  Pairs are each event with its k
       nearest events in time ('local'), random pairs ('random'), or every
       ordered pair ('all').  Projections of [f_i, f_j] onto (u, v) are
       f_i . u + f_j . v, so pair vectors are never materialized.

Clip length: the stored dictionaries don't record the clip length they were
learned on, but their largest band always equals it.  A band's atoms are
tied to the band's samplerate (samplerate * band_size / clip_length), so for
clips `factor` times longer, every band is `factor` times larger, the atoms
are unchanged (same samples, same duration in seconds), and, by default, the
number of events and time bins per band are scaled by `factor` too, keeping
their density per second.

Only the 'full' and 'random' frequency features are ported ('pca' needs a
fitting pass on the target data first).

`MultibandMatchingPursuit` (the dictionaries, bands and the search itself)
is also used on its own, as an encoder, by `parallel.py`'s MPAnalysis.
"""
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.utils.checkpoint import checkpoint

from modules.decompose import fft_frequency_decompose

# log-magnitudes are log(MAG_EPSILON + |X|), as in jax_mp_pointcloud_vae
MAG_EPSILON = 1e-3


@dataclass(frozen=True)
class Band:
    index: int
    size: int
    atom_size: int
    lo_bin: int
    n_bins: int
    n_coeffs: int
    n_positions: int

    @property
    def stride(self) -> int:
        return self.size // self.n_positions

    @property
    def n_valid(self) -> int:
        return self.size - self.atom_size + 1

    @property
    def all_bins(self) -> bool:
        return self.n_coeffs == self.n_bins


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def load_dictionaries(path: str, n_samples: int) -> Tuple[int, List[Tuple[int, np.ndarray]]]:
    """
    returns: the clip length scale factor, and (band size for clips of
    `n_samples`, atoms) for every band, lowest first
    """
    stored = np.load(path)
    # other entries (e.g. jax_multiband_mp.py's 'step') aren't dictionaries
    sizes = sorted(int(k.split('_')[1]) for k in stored.files if k.startswith('band_'))
    learned_on = sizes[-1]
    if n_samples % learned_on != 0 or not _is_pow2(n_samples // learned_on):
        raise ValueError(
            f'{path} was learned on {learned_on}-sample clips; n_samples ({n_samples}) must be that '
            f'times a power of two')
    factor = n_samples // learned_on
    return factor, [(size * factor, stored[f'band_{size}'].astype(np.float32)) for size in sizes]


class MultibandMatchingPursuit:
    """
    Frozen multiband dictionaries, and the randomized, frequency-domain
    matching pursuit search (`jax_multiband_mp.py`), with no gradients.
    """

    def __init__(
            self,
            dict_path: str,
            n_samples: int,
            device,
            n_steps: Optional[int] = None,
            n_positions: Optional[int] = None,
            n_coeffs: Optional[int] = None,
            sampling: str = 'uniform',
            selection: str = 'envelope',
            reference_n_steps: int = 128):
        """
        n_steps defaults to the reference value (jax_mp_pointcloud_vae's
        default) times the clip length factor.  n_positions defaults to the
        lowest band's size (as in jax_multiband_mp.py), so its coarse search
        is exact.  n_coeffs defaults to every bin of the lowest band's
        passband (so the lowest band is exact), constant across bands.
        """
        if sampling not in ('uniform', 'magnitude', 'topk'):
            raise ValueError(sampling)
        if selection not in ('envelope', 'real'):
            raise ValueError(selection)

        factor, stored = load_dictionaries(dict_path, n_samples)
        self.dict_path = dict_path
        self.factor = factor
        self.learned_on = stored[-1][0] // factor
        self.n_samples = n_samples
        self.device = device
        self.n_steps = n_steps or reference_n_steps * factor
        self.sampling = sampling
        self.selection = selection

        min_size = stored[0][0]
        n_positions = min(n_positions or min_size, min_size)
        n_coeffs = n_coeffs or (min_size // 2 + 1)
        if not _is_pow2(n_positions):
            raise ValueError('n_positions must be a power of two')
        self.min_size = min_size

        self.bands: List[Band] = []
        self.atoms: List[torch.Tensor] = []
        self.atom_specs: List[torch.Tensor] = []
        for k, (size, atoms) in enumerate(stored):
            lo_bin = 0 if k == 0 else size // 4
            n_bins = size // 2 + 1 - lo_bin
            band = Band(
                index=k, size=size, atom_size=atoms.shape[-1], lo_bin=lo_bin, n_bins=n_bins,
                n_coeffs=min(n_coeffs, n_bins), n_positions=min(n_positions, size))
            a = torch.from_numpy(atoms).to(device)
            self.bands.append(band)
            self.atoms.append(a)
            # zero-padded to the band's size; atoms always fit within the band, so no wrap-around
            self.atom_specs.append(torch.fft.rfft(a, n=size, dim=-1))

    @property
    def n_atoms(self) -> int:
        return self.atoms[0].shape[0]

    def decompose(self, x: torch.Tensor) -> List[torch.Tensor]:
        """x: (batch, n_samples) or (batch, 1, n_samples) -> one (batch, size) signal per band, lowest first"""
        batch = x.shape[0]
        bands = fft_frequency_decompose(x.reshape(batch, 1, -1), self.min_size)
        return [bands[band.size].reshape(batch, -1) for band in self.bands]

    # ------------------------------------------------------------------
    # helpers

    def _weights(self, band: Band) -> torch.Tensor:
        w = torch.full((band.size // 2 + 1,), 2., device=self.device)
        w[0] = 1.
        w[-1] = 1.
        return w

    def _hann(self, n: int) -> torch.Tensor:
        return 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(n, device=self.device) / n)

    # ------------------------------------------------------------------
    # 1. choosing events (no gradients)

    @torch.no_grad()
    def encode(self, k: int, x: torch.Tensor, paired: bool = True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: (2 * batch, size), targets then reconstructions, if `paired`; with
        uniform or magnitude sampling, example i and example batch + i share
        bins (or noise) at every step.  Otherwise, (batch, size), with every
        example sampled independently.
        returns: atom indices, positions and amplitudes, each (rows, n_steps)
        """
        band = self.bands[k]
        specs = self.atom_specs[k]
        n_atoms = specs.shape[0]
        b2, n = x.shape
        half = b2 // 2 if paired else b2
        n_freqs = n // 2 + 1
        n_pos = band.n_positions

        w = self._weights(band)
        coarse_valid = (torch.arange(n_pos, device=self.device) * band.stride) < band.n_valid
        valid = torch.arange(n, device=self.device) < band.n_valid
        freqs = torch.arange(n_freqs, device=self.device)

        residual_spec = torch.fft.rfft(x)
        atom_index = torch.zeros(b2, self.n_steps, dtype=torch.long, device=self.device)
        position = torch.zeros(b2, self.n_steps, dtype=torch.long, device=self.device)
        amplitude = torch.zeros(b2, self.n_steps, device=self.device)
        rows = torch.arange(b2, device=self.device)

        for s in range(self.n_steps):
            if band.all_bins:
                bins = torch.arange(band.lo_bin, band.lo_bin + band.n_bins, device=self.device)
                bins = bins[None, :].expand(b2, -1)
            elif self.sampling == 'uniform':
                b = torch.randint(0, band.n_bins, (half, band.n_coeffs), device=self.device) + band.lo_bin
                bins = torch.cat([b, b], dim=0) if paired else b
            else:
                log_mag = torch.log(residual_spec[:, band.lo_bin:].abs() + 1e-12)
                if self.sampling == 'magnitude':
                    # the same noise for target i and recon i, so identical
                    # residuals choose identical bins
                    u = torch.rand(half, log_mag.shape[-1], device=self.device).clamp_min(1e-12)
                    gumbel = -torch.log(-torch.log(u))
                    log_mag = log_mag + (torch.cat([gumbel, gumbel], dim=0) if paired else gumbel)
                bins = torch.topk(log_mag, band.n_coeffs, dim=-1).indices + band.lo_bin

            # (2B, n_atoms, M): products at the chosen bins only
            r = residual_spec.gather(1, bins) * w[bins]
            d = specs[:, bins].permute(1, 0, 2)
            products = r[:, None, :] * torch.conj(d)

            # fold modulo n_positions == subsample the correlation in time
            idx = (bins % n_pos)[:, None, :].expand(-1, n_atoms, -1)
            folded_re = torch.zeros(b2, n_atoms, n_pos, device=self.device).scatter_add_(2, idx, products.real)
            folded_im = torch.zeros(b2, n_atoms, n_pos, device=self.device).scatter_add_(2, idx, products.imag)
            fm = torch.fft.ifft(torch.complex(folded_re, folded_im), dim=-1)
            fm = fm.abs() if self.selection == 'envelope' else fm.real.abs()
            fm = fm.masked_fill(~coarse_valid, -1.)
            a = fm.amax(dim=-1).argmax(dim=-1)

            # exact, full-resolution correlation for the chosen atom only
            atom_spec = specs[a]
            corr = torch.fft.irfft(residual_spec * torch.conj(atom_spec), n=n)
            p = corr.abs().masked_fill(~valid, -1.).argmax(dim=-1)
            amp = corr[rows, p][:, None]

            phase = ((freqs[None, :] * p[:, None]) % n).float()
            residual_spec = residual_spec - amp * atom_spec * torch.exp(-2j * math.pi * phase / n)

            atom_index[:, s] = a
            position[:, s] = p
            amplitude[:, s] = amp[:, 0]

        return atom_index, position, amplitude


class MPPointCloudLoss(MultibandMatchingPursuit):
    def __init__(
            self,
            dict_path: str,
            n_samples: int,
            device,
            n_steps: Optional[int] = None,
            n_time_bins: Optional[int] = None,
            n_positions: Optional[int] = None,
            n_coeffs: Optional[int] = None,
            sampling: str = 'uniform',
            selection: str = 'envelope',
            time_sharpness: float = 2.,
            time_weight: float = 10.,
            freq_feature: str = 'full',
            freq_weight: float = 32.,
            level_weight: Optional[float] = None,
            proj_dim: int = 32,
            use_checkpointing: bool = True,
            amplitude_weighted: bool = True,
            relation_weight: float = 0.,
            relation_pairs: str = 'local',
            relation_k: int = 8,
            relation_n_pairs: int = 4096,
            relation_n_projections: int = 64,
            reference_n_steps: int = 128,
            reference_time_bins: int = 64):
        """
        See MultibandMatchingPursuit for the search's arguments.
        amplitude_weighted: weight each matched pair's squared distance by
        max(|target amplitude|, |recon amplitude|) (no gradients), normalized
        to mean 1 over the pairs in each example and band.
        level_weight: None (the default) uses each event's log-magnitude
        spectrum as is, so its spectral shape and its level are compared as
        one vector.  Otherwise, the spectrum is split into its shape (minus
        its mean over bins; `freq_weight` then weights only the shape) and
        its level (that mean), one coordinate weighted by `level_weight`.
        The split is orthogonal, so level_weight == freq_weight gives
        exactly the same distances as None; smaller values make matching
        and the loss care more about shape than level.
        relation_weight: weight of the pairwise relationship (texture) term,
        added to the loss; 0 disables it.
        relation_pairs: 'local' (each event and its `relation_k` nearest
        events in time, by MP position), 'random' (`relation_n_pairs`
        random ordered pairs per example, fresh each call) or 'all' (every
        ordered pair, n_steps * (n_steps - 1) per example and band).
        relation_n_projections: random directions for the sliced
        Wasserstein distance, fresh each call.
        n_time_bins defaults to the reference value times the clip length
        factor.
        use_checkpointing: recompute each step's intermediates in the
        backward pass rather than storing them; much less memory, ~1 extra
        forward pass of the feature replay.
        """
        if freq_feature not in ('full', 'random'):
            raise ValueError(f"{freq_feature}: only 'full' and 'random' are ported")
        if relation_pairs not in ('local', 'random', 'all'):
            raise ValueError(relation_pairs)

        super().__init__(
            dict_path, n_samples, device, n_steps=n_steps, n_positions=n_positions, n_coeffs=n_coeffs,
            sampling=sampling, selection=selection, reference_n_steps=reference_n_steps)

        self.n_time_bins = n_time_bins or reference_time_bins * self.factor
        self.time_sharpness = time_sharpness
        self.time_weight = time_weight
        self.freq_feature = freq_feature
        self.freq_weight = freq_weight
        self.level_weight = level_weight
        self.proj_dim = proj_dim
        self.use_checkpointing = use_checkpointing
        self.amplitude_weighted = amplitude_weighted
        self.relation_weight = relation_weight
        self.relation_pairs = relation_pairs
        self.relation_k = relation_k
        self.relation_n_pairs = relation_n_pairs
        self.relation_n_projections = relation_n_projections

        if self.min_size % self.n_time_bins != 0:
            raise ValueError(f'n_time_bins ({self.n_time_bins}) must divide the lowest band size ({self.min_size})')

        print(f'MPPointCloudLoss: {dict_path}, learned on {self.learned_on}-sample clips, '
              f'scaled x{self.factor} for {n_samples}; {len(self.bands)} bands '
              f'({self.bands[0].size}..{self.bands[-1].size}), {self.n_steps} events and '
              f'{self.n_time_bins} time bins per band'
              + ('' if level_weight is None else f'; shape/level split, level weight {level_weight}'))

    # ------------------------------------------------------------------
    # 2. event features (differentiable, with the choices held fixed)

    def _feature_step(self, k: int, residual: torch.Tensor, a: torch.Tensor, p: torch.Tensor):
        band = self.bands[k]
        n, atom_size = band.size, band.atom_size
        batch = residual.shape[0]
        n_freqs = n // 2 + 1

        atom_spec = self.atom_specs[k][a]
        residual_spec = torch.fft.rfft(residual)
        one_sided = residual_spec * torch.conj(atom_spec) * self._weights(band)
        one_sided = torch.cat(
            [one_sided, torch.zeros(batch, n - n_freqs, dtype=one_sided.dtype, device=self.device)], dim=-1)
        analytic = torch.fft.ifft(one_sided)

        idx = p[:, None] + torch.arange(atom_size, device=self.device)[None, :]
        segment = residual.gather(1, idx)
        amp = analytic.real.gather(1, p[:, None])

        # frequency: what the atom explained, before it's removed
        log_mag = torch.log(MAG_EPSILON + torch.fft.rfft(segment * self._hann(atom_size)).abs())

        # time: where the atom correlated, over the whole band, as a coarse CDF
        valid = (torch.arange(n, device=self.device) < band.n_valid).float()
        env = (analytic.abs() * valid).reshape(batch, self.n_time_bins, n // self.n_time_bins).sum(dim=-1)
        env = (env / (env.amax(dim=-1, keepdim=True) + 1e-8)) ** self.time_sharpness
        dist = env / (env.sum(dim=-1, keepdim=True) + 1e-8)
        cdf = torch.cumsum(dist, dim=-1) * self.time_weight

        removed = torch.zeros_like(residual).scatter_add(1, idx, amp * self.atoms[k][a])
        return residual - removed, log_mag, cdf

    def features(self, k: int, x: torch.Tensor, atom_index: torch.Tensor, position: torch.Tensor):
        """
        x: (batch, size)
        returns: log-magnitudes (batch, n_steps, atom_size // 2 + 1), time CDFs (batch, n_steps, n_time_bins)
        """
        residual = x
        mags, times = [], []
        for s in range(self.n_steps):
            a, p = atom_index[:, s], position[:, s]
            if self.use_checkpointing and residual.requires_grad:
                residual, mag, cdf = checkpoint(
                    self._feature_step, k, residual, a, p, use_reentrant=False)
            else:
                residual, mag, cdf = self._feature_step(k, residual, a, p)
            mags.append(mag)
            times.append(cdf)
        return torch.stack(mags, dim=1), torch.stack(times, dim=1)

    # ------------------------------------------------------------------
    # 3. matching and the loss

    def _pair_indices(self, position: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        position: (rows, n) MP positions, no gradients
        returns: (rows, n_pairs) indices of each pair's first and second
        event; the same count for every row
        """
        rows, n = position.shape
        if self.relation_pairs == 'random':
            i = torch.randint(0, n, (rows, self.relation_n_pairs), device=self.device)
            # never pair an event with itself
            j = (i + torch.randint(1, n, (rows, self.relation_n_pairs), device=self.device)) % n
            return i, j
        if self.relation_pairs == 'local':
            k = min(self.relation_k, n - 1)
            dt = (position[:, :, None] - position[:, None, :]).abs().float()
            dt = dt + torch.eye(n, device=self.device) * float('inf')
            j = torch.topk(dt, k, dim=-1, largest=False).indices.reshape(rows, n * k)
            i = torch.arange(n, device=self.device).repeat_interleave(k)[None, :].expand(rows, -1)
            return i, j
        ii, jj = torch.meshgrid(torch.arange(n, device=self.device), torch.arange(n, device=self.device), indexing='ij')
        off = ii != jj
        return ii[off][None, :].expand(rows, -1), jj[off][None, :].expand(rows, -1)

    def relation_loss(self, t_points, r_points, t_position, r_position) -> torch.Tensor:
        """
        Sliced Wasserstein (squared) between the target's and the
        reconstruction's distributions of event pairs [f_i, f_j], per
        example, scaled by the pair dimension so it's on the same scale as
        a squared distance between pairs.
        t_points, r_points: (batch, n, d); positions: (batch, n)
        """
        d = t_points.shape[-1]
        u = torch.randn(2 * d, self.relation_n_projections, device=self.device)
        u = u / u.norm(dim=0, keepdim=True)
        u_first, u_second = u[:d], u[d:]

        # random pairs are shared by target and recon, so identical signals
        # (identical events) give exactly zero
        shared = self._pair_indices(t_position) if self.relation_pairs == 'random' else None

        def project(points, position):
            i, j = shared or self._pair_indices(position)
            a, b = points @ u_first, points @ u_second  # (batch, n, P)
            p = self.relation_n_projections
            return (a.gather(1, i[..., None].expand(-1, -1, p))
                    + b.gather(1, j[..., None].expand(-1, -1, p)))  # (batch, n_pairs, P)

        t_proj = torch.sort(project(t_points, t_position), dim=1).values
        r_proj = torch.sort(project(r_points, r_position), dim=1).values
        return ((r_proj - t_proj) ** 2).mean(dim=(1, 2)).mean() * (2 * d)

    @staticmethod
    def hungarian(cost: torch.Tensor) -> torch.Tensor:
        """cost: (batch, n, n) -> (batch, n), the column matched to each row"""
        c = cost.detach().cpu().numpy()
        out = np.stack([linear_sum_assignment(ci)[1] for ci in c])
        return torch.from_numpy(out).to(cost.device)

    def __call__(self, target: torch.Tensor, recon: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        target, recon: (batch, n_samples) or (batch, 1, n_samples).  No
        gradients flow to `target`.
        returns: the loss (mean over the batch, summed over bands), and the
        matched frequency (shape, with level_weight), level (with
        level_weight) and time distances per band
        """
        batch = target.shape[0]
        target = target.reshape(batch, 1, -1).detach()
        recon = recon.reshape(batch, 1, -1)
        if target.shape[-1] != self.n_samples:
            raise ValueError(f'expected {self.n_samples} samples, got {target.shape[-1]}')

        target_bands = fft_frequency_decompose(target, self.min_size)
        recon_bands = fft_frequency_decompose(recon, self.min_size)

        total = 0.
        freq_dists, level_dists, time_dists, relation_dists = [], [], [], []

        for k, band in enumerate(self.bands):
            xt = target_bands[band.size].reshape(batch, -1)
            xr = recon_bands[band.size].reshape(batch, -1)

            atom_index, position, amplitude = self.encode(k, torch.cat([xt, xr.detach()], dim=0))

            # one replay for both (the cost is mostly per-step overhead, not
            # compute); `xt` is detached, so gradients only reach `xr`
            mag, time = self.features(k, torch.cat([xt, xr], dim=0), atom_index, position)
            t_mag, t_time = mag[:batch].detach(), time[:batch].detach()
            r_mag, r_time = mag[batch:], time[batch:]

            if self.level_weight is None:
                t_level = r_level = t_mag[..., :0]
            else:
                # level: mean log-magnitude over bins (a gain of g adds log g
                # to it, at least in bins well above MAG_EPSILON); shape: the
                # rest, invariant to that gain
                t_level = t_mag.mean(dim=-1, keepdim=True)
                r_level = r_mag.mean(dim=-1, keepdim=True)
                t_mag, r_mag = t_mag - t_level, r_mag - r_level
                level_scale = math.sqrt(self.level_weight)
                t_level, r_level = t_level * level_scale, r_level * level_scale

            scale = math.sqrt(self.freq_weight / (band.atom_size // 2 + 1))
            t_freq, r_freq = t_mag * scale, r_mag * scale
            if self.freq_feature == 'random':
                # fresh each call, shared by target and recon: unbiased for 'full'
                proj = torch.randn(t_freq.shape[-1], self.proj_dim, device=self.device) / math.sqrt(self.proj_dim)
                t_freq, r_freq = t_freq @ proj, r_freq @ proj

            t_points = torch.cat([t_freq, t_level, t_time], dim=-1)
            r_points = torch.cat([r_freq, r_level, r_time], dim=-1)
            n_freq = r_freq.shape[-1]
            n_level = r_level.shape[-1]

            with torch.no_grad():
                cost = torch.cdist(r_points, t_points) ** 2
            assignment = self.hungarian(cost)

            matched = t_points.gather(1, assignment[..., None].expand(-1, -1, t_points.shape[-1]))
            sq = (r_points - matched) ** 2

            if self.amplitude_weighted:
                # (batch, n_steps): the louder of each matched pair, from the
                # (no-grad) search; mean 1 per example, so the loss's scale
                # is unchanged when every event is equally loud
                amp = amplitude.abs()
                pair_amp = torch.maximum(amp[batch:], amp[:batch].gather(1, assignment))
                weight = pair_amp / (pair_amp.mean(dim=-1, keepdim=True) + 1e-8)
                sq = sq * weight[..., None]

            total = total + sq.sum(dim=-1).mean()
            freq_dists.append(sq[..., :n_freq].sum(dim=-1).mean().detach())
            level_dists.append(sq[..., n_freq:n_freq + n_level].sum(dim=-1).mean().detach())
            time_dists.append(sq[..., n_freq + n_level:].sum(dim=-1).mean().detach())

            if self.relation_weight > 0:
                rel = self.relation_loss(t_points, r_points, position[:batch], position[batch:])
                total = total + self.relation_weight * rel
                relation_dists.append(rel.detach())

        info = dict(freq=torch.stack(freq_dists), time=torch.stack(time_dists))
        if self.level_weight is not None:
            info['level'] = torch.stack(level_dists)
        if relation_dists:
            info['relation'] = torch.stack(relation_dists)
        return total, info
