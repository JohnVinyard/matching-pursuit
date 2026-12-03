"""
A matching pursuit "point cloud" loss, tested on a vanilla VAE.

Phase 1 (--mp-steps): learn multiband dictionaries exactly as
`jax_multiband_mp.py` does.

Phase 2: freeze the dictionaries and train a plain convolutional VAE
(strided convolutions down, upsample + convolve back up; the decoder
produces samples, not events).  Both the target and the VAE's output are
analyzed with matching pursuit, and every event becomes a point:

    [ features of the log-magnitude spectrum of the (windowed) residual
      segment the event's atom explained (see --freq-feature),
      time_weight * CDF of the event's coarse time distribution ]

The frequency features are scaled so that, for every band and every
--freq-feature, squared distances measure (approximately) freq_weight times
the mean squared log-magnitude difference per bin:

    full:   the log-magnitude spectrum itself (the default)
    random: a random projection to --proj-dim dimensions, resampled every
            step, so its squared distances equal 'full's on average
    pca:    the top --proj-dim principal components of each band, fit on the
            target's segments after phase 1, plus the part outside those
            components, down-weighted by --pca-residual-weight (so errors
            outside the subspace still cost something; 1.0 is 'full')

where the time distribution is how strongly the event's atom correlated with
the residual at every position (the envelope of the correlation), pooled
into --time-bins bins of unit time and sharpened (--time-sharpness).  Points
are matched within each band (every band contributes exactly --n-steps
points to both clouds) with the Hungarian algorithm, and the loss is the
mean squared distance between matched points.

Differentiability: which atom is chosen, and where, is discrete, so
matching pursuit runs on the output with gradients stopped.  Then, with those
choices held fixed, every event's features are recomputed from the output,
differentiably (`event_points`).  The time distribution is compared via its
CDF, so the L2 distance between points is (proportional to) the 1D earth
mover's distance between time distributions, which has a useful gradient
even when the two distributions don't overlap.

--loss multiband trains the same VAE with `hyper_rnn`'s multiband
spectrogram loss instead, as a control.  Both losses are reported either way.
"""
import argparse
import itertools
import os
from typing import List

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from conjure import LmdbCollection, loggers, serve_conjure
from conjure.logger import encode_audio
from scipy.optimize import linear_sum_assignment

from hyper_rnn import batch_stream, fft_frequency_decompose, make_loss_func, max_norm
from jax_multiband_mp import (
    COEFF_SCHEDULES, Band, atom_audition, encode_band, fft_frequency_recompose, init_dictionary, make_bands,
    print_bands, shift_phasor, snr_db, update_dictionary)

# log-magnitudes are log(MAG_EPSILON + |X|); keeps near-silent segments from
# dominating the point distances
MAG_EPSILON = 1e-3


# ---------------------------------------------------------------------------
# events -> points

def hann(n: int) -> jnp.ndarray:
    return 0.5 - 0.5 * jnp.cos(2 * jnp.pi * jnp.arange(n) / n)


def event_points(
        x: jnp.ndarray,
        atoms: jnp.ndarray,
        atom_index: jnp.ndarray,
        position: jnp.ndarray,
        band: Band,
        n_time_bins: int,
        time_sharpness: float,
        time_weight: float):
    """
    Re-run matching pursuit on `x` with the (discrete) choices already made,
    computing every event's features, differentiably with respect to `x`.

    x:          (size,)
    atom_index: (n_steps,) int, held fixed
    position:   (n_steps,) int, held fixed
    returns:    log-magnitude spectra (n_steps, atom_size // 2 + 1), and
                time features (n_steps, n_time_bins)
    """
    n = band.size
    atom_size = band.atom_size
    atoms = jax.lax.stop_gradient(atoms)
    atom_specs = jnp.fft.rfft(atoms, n=n, axis=-1)

    # one-sided weights: the inverse FFT of the weighted, positive-frequency
    # half spectrum is the analytic signal, whose real part is the
    # correlation, and whose magnitude is its envelope
    weights = jnp.full(n // 2 + 1, 2.).at[0].set(1.).at[-1].set(1.)
    window = hann(atom_size)
    valid = jnp.arange(n) < band.n_valid

    def step(carry, event):
        residual, residual_spec = carry
        a, p = event

        atom_spec = atom_specs[a]
        one_sided = jnp.zeros(n, dtype=residual_spec.dtype).at[:n // 2 + 1].set(
            residual_spec * jnp.conj(atom_spec) * weights)
        analytic = jnp.fft.ifft(one_sided)
        amp = analytic.real[p]

        # --- frequency: what the atom explained, before it's removed ---
        segment = jax.lax.dynamic_slice(residual, (p,), (atom_size,))
        log_mag = jnp.log(MAG_EPSILON + jnp.abs(jnp.fft.rfft(segment * window)))

        # --- time: where the atom correlated, as a coarse distribution ---
        env = jnp.where(valid, jnp.abs(analytic), 0.)
        env = env.reshape(n_time_bins, n // n_time_bins).sum(axis=-1)
        env = (env / (env.max() + 1e-8)) ** time_sharpness
        dist = env / (env.sum() + 1e-8)
        cdf = jnp.cumsum(dist)

        # --- remove the event, in both domains ---
        residual = jax.lax.dynamic_update_slice(residual, segment - amp * atoms[a], (p,))
        residual_spec = residual_spec - amp * atom_spec * shift_phasor(band, p)

        return (residual, residual_spec), (log_mag, time_weight * cdf)

    _, (log_mag, time) = jax.lax.scan(step, (x, jnp.fft.rfft(x)), (atom_index, position))
    return log_mag, time


def band_features(atoms, x, key, band, n_steps, sampling, selection, n_time_bins, time_sharpness, time_weight):
    """
    Matching pursuit (gradients stopped) to choose events, then their
    features (differentiable).  x: (batch, size)
    returns: log-magnitudes (batch, n_steps, n_bins), time features (batch, n_steps, n_time_bins)
    """
    _, (atom_index, position, _) = encode_band(
        jax.lax.stop_gradient(atoms), jax.lax.stop_gradient(x), key, band, n_steps, sampling, selection)
    return jax.vmap(event_points, in_axes=(0, None, 0, 0, None, None, None, None))(
        x, atoms, atom_index, position, band, n_time_bins, time_sharpness, time_weight)


def fit_pca(bands, dictionaries, stream, n_batches, n_components, key, mp_args):
    """
    Per band, the top principal components of the target's (mean-per-bin
    normalized) log-magnitude event spectra.
    returns: one (n_bins, n_components) orthonormal basis per band
    """
    decompose = jax.jit(jax.vmap(lambda x: fft_frequency_decompose(x, bands[0].size)))
    collected = [[] for _ in bands]

    for _, batch in zip(range(n_batches), stream):
        band_signals = decompose(batch)
        for k, (band, x) in enumerate(zip(bands, band_signals)):
            key, step_key = jax.random.split(key)
            log_mag, _ = band_features(dictionaries[k], x, step_key, band, *mp_args)
            collected[k].append(np.asarray(log_mag).reshape(-1, log_mag.shape[-1]))

    bases = []
    for band, c in zip(bands, collected):
        data = np.concatenate(c, axis=0)
        data = data - data.mean(axis=0, keepdims=True)
        _, s, vt = np.linalg.svd(data, full_matrices=False)
        n = min(n_components, vt.shape[0])
        explained = (s[:n] ** 2).sum() / (s ** 2).sum()
        print(f'pca band {band.size}: {data.shape[0]} segments, {data.shape[1]} bins, '
              f'top {n} components explain {100 * explained:.1f}% of variance')
        bases.append(jnp.asarray(vt[:n].T))
    return bases


def hungarian(cost: jnp.ndarray) -> jnp.ndarray:
    """
    cost:    (..., n, n)
    returns: (..., n) int32, the column matched to each row
    """
    def solve(c):
        c = np.asarray(c)
        flat = c.reshape(-1, c.shape[-2], c.shape[-1])
        out = np.stack([linear_sum_assignment(ci)[1] for ci in flat])
        return out.reshape(c.shape[:-1]).astype(np.int32)

    return jax.pure_callback(
        solve,
        jax.ShapeDtypeStruct(cost.shape[:-1], jnp.int32),
        jax.lax.stop_gradient(cost),
        vmap_method='expand_dims')


def greedy_match(cost: jnp.ndarray) -> jnp.ndarray:
    """Same as `jax_ae.greedy_match`: repeatedly pair the lowest remaining cost"""
    n = cost.shape[0]
    cost = jax.lax.stop_gradient(cost)

    def body(_, state):
        cost, assignment = state
        flat_index = jnp.argmin(cost)
        i, j = flat_index // n, flat_index % n
        assignment = assignment.at[i].set(j)
        cost = cost.at[i, :].set(jnp.inf).at[:, j].set(jnp.inf)
        return cost, assignment

    _, assignment = jax.lax.fori_loop(0, n, body, (cost, jnp.zeros(n, dtype=jnp.int32)))
    return assignment


def make_pointcloud_loss(
        bands: List[Band],
        n_steps: int,
        sampling: str,
        selection: str,
        n_time_bins: int,
        time_sharpness: float,
        time_weight: float,
        matching: str,
        freq_feature: str,
        freq_weight: float,
        proj_dim: int,
        pca_bases: List[jnp.ndarray] = None,
        pca_residual_weight: float = 0.1):

    mp_args = (n_steps, sampling, selection, n_time_bins, time_sharpness, time_weight)

    def freq_features(log_mag, k, key):
        """
        log_mag: (batch, n_steps, n_bins), already scaled so squared
        distances are freq_weight * the mean squared difference per bin
        """
        if freq_feature == 'full':
            return log_mag
        if freq_feature == 'random':
            # E[|P d|^2] = |d|^2, and a fresh P each step leaves no fixed blind spot
            p = jax.random.normal(key, (log_mag.shape[-1], proj_dim)) / np.sqrt(proj_dim)
            return log_mag @ p
        # pca: u is orthonormal, so |d|^2 = |coeffs|^2 + |outside|^2
        u = pca_bases[k]
        coeffs = log_mag @ u
        outside = log_mag - coeffs @ u.T
        return jnp.concatenate([coeffs, np.sqrt(pca_residual_weight) * outside], axis=-1)

    def loss(dictionaries, target, recon, key):
        """
        target, recon: (batch, n_samples)
        returns: the loss, and (matched freq distance, matched time distance), per band
        """
        target_bands = jax.vmap(lambda x: fft_frequency_decompose(x, bands[0].size))(target)
        recon_bands = jax.vmap(lambda x: fft_frequency_decompose(x, bands[0].size))(recon)

        total = 0.
        freq_dists, time_dists = [], []

        for k, band in enumerate(bands):
            # the same keys for both, so the randomized search samples the
            # same bins (and 'random' uses the same projection) for target and
            # recon, and identical signals give identical points (a zero
            # loss), rather than a noise floor
            band_key = jax.random.fold_in(key, k)
            proj_key = jax.random.fold_in(band_key, 1)
            scale = np.sqrt(freq_weight / (band.atom_size // 2 + 1))

            t_mag, t_time = band_features(dictionaries[k], target_bands[k], band_key, band, *mp_args)
            r_mag, r_time = band_features(dictionaries[k], recon_bands[k], band_key, band, *mp_args)

            t_points = jax.lax.stop_gradient(
                jnp.concatenate([freq_features(t_mag * scale, k, proj_key), t_time], axis=-1))
            r_points = jnp.concatenate([freq_features(r_mag * scale, k, proj_key), r_time], axis=-1)
            n_freq = r_points.shape[-1] - n_time_bins

            # (batch, n_steps, n_steps), recon events along rows.  Only used
            # to choose the assignment, so no gradients, and computed as
            # |r|^2 + |t|^2 - 2 r.t, rather than materializing every difference
            r_sg = jax.lax.stop_gradient(r_points)
            cost = (
                (r_sg ** 2).sum(axis=-1)[:, :, None]
                + (t_points ** 2).sum(axis=-1)[:, None, :]
                - 2 * jnp.einsum('bid,bjd->bij', r_sg, t_points))

            if matching == 'hungarian':
                assignment = hungarian(cost)
            else:
                assignment = jax.vmap(greedy_match)(cost)

            matched = jnp.take_along_axis(t_points, assignment[..., None], axis=1)
            sq = (r_points - matched) ** 2

            total = total + sq.sum(axis=-1).mean()
            freq_dists.append(sq[..., :n_freq].sum(axis=-1).mean())
            time_dists.append(sq[..., n_freq:].sum(axis=-1).mean())

        return total, (jnp.stack(freq_dists), jnp.stack(time_dists))

    return loss


# ---------------------------------------------------------------------------
# a vanilla convolutional VAE

def leaky(x):
    return jax.nn.leaky_relu(x, 0.2)


class Encoder(eqx.Module):
    layers: list
    to_mean: eqx.nn.Conv1d
    to_log_var: eqx.nn.Conv1d

    def __init__(self, channels: int, latent_dim: int, n_layers: int, key):
        keys = jax.random.split(key, n_layers + 2)
        self.layers = [
            # kernel 7, stride 4, padding 3: exactly length / 4
            eqx.nn.Conv1d(1 if i == 0 else channels, channels, 7, stride=4, padding=3, key=keys[i])
            for i in range(n_layers)]
        self.to_mean = eqx.nn.Conv1d(channels, latent_dim, 1, key=keys[-2])
        self.to_log_var = eqx.nn.Conv1d(channels, latent_dim, 1, key=keys[-1])

    def __call__(self, x: jnp.ndarray):
        """x: (n_samples,) -> mean, log variance, each (latent_dim, n_samples // 4 ** n_layers)"""
        h = x[None, :]
        for layer in self.layers:
            h = leaky(layer(h))
        return self.to_mean(h), self.to_log_var(h)


class Decoder(eqx.Module):
    from_latent: eqx.nn.Conv1d
    layers: list
    to_samples: eqx.nn.Conv1d

    def __init__(self, channels: int, latent_dim: int, n_layers: int, key):
        keys = jax.random.split(key, n_layers + 2)
        self.from_latent = eqx.nn.Conv1d(latent_dim, channels, 1, key=keys[0])
        self.layers = [
            eqx.nn.Conv1d(channels, channels, 7, padding=3, key=keys[i + 1])
            for i in range(n_layers)]
        self.to_samples = eqx.nn.Conv1d(channels, 1, 7, padding=3, key=keys[-1])

    def __call__(self, z: jnp.ndarray) -> jnp.ndarray:
        """z: (latent_dim, frames) -> (frames * 4 ** n_layers,)"""
        h = leaky(self.from_latent(z))
        for layer in self.layers:
            h = jnp.repeat(h, 4, axis=-1)
            h = leaky(layer(h))
        return self.to_samples(h)[0]


class VAE(eqx.Module):
    encoder: Encoder
    decoder: Decoder

    def __init__(self, channels: int, latent_dim: int, n_layers: int, key):
        k1, k2 = jax.random.split(key)
        self.encoder = Encoder(channels, latent_dim, n_layers, k1)
        self.decoder = Decoder(channels, latent_dim, n_layers, k2)

    def __call__(self, x: jnp.ndarray, key):
        mean, log_var = self.encoder(x)
        z = mean + jnp.exp(0.5 * log_var) * jax.random.normal(key, mean.shape)
        kl = 0.5 * jnp.mean(mean ** 2 + jnp.exp(log_var) - log_var - 1)
        return self.decoder(z), kl


# ---------------------------------------------------------------------------

def learn_dictionaries(args, bands, dictionaries, stream, key, mp_recon_audio, orig_audio, atoms_audio):
    """Phase 1: the same dictionary learning loop as `jax_multiband_mp.py`"""
    decompose = jax.jit(jax.vmap(lambda x: fft_frequency_decompose(x, args.min_band_size)))
    recompose = jax.jit(lambda bs: fft_frequency_recompose(bs, args.n_samples))

    for i, batch in zip(range(args.mp_steps), stream):
        band_signals = decompose(batch)
        recon_bands, all_counts = [], []
        for k, (band, x) in enumerate(zip(bands, band_signals)):
            key, step_key = jax.random.split(key)
            residual, events = encode_band(
                dictionaries[k], x, step_key, band, args.n_steps, args.coeff_sampling, args.selection)
            dictionaries[k], counts = update_dictionary(dictionaries[k], residual, events, band, args.dict_lr)
            recon_bands.append(x - residual)
            all_counts.append(counts)

        recon = recompose(recon_bands)
        orig_audio(max_norm(np.asarray(batch[0])))
        mp_recon_audio(max_norm(np.asarray(recon[0])))
        atoms_audio(atom_audition(dictionaries, all_counts, bands, args.n_samples, args.samplerate))
        print(f'mp {i} snr {snr_db(np.asarray(batch), np.asarray(batch - recon)):.2f}dB')

    return dictionaries, key


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=['train', 'overfit'], default='train')
    parser.add_argument('--batch-size', type=int, default=4, help='ignored in overfit mode')
    parser.add_argument('--n-samples', type=int, default=2 ** 17)
    parser.add_argument('--samplerate', type=int, default=22050)

    # --- matching pursuit (see jax_multiband_mp.py) ---
    parser.add_argument('--min-band-size', type=int, default=2048)
    parser.add_argument('--atom-size', type=int, default=64)
    parser.add_argument('--n-atoms', type=int, default=1024)
    parser.add_argument('--n-steps', type=int, default=128, help='matching pursuit steps (and points) per band')
    parser.add_argument('--coeff-schedule', choices=list(COEFF_SCHEDULES), default='constant')
    parser.add_argument('--coeff-base', type=int, default=None)
    parser.add_argument('--coeff-growth', type=float, default=2.)
    parser.add_argument('--coeff-sampling', choices=['uniform', 'magnitude', 'topk'], default='uniform')
    parser.add_argument('--n-positions', type=int, default=None)
    parser.add_argument('--selection', choices=['envelope', 'real'], default='envelope')
    parser.add_argument('--dict-lr', type=float, default=0.25)
    parser.add_argument('--mp-steps', type=int, default=10000,
                        help='dictionary learning steps before VAE training (skipped if --dict-path exists)')
    parser.add_argument('--dict-path', type=str, default=None,
                        help='.npz of dictionaries (as saved by jax_multiband_mp.py): loaded if it exists, '
                             'otherwise written after phase 1')

    # --- point cloud loss ---
    parser.add_argument('--loss', choices=['pointcloud', 'multiband'], default='pointcloud',
                        help="loss the VAE is trained with; 'multiband' is the control")
    parser.add_argument('--freq-feature', choices=['full', 'random', 'pca'], default='full',
                        help="how each event's log-magnitude spectrum is featurized; see the module docstring")
    parser.add_argument('--freq-weight', type=float, default=32.,
                        help='frequency distances are this times the mean squared log-magnitude difference '
                             'per bin.  32 matches the scale of the original 32-dim random projection, which '
                             '--time-weight was balanced against')
    parser.add_argument('--proj-dim', type=int, default=32,
                        help="'random' and 'pca' only: number of dimensions/components")
    parser.add_argument('--pca-batches', type=int, default=16,
                        help="'pca' only: batches of target segments the components are fit on")
    parser.add_argument('--pca-residual-weight', type=float, default=0.1,
                        help="'pca' only: weight of the squared distance outside the principal subspace "
                             "(0 ignores it entirely; 1 makes 'pca' identical to 'full')")
    parser.add_argument('--time-bins', type=int, default=64,
                        help="bins in each event's coarse time distribution; must divide --min-band-size")
    parser.add_argument('--time-sharpness', type=float, default=2.,
                        help='exponent applied to the (max-normalized) correlation envelope before '
                             'normalizing it to a distribution; larger values ignore more of the '
                             'correlation "floor" away from the peak')
    parser.add_argument('--time-weight', type=float, default=10.,
                        help='scale of the time CDF relative to the frequency projection in each point; at 1, the '
                             'frequency distance dominates the time distance by ~600x at initialization')
    parser.add_argument('--matching', choices=['hungarian', 'greedy'], default='hungarian')

    # --- VAE ---
    parser.add_argument('--channels', type=int, default=128)
    parser.add_argument('--latent-dim', type=int, default=32)
    parser.add_argument('--n-layers', type=int, default=5,
                        help='down/upsampling layers, each by 4x; 5 gives n_samples / 1024 latent frames')
    parser.add_argument('--kl-weight', type=float, default=1e-3)
    parser.add_argument('--lr', type=float, default=1e-4)

    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--collection', type=str, default='jax_mp_pointcloud_vae')
    parser.add_argument('--port', type=int, default=9994)
    args = parser.parse_args()

    n_positions = args.n_positions or args.min_band_size
    if args.min_band_size % args.time_bins != 0:
        parser.error('--time-bins must divide --min-band-size')
    if args.n_samples % (4 ** args.n_layers) != 0:
        parser.error('--n-samples must be divisible by 4 ** --n-layers')

    coeff_base = args.coeff_base or (args.min_band_size // 2 + 1)
    bands = make_bands(
        args.n_samples, args.min_band_size, args.atom_size, n_positions,
        args.coeff_schedule, coeff_base, args.coeff_growth)
    print_bands(bands, args.n_atoms, args.n_samples, args.samplerate, amp_bits=32)

    collection = LmdbCollection(path=args.collection)
    # names: no underscores, and none may be a prefix of another
    orig_audio, mp_recon_audio, atoms_audio, decoded_audio, prior_audio = loggers(
        ['orig', 'mprecon', 'atoms', 'decoded', 'prior'],
        'audio/wav',
        lambda x: encode_audio(x, samplerate=args.samplerate),
        collection)
    serve_conjure(
        [orig_audio, mp_recon_audio, atoms_audio, decoded_audio, prior_audio],
        port=args.port,
        n_workers=1,
        web_components_version='0.0.102')

    print(f'jax backend: {jax.default_backend()}, devices: {jax.devices()}')

    key = jax.random.key(args.seed)
    key, dict_key, proj_key, model_key = jax.random.split(key, 4)
    stream = batch_stream(args.mode, args.batch_size, args.n_samples, args.samplerate)

    # --- phase 1: dictionaries ---
    if args.dict_path and os.path.exists(args.dict_path):
        stored = np.load(args.dict_path)
        dictionaries = [jnp.asarray(stored[f'band_{band.size}']) for band in bands]
        print(f'loaded dictionaries from {args.dict_path}, skipping phase 1')
    else:
        dictionaries = [
            init_dictionary(k, args.n_atoms, band)
            for k, band in zip(jax.random.split(dict_key, len(bands)), bands)]
        dictionaries, key = learn_dictionaries(
            args, bands, dictionaries, stream, key, mp_recon_audio, orig_audio, atoms_audio)
        if args.dict_path:
            np.savez(args.dict_path, **{f'band_{b.size}': np.asarray(d) for b, d in zip(bands, dictionaries)})

    # --- phase 2: VAE ---
    pca_bases = None
    if args.freq_feature == 'pca':
        pca_bases = fit_pca(
            bands, dictionaries, stream, args.pca_batches, args.proj_dim, proj_key,
            (args.n_steps, args.coeff_sampling, args.selection, args.time_bins, args.time_sharpness,
             args.time_weight))

    pointcloud_loss = make_pointcloud_loss(
        bands, args.n_steps, args.coeff_sampling, args.selection,
        args.time_bins, args.time_sharpness, args.time_weight, args.matching,
        args.freq_feature, args.freq_weight, args.proj_dim, pca_bases, args.pca_residual_weight)
    multiband_loss = make_loss_func('multiband', args.samplerate)

    model = VAE(args.channels, args.latent_dim, args.n_layers, model_key)
    optimizer = optax.apply_if_finite(
        optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.lr)), max_consecutive_errors=100)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))
    latent_frames = args.n_samples // (4 ** args.n_layers)

    def compute_loss(model, dictionaries, batch, key):
        vae_key, pc_key = jax.random.split(key)
        recon, kl = jax.vmap(model)(batch, jax.random.split(vae_key, batch.shape[0]))
        kl = kl.mean()

        pc, (freq_dists, time_dists) = pointcloud_loss(dictionaries, batch, recon, pc_key)
        mb = multiband_loss(batch, recon) / batch.shape[0]

        recon_loss = pc if args.loss == 'pointcloud' else mb
        loss = recon_loss + args.kl_weight * kl
        return loss, (pc, mb, kl, freq_dists, time_dists, recon)

    @eqx.filter_jit
    def train_step(model, opt_state, dictionaries, batch, key):
        (loss, aux), grads = eqx.filter_value_and_grad(compute_loss, has_aux=True)(model, dictionaries, batch, key)
        updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_array))
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss, aux

    @eqx.filter_jit
    def sample_prior(model, key):
        return model.decoder(jax.random.normal(key, (args.latent_dim, latent_frames)))

    for i, batch in zip(itertools.count(), stream):
        key, step_key, prior_key = jax.random.split(key, 3)
        model, opt_state, loss, (pc, mb, kl, freq_dists, time_dists, recon) = train_step(
            model, opt_state, dictionaries, batch, step_key)

        orig_audio(max_norm(np.asarray(batch[0])))
        decoded_audio(max_norm(np.asarray(recon[0])))
        prior_audio(max_norm(np.asarray(sample_prior(model, prior_key))))

        freq_dists, time_dists = np.asarray(freq_dists), np.asarray(time_dists)
        print(f'vae {i} loss {float(loss):.3f}  pointcloud {float(pc):.3f} '
              f'(freq {freq_dists.sum():.3f} time {time_dists.sum():.3f})  '
              f'multiband {float(mb):.1f}  kl {float(kl):.4f}  '
              f'snr {snr_db(np.asarray(batch), np.asarray(batch - recon)):.2f}dB')


if __name__ == '__main__':
    main()
