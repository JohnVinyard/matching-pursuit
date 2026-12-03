"""
`jax_mp_pointcloud_vae.py`, turned inside out: matching pursuit is the
*encoder*, and the loss is a dense, STFT-based one.

    audio
      -> multiband matching pursuit, with frozen dictionaries (--dict-path,
         as saved by `jax_multiband_mp.py`): n_bands * --n-steps events
      -> one token per event (a "point cloud"):
             embedding of (band, atom index)
           + projection of Fourier features of the event's time (its atom's
             center, as a fraction of the clip, so comparable across bands)
           + projection of (log |amplitude|, sign(amplitude))
      -> a set transformer (self-attention, no sequence order; the event's
         time is only known through its features)
      -> bottleneck: one learned query per latent frame, plus the same time
         features of the frame's center, cross-attends to the events, and
         becomes a mean / log variance per frame
      -> the convolutional decoder from `jax_mp_pointcloud_vae.py`
      -> a multi-resolution STFT loss (--loss), optionally plus
         --pointcloud-weight times `jax_mp_pointcloud_vae.py`'s point cloud
         loss, so the same sparse representation is both the encoding and
         (part of) the decoder's objective

Matching pursuit's choices are discrete and only depend on the input, so
it's just (randomized) preprocessing: no gradients pass through it, and the
dictionaries are never updated.  (The point cloud loss runs its own matching
pursuit on both the target and the output, with a shared key, so the
target's events can differ slightly from the encoder's.)  Events that removed nothing (|amp| ~ 0,
e.g. on a silent clip) are masked out of attention.
"""
import argparse
import itertools
from typing import List

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from conjure import LmdbCollection, loggers, serve_conjure
from conjure.logger import encode_audio

from hyper_rnn import batch_stream, fft_frequency_decompose, make_loss_func, max_norm, stft
from jax_mp_pointcloud_vae import Decoder, fit_pca, make_pointcloud_loss
from jax_multiband_mp import (
    COEFF_SCHEDULES, Band, encode_band, fft_frequency_recompose, make_bands, print_bands, snr_db)

# events with |amp| at or below this removed nothing, and are masked out
AMP_EPSILON = 1e-8


# ---------------------------------------------------------------------------
# encoder, part 1: matching pursuit

def make_mp_encoder(bands: List[Band], n_atoms: int, n_steps: int, sampling: str, selection: str, n_samples: int):
    decompose = jax.jit(jax.vmap(lambda x: fft_frequency_decompose(x, bands[0].size)))
    recompose = jax.jit(lambda bs: fft_frequency_recompose(bs, n_samples))

    def encode(dictionaries, batch, key):
        """
        batch:   (batch, n_samples)
        returns: events (token id, time, amplitude), each (batch, n_bands * n_steps),
                 and matching pursuit's reconstruction, (batch, n_samples)
        """
        band_signals = decompose(batch)
        ids, times, amps, recon_bands = [], [], [], []
        for k, (band, x) in enumerate(zip(bands, band_signals)):
            residual, (atom_index, position, amp) = encode_band(
                dictionaries[k], x, jax.random.fold_in(key, k), band, n_steps, sampling, selection)
            ids.append(atom_index + k * n_atoms)
            times.append((position + band.atom_size / 2) / band.size)
            amps.append(amp)
            recon_bands.append(x - residual)
        events = tuple(jnp.concatenate(e, axis=1) for e in (ids, times, amps))
        return events, recompose(recon_bands)

    return encode


# ---------------------------------------------------------------------------
# encoder, part 2: a set transformer

def time_features(t: jnp.ndarray, n_freqs: int) -> jnp.ndarray:
    """t: (...,) in [0, 1) -> (..., 2 * n_freqs), sinusoids of period 1, 1/2, ... 1 / 2 ** (n_freqs - 1)"""
    angles = 2 * jnp.pi * t[..., None] * (2. ** jnp.arange(n_freqs))
    return jnp.concatenate([jnp.sin(angles), jnp.cos(angles)], axis=-1)


class MLP(eqx.Module):
    norm: eqx.nn.LayerNorm
    up: eqx.nn.Linear
    down: eqx.nn.Linear

    def __init__(self, d: int, ratio: int, key):
        k1, k2 = jax.random.split(key)
        self.norm = eqx.nn.LayerNorm(d)
        self.up = eqx.nn.Linear(d, d * ratio, key=k1)
        self.down = eqx.nn.Linear(d * ratio, d, key=k2)

    def __call__(self, x):
        return jax.vmap(lambda h: self.down(jax.nn.gelu(self.up(self.norm(h)))))(x)


class SelfBlock(eqx.Module):
    norm: eqx.nn.LayerNorm
    attn: eqx.nn.MultiheadAttention
    mlp: MLP

    def __init__(self, d: int, n_heads: int, mlp_ratio: int, key):
        k1, k2 = jax.random.split(key)
        self.norm = eqx.nn.LayerNorm(d)
        self.attn = eqx.nn.MultiheadAttention(n_heads, d, key=k1)
        self.mlp = MLP(d, mlp_ratio, k2)

    def __call__(self, x, mask):
        """x: (n, d), mask: (n,) bool, keys that may be attended to"""
        h = jax.vmap(self.norm)(x)
        x = x + self.attn(h, h, h, mask=jnp.broadcast_to(mask[None, :], (x.shape[0], x.shape[0])))
        return x + self.mlp(x)


class CrossBlock(eqx.Module):
    norm_q: eqx.nn.LayerNorm
    norm_kv: eqx.nn.LayerNorm
    attn: eqx.nn.MultiheadAttention
    mlp: MLP

    def __init__(self, d: int, n_heads: int, mlp_ratio: int, key):
        k1, k2 = jax.random.split(key)
        self.norm_q = eqx.nn.LayerNorm(d)
        self.norm_kv = eqx.nn.LayerNorm(d)
        self.attn = eqx.nn.MultiheadAttention(n_heads, d, key=k1)
        self.mlp = MLP(d, mlp_ratio, k2)

    def __call__(self, q, kv, mask):
        """q: (m, d), kv: (n, d), mask: (n,) bool"""
        hq = jax.vmap(self.norm_q)(q)
        hkv = jax.vmap(self.norm_kv)(kv)
        q = q + self.attn(hq, hkv, hkv, mask=jnp.broadcast_to(mask[None, :], (q.shape[0], kv.shape[0])))
        return q + self.mlp(q)


class SetEncoder(eqx.Module):
    atom_embedding: eqx.nn.Embedding
    time_proj: eqx.nn.Linear
    amp_proj: eqx.nn.Linear
    blocks: list
    queries: jnp.ndarray
    cross: CrossBlock
    out_norm: eqx.nn.LayerNorm
    to_mean: eqx.nn.Linear
    to_log_var: eqx.nn.Linear
    n_time_freqs: int = eqx.field(static=True)

    def __init__(
            self,
            n_tokens: int,
            d: int,
            n_heads: int,
            n_layers: int,
            mlp_ratio: int,
            n_time_freqs: int,
            latent_frames: int,
            latent_dim: int,
            key):
        keys = jax.random.split(key, n_layers + 7)
        self.n_time_freqs = n_time_freqs
        self.atom_embedding = eqx.nn.Embedding(n_tokens, d, key=keys[0])
        self.time_proj = eqx.nn.Linear(2 * n_time_freqs, d, key=keys[1])
        self.amp_proj = eqx.nn.Linear(2, d, key=keys[2])
        self.blocks = [SelfBlock(d, n_heads, mlp_ratio, keys[7 + i]) for i in range(n_layers)]
        self.queries = 0.02 * jax.random.normal(keys[3], (latent_frames, d))
        self.cross = CrossBlock(d, n_heads, mlp_ratio, keys[4])
        self.out_norm = eqx.nn.LayerNorm(d)
        self.to_mean = eqx.nn.Linear(d, latent_dim, key=keys[5])
        self.to_log_var = eqx.nn.Linear(d, latent_dim, key=keys[6])

    def __call__(self, ids, times, amps):
        """
        ids, times, amps: (n_events,)
        returns: mean, log variance, each (latent_dim, latent_frames)
        """
        mask = jnp.abs(amps) > AMP_EPSILON
        # log |amp| is roughly in [-14, 2]; the scale just keeps it near unit range
        amp_feat = jnp.stack([jnp.log(jnp.abs(amps) + 1e-6) / 4., jnp.sign(amps)], axis=-1)

        x = (jax.vmap(self.atom_embedding)(ids)
             + jax.vmap(self.time_proj)(time_features(times, self.n_time_freqs))
             + jax.vmap(self.amp_proj)(amp_feat))
        for block in self.blocks:
            x = block(x, mask)

        n_frames = self.queries.shape[0]
        centers = (jnp.arange(n_frames) + 0.5) / n_frames
        q = self.queries + jax.vmap(self.time_proj)(time_features(centers, self.n_time_freqs))
        q = self.cross(q, x, mask)

        h = jax.vmap(self.out_norm)(q)
        return jax.vmap(self.to_mean)(h).T, jax.vmap(self.to_log_var)(h).T


class SetVAE(eqx.Module):
    encoder: SetEncoder
    decoder: Decoder

    def __init__(self, encoder: SetEncoder, decoder: Decoder):
        self.encoder = encoder
        self.decoder = decoder

    def __call__(self, ids, times, amps, key):
        mean, log_var = self.encoder(ids, times, amps)
        z = mean + jnp.exp(0.5 * log_var) * jax.random.normal(key, mean.shape)
        kl = 0.5 * jnp.mean(mean ** 2 + jnp.exp(log_var) - log_var - 1)
        return self.decoder(z), kl


# ---------------------------------------------------------------------------
# loss

def make_stft_loss(sizes: List[int], epsilon: float = 1e-5):
    """
    The usual multi-resolution STFT loss: per window size (hop = size / 4),
    spectral convergence plus mean absolute log-magnitude difference,
    averaged over the batch and summed over sizes.  (Spectral convergence
    is skipped for silent targets.)
    """
    def loss(target, recon):
        total = 0.
        for ws in sizes:
            spec = jax.vmap(lambda x: stft(x, ws, ws // 4, pad=True))
            t, r = spec(target), spec(recon)
            t_norm = jnp.linalg.norm(t.reshape(t.shape[0], -1), axis=-1)
            diff_norm = jnp.linalg.norm((t - r).reshape(t.shape[0], -1), axis=-1)
            # spectral convergence is undefined for a silent target; the
            # log-magnitude term still pushes the output toward silence
            silent = t_norm < 1e-3
            sc = jnp.where(silent, 0., diff_norm / jnp.where(silent, 1., t_norm))
            lm = jnp.abs(jnp.log(t + epsilon) - jnp.log(r + epsilon)).mean(axis=(-1, -2))
            total = total + (sc + lm).mean()
        return total

    return loss


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=['train', 'overfit'], default='train')
    parser.add_argument('--batch-size', type=int, default=2, help='ignored in overfit mode')
    parser.add_argument('--n-samples', type=int, default=2 ** 17)
    parser.add_argument('--samplerate', type=int, default=22050)

    # --- matching pursuit encoder (see jax_multiband_mp.py); must match --dict-path ---
    parser.add_argument('--dict-path', type=str, default='dicts.npz',
                        help='.npz of dictionaries, as saved by jax_multiband_mp.py')
    parser.add_argument('--min-band-size', type=int, default=2048)
    parser.add_argument('--atom-size', type=int, default=64)
    parser.add_argument('--n-atoms', type=int, default=1024)
    parser.add_argument('--n-steps', type=int, default=128, help='matching pursuit steps (and events) per band')
    parser.add_argument('--coeff-schedule', choices=list(COEFF_SCHEDULES), default='constant')
    parser.add_argument('--coeff-base', type=int, default=None)
    parser.add_argument('--coeff-growth', type=float, default=2.)
    parser.add_argument('--coeff-sampling', choices=['uniform', 'magnitude', 'topk'], default='uniform')
    parser.add_argument('--n-positions', type=int, default=None)
    parser.add_argument('--selection', choices=['envelope', 'real'], default='envelope')

    # --- set transformer ---
    parser.add_argument('--d-model', type=int, default=256)
    parser.add_argument('--n-heads', type=int, default=8)
    parser.add_argument('--n-transformer-layers', type=int, default=4)
    parser.add_argument('--mlp-ratio', type=int, default=4)
    parser.add_argument('--time-freqs', type=int, default=12,
                        help='sinusoidal time features, periods 1 down to 2 ** -(time_freqs - 1) of the clip')

    # --- bottleneck and decoder ---
    parser.add_argument('--channels', type=int, default=128)
    parser.add_argument('--latent-dim', type=int, default=32)
    parser.add_argument('--n-layers', type=int, default=5,
                        help='decoder upsampling layers, each by 4x; 5 gives n_samples / 1024 latent frames')
    parser.add_argument('--kl-weight', type=float, default=1e-3)
    parser.add_argument('--lr', type=float, default=1e-4)

    # --- loss ---
    parser.add_argument('--loss', choices=['stft', 'multiband', 'mel'], default='stft',
                        help="'stft' is multi-resolution (see --stft-sizes); the others are hyper_rnn's")
    parser.add_argument('--stft-sizes', type=str, default='2048,1024,512,256,128,64')

    # --- optional point cloud loss (see jax_mp_pointcloud_vae.py) ---
    parser.add_argument('--pointcloud-weight', type=float, default=0.,
                        help='weight of the point cloud loss, added to --loss; 0 disables it (and its cost)')
    parser.add_argument('--freq-feature', choices=['full', 'random', 'pca'], default='full')
    parser.add_argument('--freq-weight', type=float, default=32.)
    parser.add_argument('--proj-dim', type=int, default=32, help="'random' and 'pca' only")
    parser.add_argument('--pca-batches', type=int, default=16, help="'pca' only")
    parser.add_argument('--pca-residual-weight', type=float, default=0.1, help="'pca' only")
    parser.add_argument('--time-bins', type=int, default=64, help='must divide --min-band-size')
    parser.add_argument('--time-sharpness', type=float, default=2.)
    parser.add_argument('--time-weight', type=float, default=10.)
    parser.add_argument('--matching', choices=['hungarian', 'greedy'], default='hungarian')

    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--collection', type=str, default='jax_mp_set_vae')
    parser.add_argument('--port', type=int, default=9993)
    args = parser.parse_args()

    if args.n_samples % (4 ** args.n_layers) != 0:
        parser.error('--n-samples must be divisible by 4 ** --n-layers')
    if args.min_band_size % args.time_bins != 0:
        parser.error('--time-bins must divide --min-band-size')

    n_positions = args.n_positions or args.min_band_size
    coeff_base = args.coeff_base or (args.min_band_size // 2 + 1)
    bands = make_bands(
        args.n_samples, args.min_band_size, args.atom_size, n_positions,
        args.coeff_schedule, coeff_base, args.coeff_growth)
    print_bands(bands, args.n_atoms, args.n_samples, args.samplerate, amp_bits=32)

    stored = np.load(args.dict_path)
    dictionaries = []
    for band in bands:
        name = f'band_{band.size}'
        expected = (args.n_atoms, band.atom_size)
        if name not in stored or stored[name].shape != expected:
            got = stored[name].shape if name in stored else 'missing'
            parser.error(f'{args.dict_path}: {name} is {got}, expected {expected}; '
                         f'do the matching pursuit arguments match the ones it was trained with?')
        dictionaries.append(jnp.asarray(stored[name]))
    print(f'loaded dictionaries from {args.dict_path}')

    collection = LmdbCollection(path=args.collection)
    # names: no underscores, and none may be a prefix of another
    orig_audio, mp_recon_audio, decoded_audio, prior_audio = loggers(
        ['orig', 'mprecon', 'decoded', 'prior'],
        'audio/wav',
        lambda x: encode_audio(x, samplerate=args.samplerate),
        collection)
    serve_conjure(
        [orig_audio, mp_recon_audio, decoded_audio, prior_audio],
        port=args.port,
        n_workers=1,
        web_components_version='0.0.102')

    print(f'jax backend: {jax.default_backend()}, devices: {jax.devices()}')

    latent_frames = args.n_samples // (4 ** args.n_layers)
    key = jax.random.key(args.seed)
    key, enc_key, dec_key = jax.random.split(key, 3)
    model = SetVAE(
        SetEncoder(
            len(bands) * args.n_atoms, args.d_model, args.n_heads, args.n_transformer_layers, args.mlp_ratio,
            args.time_freqs, latent_frames, args.latent_dim, enc_key),
        Decoder(args.channels, args.latent_dim, args.n_layers, dec_key))
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array)))
    print(f'{n_params:,} parameters, {len(bands) * args.n_steps} events per example, '
          f'{latent_frames} latent frames')

    mp_encode = make_mp_encoder(
        bands, args.n_atoms, args.n_steps, args.coeff_sampling, args.selection, args.n_samples)
    if args.loss == 'stft':
        recon_loss_func = make_stft_loss([int(s) for s in args.stft_sizes.split(',')])
    else:
        dense = make_loss_func(args.loss, args.samplerate)
        recon_loss_func = lambda t, r: dense(t, r) / t.shape[0]

    stream = batch_stream(args.mode, args.batch_size, args.n_samples, args.samplerate)

    use_pointcloud = args.pointcloud_weight > 0
    pointcloud_loss = None
    if use_pointcloud:
        pca_bases = None
        if args.freq_feature == 'pca':
            key, pca_key = jax.random.split(key)
            pca_bases = fit_pca(
                bands, dictionaries, stream, args.pca_batches, args.proj_dim, pca_key,
                (args.n_steps, args.coeff_sampling, args.selection, args.time_bins, args.time_sharpness,
                 args.time_weight))
        pointcloud_loss = make_pointcloud_loss(
            bands, args.n_steps, args.coeff_sampling, args.selection,
            args.time_bins, args.time_sharpness, args.time_weight, args.matching,
            args.freq_feature, args.freq_weight, args.proj_dim, pca_bases, args.pca_residual_weight)

    optimizer = optax.apply_if_finite(
        optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.lr)), max_consecutive_errors=100)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    def compute_loss(model, dictionaries, batch, events, key):
        vae_key, pc_key = jax.random.split(key)
        ids, times, amps = events
        recon, kl = jax.vmap(model)(ids, times, amps, jax.random.split(vae_key, batch.shape[0]))
        kl = kl.mean()
        recon_loss = recon_loss_func(batch, recon)
        loss = recon_loss + args.kl_weight * kl

        if use_pointcloud:
            pc, (freq_dists, time_dists) = pointcloud_loss(dictionaries, batch, recon, pc_key)
            loss = loss + args.pointcloud_weight * pc
        else:
            pc = freq_dists = time_dists = jnp.zeros(())
        return loss, (recon_loss, kl, pc, freq_dists.sum(), time_dists.sum(), recon)

    @eqx.filter_jit
    def train_step(model, opt_state, dictionaries, batch, events, key):
        (loss, aux), grads = eqx.filter_value_and_grad(compute_loss, has_aux=True)(
            model, dictionaries, batch, events, key)
        updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_array))
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss, aux

    @eqx.filter_jit
    def sample_prior(model, key):
        return model.decoder(jax.random.normal(key, (args.latent_dim, latent_frames)))

    for i, batch in zip(itertools.count(), stream):
        key, mp_key, step_key, prior_key = jax.random.split(key, 4)
        events, mp_recon = mp_encode(dictionaries, batch, mp_key)
        model, opt_state, loss, (recon_loss, kl, pc, freq_dist, time_dist, recon) = train_step(
            model, opt_state, dictionaries, batch, events, step_key)

        orig_audio(max_norm(np.asarray(batch[0])))
        mp_recon_audio(max_norm(np.asarray(mp_recon[0])))
        decoded_audio(max_norm(np.asarray(recon[0])))
        prior_audio(max_norm(np.asarray(sample_prior(model, prior_key))))

        b = np.asarray(batch)
        pc_report = (f'pointcloud {float(pc):.3f} (freq {float(freq_dist):.3f} time {float(time_dist):.3f})  '
                     if use_pointcloud else '')
        print(f'{i} loss {float(loss):.4f}  {args.loss} {float(recon_loss):.4f}  {pc_report}kl {float(kl):.4f}  '
              f'snr {snr_db(b, b - np.asarray(recon)):.2f}dB  '
              f'(mp {snr_db(b, b - np.asarray(mp_recon)):.2f}dB)')


if __name__ == '__main__':
    main()
