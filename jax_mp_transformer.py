"""
An autoregressive transformer over the sparse files written by
`jax_multiband_mp.py --mode encode`, for continuation and unconditional
generation.

Each file is a set of events `(band, atom, position, amplitude)`. Events from
every band are merged and sorted by time (full-samplerate samples; ties by
band, then atom), and each event becomes one token with three parts:

    atom    joint id `band * n_atoms + atom` (so the band is implied)
    dt      time since the previous event: exact integer samples below
            --dt-exact, then log-spaced bins out to --dt-max
    amp     sign and log2 |amplitude|, in --amp-bins bins per sign

The input at position i is the embedding of event i - 1 (a learned BOS at
position 0), and the output predicts event i, one part at a time:

    h                          -> atom logits
    h + E_atom(atom)           -> dt logits
    h + E_atom(atom) + E_dt(dt) -> amp logits

Training uses the true parts (teacher forcing), and sampling feeds back the
sampled ones. Attention uses rotary embeddings: half of each head's rotary
frequencies rotate with the event's *time* (so every query sees its exact
time offset to every earlier event), and half with its index in the sequence
(which separates simultaneous events).

The loss is the event's code length, so bits/event times the dataset's
event rate is a bitrate for the quantized events, and can be compared with
the naive cost of the same quantization, printed at startup.

Monitored with conjure: loss curves, plus decoded audio of a real crop
('truth'), its second half regenerated from its first ('continued'), and an
unconditional sample ('sampled').
"""
import argparse
import glob
import json
import os
import time
from functools import partial
from typing import List, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from conjure import LmdbCollection, NumpyDeserializer, NumpySerializer, SupportedContentType, loggers, serve_conjure
from conjure.logger import encode_audio

from hyper_rnn import max_norm
from jax_multiband_mp import Band, decode_file, dictionary_hash, load_dictionaries, make_bands


# ---------------------------------------------------------------------------
# tokenization

class Vocab(NamedTuple):
    n_bands: int
    n_atoms: int
    # dt: bins [0, dt_exact) are exact sample counts; the rest are log-spaced
    dt_exact: int
    dt_log_bins: int
    dt_max: int
    # amp: (sign, log2 magnitude) with `amp_bins` magnitude bins per sign
    amp_bins: int
    log2_amp_lo: float
    log2_amp_hi: float

    @property
    def n_atom_tokens(self) -> int:
        return self.n_bands * self.n_atoms

    @property
    def n_dt(self) -> int:
        return self.dt_exact + self.dt_log_bins

    @property
    def n_amp(self) -> int:
        return 2 * self.amp_bins

    def dt_bin(self, dt: np.ndarray) -> np.ndarray:
        dt = np.asarray(dt, dtype=np.int64)
        ratio = np.log2(np.maximum(dt, self.dt_exact) / self.dt_exact) / np.log2(self.dt_max / self.dt_exact)
        log_bin = self.dt_exact + np.clip(np.floor(ratio * self.dt_log_bins), 0, self.dt_log_bins - 1)
        return np.where(dt < self.dt_exact, dt, log_bin).astype(np.int32)

    def dt_values(self) -> np.ndarray:
        """The number of samples each dt bin decodes to (log bins decode to their geometric centers)"""
        octaves = np.log2(self.dt_max / self.dt_exact)
        centers = self.dt_exact * 2 ** ((np.arange(self.dt_log_bins) + 0.5) * octaves / self.dt_log_bins)
        return np.concatenate([np.arange(self.dt_exact), np.rint(centers)]).astype(np.int64)

    def amp_bin(self, amp: np.ndarray) -> np.ndarray:
        amp = np.asarray(amp, dtype=np.float64)
        m = np.log2(np.maximum(np.abs(amp), 1e-30))
        m = (m - self.log2_amp_lo) / (self.log2_amp_hi - self.log2_amp_lo) * self.amp_bins
        m = np.clip(np.floor(m), 0, self.amp_bins - 1)
        return (m + self.amp_bins * (amp < 0)).astype(np.int32)

    def amp_values(self) -> np.ndarray:
        step = (self.log2_amp_hi - self.log2_amp_lo) / self.amp_bins
        mag = 2 ** (self.log2_amp_lo + (np.arange(self.amp_bins) + 0.5) * step)
        return np.concatenate([mag, -mag]).astype(np.float32)

    def naive_bits(self) -> float:
        """Bits per event with fixed-length codes for the same quantization"""
        return float(np.log2(self.n_atom_tokens) + np.log2(self.n_dt) + np.log2(self.n_amp))


# ---------------------------------------------------------------------------
# data

class Meta(NamedTuple):
    n_samples: int
    min_band_size: int
    atom_size: int
    n_atoms: int
    samplerate: int
    dict_path: str
    dict_hash: str


def file_events(stored, bands: List[Band], n_atoms: int):
    """Every event of an encoded file, as (joint atom, full-rate time, amp), sorted by time, then joint atom"""
    top = bands[-1].size
    atoms, times, amps = [], [], []
    for band in bands:
        atoms.append(band.index * n_atoms + stored[f'band_{band.size}_atom'].astype(np.int32))
        times.append(stored[f'band_{band.size}_position'].astype(np.int64) * (top // band.size))
        amps.append(stored[f'band_{band.size}_amp'].astype(np.float32))
    atom, t, amp = np.concatenate(atoms), np.concatenate(times), np.concatenate(amps)
    order = np.lexsort((atom, t))
    return atom[order], t[order], amp[order]


class Dataset:
    """Every file's tokens, concatenated, with offsets; crops never cross a file boundary"""

    def __init__(self, paths: List[str], vocab: Vocab, bands: List[Band], n_atoms: int):
        tokens, self.offsets, self.lengths, self.names, seconds = [], [], [], [], 0.
        offset = 0
        for p in paths:
            stored = np.load(p)
            atom, t, amp = file_events(stored, bands, n_atoms)
            dt = np.diff(t, prepend=0)
            tokens.append(np.stack([atom, vocab.dt_bin(dt), vocab.amp_bin(amp)], axis=-1).astype(np.int16))
            self.offsets.append(offset)
            self.lengths.append(len(atom))
            self.names.append(os.path.splitext(os.path.basename(p))[0])
            offset += len(atom)
            seconds += int(stored['length']) / int(stored['samplerate'])
        self.tokens = np.concatenate(tokens)
        self.offsets = np.array(self.offsets)
        self.lengths = np.array(self.lengths)
        self.seconds = seconds

    @property
    def n_events(self) -> int:
        return len(self.tokens)

    @property
    def events_per_second(self) -> float:
        return self.n_events / self.seconds

    def crops(self, rng: np.random.Generator, batch_size: int, length: int) -> np.ndarray:
        """(batch, length, 3) int32 crops, from files chosen in proportion to their event counts"""
        eligible = self.lengths >= length
        p = np.where(eligible, self.lengths, 0) / np.where(eligible, self.lengths, 0).sum()
        files = rng.choice(len(self.lengths), size=batch_size, p=p)
        starts = self.offsets[files] + rng.integers(0, self.lengths[files] - length + 1)
        return self.tokens[starts[:, None] + np.arange(length)[None, :]].astype(np.int32)


# ---------------------------------------------------------------------------
# model

def normal(key, shape, std):
    return std * jax.random.normal(key, shape, dtype=jnp.float32)


class Linear(eqx.Module):
    w: jax.Array

    def __init__(self, key, n_in: int, n_out: int, std: float = None):
        self.w = normal(key, (n_in, n_out), std if std is not None else n_in ** -0.5)

    def __call__(self, x):
        return x @ self.w


class RMSNorm(eqx.Module):
    scale: jax.Array

    def __init__(self, dim: int):
        self.scale = jnp.ones((dim,))

    def __call__(self, x):
        x32 = x.astype(jnp.float32)
        return (x32 * jax.lax.rsqrt(jnp.mean(x32 ** 2, axis=-1, keepdims=True) + 1e-6) * self.scale).astype(x.dtype)


def rotate(x, cos, sin):
    """x: (..., head_dim), cos/sin: (..., head_dim // 2), broadcast against x's leading axes"""
    x1, x2 = jnp.split(x, 2, axis=-1)
    return jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


def rotary_angles(tau, index, head_dim: int, time_periods: tuple):
    """
    tau: time in samples, index: position in the sequence, both (...,).
    Returns (..., head_dim // 2) angles: the first half rotate with time, at
    geometrically spaced periods between `time_periods`, and the second
    with index, as in standard RoPE.
    """
    n = head_dim // 4
    lo, hi = time_periods
    periods = lo * (hi / lo) ** (jnp.arange(n) / max(1, n - 1))
    time_angles = 2 * jnp.pi * tau[..., None].astype(jnp.float32) / periods
    index_freqs = 10000. ** (-jnp.arange(head_dim // 2 - n) / (head_dim // 2 - n))
    index = jnp.broadcast_to(index, tau.shape)
    index_angles = index[..., None].astype(jnp.float32) * index_freqs
    return jnp.concatenate([time_angles, index_angles], axis=-1)


class Block(eqx.Module):
    norm1: RMSNorm
    qkv: Linear
    q_norm: RMSNorm
    k_norm: RMSNorm
    out: Linear
    norm2: RMSNorm
    up: Linear
    down: Linear
    n_heads: int = eqx.field(static=True)

    def __init__(self, key, dim: int, n_heads: int, n_layers: int):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        head_dim = dim // n_heads
        residual_std = dim ** -0.5 / np.sqrt(2 * n_layers)
        self.n_heads = n_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = Linear(k1, dim, 3 * dim)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)
        self.out = Linear(k2, dim, dim, residual_std)
        self.norm2 = RMSNorm(dim)
        self.up = Linear(k3, dim, 4 * dim)
        self.down = Linear(k4, 4 * dim, dim, residual_std / 2)

    def project(self, x, cos, sin):
        *lead, dim = x.shape
        q, k, v = jnp.split(self.qkv(self.norm1(x)), 3, axis=-1)
        shape = (*lead, self.n_heads, dim // self.n_heads)
        q, k, v = q.reshape(shape), k.reshape(shape), v.reshape(shape)
        q = rotate(self.q_norm(q), cos[..., None, :], sin[..., None, :])
        k = rotate(self.k_norm(k), cos[..., None, :], sin[..., None, :])
        return q, k, v

    def finish(self, x, attended):
        x = x + self.out(attended.reshape(x.shape))
        return x + self.down(jax.nn.gelu(self.up(self.norm2(x))))

    def __call__(self, x, cos, sin, implementation):
        """x: (batch, length, dim), causal"""
        q, k, v = self.project(x, cos, sin)
        dtype = jnp.bfloat16 if implementation == 'cudnn' else jnp.float32
        a = jax.nn.dot_product_attention(
            q.astype(dtype), k.astype(dtype), v.astype(dtype), is_causal=True, implementation=implementation)
        return self.finish(x, a.astype(x.dtype))

    def step(self, x, cos, sin, i, cache_k, cache_v):
        """One position, against a cache. x: (batch, dim), caches: (batch, length, heads, head_dim)"""
        q, k, v = self.project(x, cos, sin)
        cache_k = jax.lax.dynamic_update_slice_in_dim(cache_k, k[:, None], i, axis=1)
        cache_v = jax.lax.dynamic_update_slice_in_dim(cache_v, v[:, None], i, axis=1)
        scores = jnp.einsum('bnh,blnh->bnl', q, cache_k) / np.sqrt(q.shape[-1])
        scores = jnp.where(jnp.arange(cache_k.shape[1]) <= i, scores, -jnp.inf)
        a = jnp.einsum('bnl,blnh->bnh', jax.nn.softmax(scores, axis=-1), cache_v)
        return self.finish(x, a), cache_k, cache_v


class Head(eqx.Module):
    norm: RMSNorm
    hidden: Linear
    out: Linear

    def __init__(self, key, dim: int, n_out: int):
        k1, k2 = jax.random.split(key)
        self.norm = RMSNorm(dim)
        self.hidden = Linear(k1, dim, dim)
        self.out = Linear(k2, dim, n_out, std=0.)

    def __call__(self, h):
        return self.out(jax.nn.gelu(self.hidden(self.norm(h))))


class Transformer(eqx.Module):
    atom_embedding: jax.Array
    dt_embedding: jax.Array
    amp_embedding: jax.Array
    bos: jax.Array
    blocks: List[Block]
    norm: RMSNorm
    # output side: atom first, then dt given the atom, then amp given both
    atom_head: Head
    head_atom_embedding: jax.Array
    dt_head: Head
    head_dt_embedding: jax.Array
    amp_head: Head
    head_dim: int = eqx.field(static=True)
    time_periods: tuple = eqx.field(static=True)

    def __init__(self, key, vocab: Vocab, dim: int, n_layers: int, n_heads: int, time_periods: tuple):
        keys = jax.random.split(key, 10 + n_layers)
        std = dim ** -0.5
        self.atom_embedding = normal(keys[0], (vocab.n_atom_tokens, dim), std)
        self.dt_embedding = normal(keys[1], (vocab.n_dt, dim), std)
        self.amp_embedding = normal(keys[2], (vocab.n_amp, dim), std)
        self.bos = normal(keys[3], (dim,), std)
        self.blocks = [Block(k, dim, n_heads, n_layers) for k in keys[10:]]
        self.norm = RMSNorm(dim)
        self.atom_head = Head(keys[4], dim, vocab.n_atom_tokens)
        self.head_atom_embedding = normal(keys[5], (vocab.n_atom_tokens, dim), std)
        self.dt_head = Head(keys[6], dim, vocab.n_dt)
        self.head_dt_embedding = normal(keys[7], (vocab.n_dt, dim), std)
        self.amp_head = Head(keys[8], dim, vocab.n_amp)
        self.head_dim = dim // n_heads
        self.time_periods = time_periods

    def embed(self, atom, dt, amp):
        return self.atom_embedding[atom] + self.dt_embedding[dt] + self.amp_embedding[amp]

    def __call__(self, tokens, tau, implementation: str, remat: bool):
        """
        tokens: (batch, length, 3) events, tau: (batch, length) their times
        (relative to the crop's start).  Returns logits predicting each
        event from those before it.
        """
        batch, length, _ = tokens.shape
        atom, dt, amp = tokens[..., 0], tokens[..., 1], tokens[..., 2]
        # shift right: position i sees event i - 1, BOS (at time 0) at position 0
        x = self.embed(atom[:, :-1], dt[:, :-1], amp[:, :-1])
        x = jnp.concatenate([jnp.broadcast_to(self.bos, (batch, 1, x.shape[-1])), x], axis=1)
        input_tau = jnp.concatenate([jnp.zeros((batch, 1), tau.dtype), tau[:, :-1]], axis=1)
        angles = rotary_angles(input_tau, jnp.arange(length)[None, :], self.head_dim, self.time_periods)
        cos, sin = jnp.cos(angles), jnp.sin(angles)

        for block in self.blocks:
            fn = partial(block, implementation=implementation)
            x = (jax.checkpoint(fn) if remat else fn)(x, cos, sin)
        h = self.norm(x)

        h_atom = h + self.head_atom_embedding[atom]
        h_dt = h_atom + self.head_dt_embedding[dt]
        return self.atom_head(h), self.dt_head(h_atom), self.amp_head(h_dt)


def crop_times(tokens, dt_values):
    """Each event's time, relative to the crop (BOS is at 0, so the first event is at its own dt)"""
    return jnp.cumsum(dt_values[tokens[..., 1]], axis=-1)


def loss_fn(model, tokens, dt_values, implementation, remat):
    tau = crop_times(tokens, dt_values)
    logits = model(tokens, tau, implementation, remat)
    nats = [optax.softmax_cross_entropy_with_integer_labels(l.astype(jnp.float32), tokens[..., i]).mean()
            for i, l in enumerate(logits)]
    # bits per event, per part
    parts = jnp.stack(nats) / np.log(2)
    return parts.sum(), parts


# ---------------------------------------------------------------------------
# sampling (with a key/value cache)

@partial(eqx.filter_jit)
def generate(model: Transformer, key, prompt, n_prompt, dt_values, temperature):
    """
    prompt: (batch, length, 3); the first `n_prompt` events are copied from
    it, and the rest sampled.  n_prompt = 0 is unconditional.  Returns
    (batch, length, 3) events.
    """
    batch, length, _ = prompt.shape
    dim = model.bos.shape[0]
    n_heads = model.blocks[0].n_heads
    caches = [(jnp.zeros((batch, length, n_heads, dim // n_heads)),) * 2 for _ in model.blocks]

    def sample(key, logits):
        return jax.random.categorical(key, logits / temperature, axis=-1)

    def step(carry, inputs):
        caches, previous, tau = carry
        i, key, forced = inputs
        x = jnp.where(i == 0, model.bos[None, :], model.embed(previous[:, 0], previous[:, 1], previous[:, 2]))
        angles = rotary_angles(tau, jnp.full((batch,), i), model.head_dim, model.time_periods)
        cos, sin = jnp.cos(angles), jnp.sin(angles)
        new_caches = []
        for block, (ck, cv) in zip(model.blocks, caches):
            x, ck, cv = block.step(x, cos, sin, i, ck, cv)
            new_caches.append((ck, cv))
        h = model.norm(x)

        use_prompt = i < n_prompt
        k1, k2, k3 = jax.random.split(key, 3)
        atom = jnp.where(use_prompt, forced[:, 0], sample(k1, model.atom_head(h)))
        h = h + model.head_atom_embedding[atom]
        dt = jnp.where(use_prompt, forced[:, 1], sample(k2, model.dt_head(h)))
        h = h + model.head_dt_embedding[dt]
        amp = jnp.where(use_prompt, forced[:, 2], sample(k3, model.amp_head(h)))
        event = jnp.stack([atom, dt, amp], axis=-1)
        return (new_caches, event, tau + dt_values[dt]), event

    init = (caches, jnp.zeros((batch, 3), jnp.int32), jnp.zeros((batch,), dt_values.dtype))
    inputs = (jnp.arange(length), jax.random.split(key, length), jnp.swapaxes(prompt, 0, 1))
    _, events = jax.lax.scan(step, init, inputs)
    return jnp.swapaxes(events, 0, 1)


# ---------------------------------------------------------------------------
# decoding events back to audio

def events_to_encoded(atom, times, amp, bands: List[Band], n_atoms: int, max_samples: int):
    """Joint atom ids, full-rate times and amplitudes, in `decode_file`'s format"""
    top = bands[-1]
    keep = (times >= 0) & (times < max_samples)
    atom, times, amp = atom[keep], times[keep], amp[keep]
    tail = top.atom_size
    unit = bands[-1].size // bands[0].size
    padded = int(np.ceil((max(int(times.max(initial=0)), 0) + tail + 1) / unit) * unit)
    encoded = {'length': padded, 'padded_length': padded}
    for band in bands:
        sel = atom // n_atoms == band.index
        encoded[f'band_{band.size}_atom'] = atom[sel] % n_atoms
        encoded[f'band_{band.size}_position'] = times[sel] // (top.size // band.size)
        encoded[f'band_{band.size}_amp'] = amp[sel]
    return encoded


def render(tokens: np.ndarray, vocab: Vocab, dictionaries, bands: List[Band], max_samples: int) -> np.ndarray:
    """(length, 3) tokens -> audio, at the full samplerate"""
    times = np.cumsum(vocab.dt_values()[tokens[:, 1]])
    amp = vocab.amp_values()[tokens[:, 2]]
    encoded = events_to_encoded(tokens[:, 0], times, amp, bands, vocab.n_atoms, max_samples)
    return decode_file(encoded, dictionaries, bands)


def quantization_check(path: str, vocab: Vocab, dictionaries, bands: List[Band], n_atoms: int, n_events: int):
    """SNR of a crop decoded from quantized tokens, against the same events decoded exactly"""
    atom, t, amp = file_events(np.load(path), bands, n_atoms)
    start = len(atom) // 2
    atom, t, amp = atom[start:start + n_events], t[start:start + n_events], amp[start:start + n_events]
    t = t - t[0]
    exact = decode_file(events_to_encoded(atom, t, amp, bands, n_atoms, np.inf), dictionaries, bands)
    q_amp = vocab.amp_values()[vocab.amp_bin(amp)]
    q_t = np.cumsum(vocab.dt_values()[vocab.dt_bin(np.diff(t, prepend=0))])
    quantized = decode_file(events_to_encoded(atom, q_t, q_amp, bands, n_atoms, np.inf), dictionaries, bands)
    n = min(len(exact), len(quantized))
    err = exact[:n] - quantized[:n]
    return 10 * np.log10((exact[:n] ** 2).sum() / max((err ** 2).sum(), 1e-30))


# ---------------------------------------------------------------------------

def read_meta(path: str, dict_path: str = None) -> Meta:
    s = np.load(path)
    return Meta(
        n_samples=int(s['n_samples']), min_band_size=int(s['min_band_size']), atom_size=int(s['atom_size']),
        n_atoms=int(s['n_atoms']), samplerate=int(s['samplerate']),
        dict_path=dict_path or str(s['dict_path']), dict_hash=str(s['dict_hash']))


def save_checkpoint(path: str, model, opt_state, step: int, config: dict):
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        f.write((json.dumps({**config, 'step': step}) + '\n').encode())
        eqx.tree_serialise_leaves(f, (model, opt_state))
    os.replace(tmp, path)


def load_checkpoint(path: str, like):
    with open(path, 'rb') as f:
        config = json.loads(f.readline().decode())
        model, opt_state = eqx.tree_deserialise_leaves(f, like)
    return model, opt_state, config


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--encoded-dir', type=str, default='encoded/musicnet',
                        help='directory of .npz files written by `jax_multiband_mp.py --mode encode`')
    parser.add_argument('--dict-path', type=str, default=None,
                        help="dictionaries for rendering audio; defaults to the path recorded in the encodings "
                             "(its hash must match theirs)")
    parser.add_argument('--val-every', type=int, default=20,
                        help='every this-many-th file (sorted by name) is held out for validation')
    # tokenization
    parser.add_argument('--dt-exact', type=int, default=1024,
                        help='time steps below this many samples are coded exactly (99.9%% of them, at 22050Hz)')
    parser.add_argument('--dt-log-bins', type=int, default=32)
    parser.add_argument('--dt-max', type=int, default=2 ** 20, help='longest time step, in samples')
    parser.add_argument('--amp-bins', type=int, default=256, help='log-magnitude bins, per sign')
    parser.add_argument('--log2-amp-range', type=float, nargs=2, default=(-22., 4.))
    # model
    parser.add_argument('--context', type=int, default=2048, help='events per training crop (and generated)')
    parser.add_argument('--dim', type=int, default=512)
    parser.add_argument('--n-layers', type=int, default=8)
    parser.add_argument('--n-heads', type=int, default=8)
    parser.add_argument('--time-periods', type=float, nargs=2, default=(8., 2. ** 20),
                        help='shortest and longest period of the time rotary frequencies, in samples')
    parser.add_argument('--attention', choices=['cudnn', 'xla'], default='cudnn',
                        help="'cudnn' is flash attention in bfloat16; 'xla' is float32, and needs far more memory")
    parser.add_argument('--remat', action='store_true',
                        help="recompute each block's activations in the backward pass: less memory, ~20%% slower")
    # optimization
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--warmup', type=int, default=1000)
    parser.add_argument('--max-steps', type=int, default=100000, help='the learning rate decays to 10%% by here')
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--overfit', action='store_true', help='train on a single, fixed batch')
    # monitoring
    parser.add_argument('--log-every', type=int, default=50)
    parser.add_argument('--val-batches', type=int, default=8)
    parser.add_argument('--val-every-steps', type=int, default=250)
    parser.add_argument('--sample-every', type=int, default=250,
                        help='steps between logged samples (each round takes ~10s at the default size)')
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--checkpoint', type=str, default='mp_transformer.eqx',
                        help='saved every --save-every steps, and resumed from if it exists')
    parser.add_argument('--save-every', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--collection', type=str, default='jax_mp_transformer')
    parser.add_argument('--port', type=int, default=9993)
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.encoded_dir, '**', '*.npz'), recursive=True))
    if not paths:
        parser.error(f'no .npz files under {args.encoded_dir}')
    meta = read_meta(paths[0], args.dict_path)
    for p in paths:
        other = read_meta(p, args.dict_path)
        if other._replace(dict_path=meta.dict_path) != meta:
            parser.error(f'{p} was encoded differently from {paths[0]}: {other} vs {meta}')

    bands = make_bands(meta.n_samples, meta.min_band_size, meta.atom_size, meta.min_band_size,
                       'constant', meta.min_band_size // 2 + 1, 2.)
    dictionaries = [np.asarray(d) for d in load_dictionaries(meta.dict_path, bands, meta.n_atoms)]
    if dictionary_hash(dictionaries) != meta.dict_hash:
        parser.error(f'{meta.dict_path} has hash {dictionary_hash(dictionaries)}, '
                     f'but the encodings were made with {meta.dict_hash}')

    vocab = Vocab(
        n_bands=len(bands), n_atoms=meta.n_atoms, dt_exact=args.dt_exact, dt_log_bins=args.dt_log_bins,
        dt_max=args.dt_max, amp_bins=args.amp_bins,
        log2_amp_lo=args.log2_amp_range[0], log2_amp_hi=args.log2_amp_range[1])

    val_paths = paths[::args.val_every]
    train_paths = [p for p in paths if p not in set(val_paths)]
    start = time.perf_counter()
    train, val = Dataset(train_paths, vocab, bands, meta.n_atoms), Dataset(val_paths, vocab, bands, meta.n_atoms)
    rate = train.events_per_second
    print(f'{len(train_paths)} train files ({train.n_events:,} events, {train.seconds / 3600:.1f}h), '
          f'{len(val_paths)} val files ({val.n_events:,} events), loaded in {time.perf_counter() - start:.1f}s')
    print(f'{rate:.1f} events/s; a {args.context}-event context spans ~{args.context / rate:.1f}s')
    print(f'vocab: {vocab.n_atom_tokens} atoms, {vocab.n_dt} dt bins, {vocab.n_amp} amp bins; '
          f'fixed-length codes: {vocab.naive_bits():.1f} bits/event = {vocab.naive_bits() * rate / 1000:.2f} kbps')
    print(f'quantization: {quantization_check(train_paths[0], vocab, dictionaries, bands, meta.n_atoms, args.context):.1f}dB '
          f'SNR against unquantized events')
    print(f'dictionaries {meta.dict_hash} ({meta.dict_path})')

    dt_values = jnp.asarray(vocab.dt_values().astype(np.float32))
    max_samples = int(60 * meta.samplerate)

    collection = LmdbCollection(path=args.collection)
    # names: no underscores, and none may be a prefix of another
    truth_audio, continued_audio, sampled_audio = loggers(
        ['truth', 'continued', 'sampled'],
        'audio/wav',
        lambda x: encode_audio(x, samplerate=meta.samplerate),
        collection)
    train_curve, val_curve = loggers(
        ['trainbits', 'valbits'],
        SupportedContentType.TimeSeries.value,
        lambda x: x,
        collection,
        NumpySerializer(),
        NumpyDeserializer())
    serve_conjure(
        [truth_audio, continued_audio, sampled_audio, train_curve, val_curve],
        port=args.port,
        n_workers=1,
        web_components_version='0.0.102')

    print(f'jax backend: {jax.default_backend()}, devices: {jax.devices()}')

    key = jax.random.key(args.seed)
    key, model_key = jax.random.split(key)
    model = Transformer(model_key, vocab, args.dim, args.n_layers, args.n_heads, tuple(args.time_periods))
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array)))
    print(f'{n_params / 1e6:.1f}M parameters')

    schedule = optax.warmup_cosine_decay_schedule(
        0., args.lr, args.warmup, max(args.max_steps, args.warmup + 1), end_value=args.lr / 10)
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(schedule, b1=0.9, b2=0.95, weight_decay=args.weight_decay,
                    mask=lambda m: jax.tree_util.tree_map(lambda x: x.ndim > 1, m)))
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    config = {
        'vocab': vocab._asdict(), 'meta': meta._asdict(), 'dim': args.dim, 'n_layers': args.n_layers,
        'n_heads': args.n_heads, 'time_periods': list(args.time_periods), 'context': args.context}
    start_step = 0
    if os.path.exists(args.checkpoint):
        model, opt_state, saved = load_checkpoint(args.checkpoint, (model, opt_state))
        start_step = saved.pop('step')
        if saved != json.loads(json.dumps(config)):
            parser.error(f'{args.checkpoint} was trained with different settings: {saved}')
        print(f'resumed {args.checkpoint} at step {start_step}')

    implementation = args.attention if args.attention == 'cudnn' else None
    remat = args.remat

    @eqx.filter_jit
    def train_step(model, opt_state, tokens):
        (loss, parts), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
            model, tokens, dt_values, implementation, remat)
        updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_array))
        return eqx.apply_updates(model, updates), opt_state, parts

    @eqx.filter_jit
    def eval_step(model, tokens):
        return loss_fn(model, tokens, dt_values, implementation, False)[1]

    rng = np.random.default_rng(args.seed + start_step)
    val_rng = np.random.default_rng(12345)
    val_crops = [val.crops(val_rng, args.batch_size, args.context) for _ in range(args.val_batches)]
    sample_crop = val.crops(val_rng, 1, args.context)
    fixed = train.crops(rng, args.batch_size, args.context) if args.overfit else None

    # the real crop that 'continued' continues; it doesn't change, so it's logged once
    truth_audio(max_norm(render(sample_crop[0], vocab, dictionaries, bands, max_samples)))

    train_history, val_history = [], []
    running = None
    step_ms = None

    for step in range(start_step, args.max_steps):
        tokens = fixed if args.overfit else train.crops(rng, args.batch_size, args.context)
        start = time.perf_counter()
        model, opt_state, parts = train_step(model, opt_state, jnp.asarray(tokens))
        parts = np.asarray(parts)
        elapsed = (time.perf_counter() - start) * 1000
        step_ms = elapsed if step_ms is None or step == start_step + 1 else 0.95 * step_ms + 0.05 * elapsed
        running = parts if running is None else 0.98 * running + 0.02 * parts

        if step % args.log_every == 0:
            train_history.append(parts.sum())
            train_curve(np.array(train_history, dtype=np.float32))
            print(f'{step} {running.sum():.3f} bits/event ({running.sum() * rate / 1000:.2f} kbps)  '
                  f'atom {running[0]:.3f}  dt {running[1]:.3f}  amp {running[2]:.3f}  {step_ms:.0f}ms')

        if step % args.val_every_steps == 0 and not args.overfit:
            v = np.mean([np.asarray(eval_step(model, jnp.asarray(c))) for c in val_crops], axis=0)
            val_history.append(v.sum())
            val_curve(np.array(val_history, dtype=np.float32))
            print(f'    val {v.sum():.3f} bits/event ({v.sum() * rate / 1000:.2f} kbps)  '
                  f'atom {v[0]:.3f}  dt {v[1]:.3f}  amp {v[2]:.3f}')

        # samples on the first step (resumed or not), too, so that every logger has a value from the start
        if step % args.sample_every == 0 or step == start_step:
            start = time.perf_counter()
            key, k1, k2 = jax.random.split(key, 3)
            prompt = jnp.asarray(sample_crop)
            continued = np.asarray(generate(model, k1, prompt, args.context // 2, dt_values, args.temperature))[0]
            sampled = np.asarray(generate(model, k2, prompt, 0, dt_values, args.temperature))[0]
            continued_audio(max_norm(render(continued, vocab, dictionaries, bands, max_samples)))
            sampled_audio(max_norm(render(sampled, vocab, dictionaries, bands, max_samples)))
            span = np.cumsum(vocab.dt_values()[sampled[:, 1]])[-1] / meta.samplerate
            print(f'    sampled in {time.perf_counter() - start:.1f}s; the unconditional sample spans {span:.1f}s')

        if step % args.save_every == 0 and step > start_step:
            save_checkpoint(args.checkpoint, model, opt_state, step, config)

    save_checkpoint(args.checkpoint, model, opt_state, args.max_steps, config)


if __name__ == '__main__':
    main()
