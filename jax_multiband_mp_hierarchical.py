"""
Multiband matching pursuit with *tree-structured* dictionaries, in jax.

Identical to `jax_multiband_mp.py` (same bands, same randomized,
frequency-domain coarse search, same exact refinement of the winner), except
that each band's dictionary is a tree of depth `D` with branching factor `K`,
rather than a flat set of atoms:

    level 0:      K atoms                 (children of an implicit root)
    level 1:      K ** 2 atoms            (K children for each level-0 atom)
    ...
    level D - 1:  K ** D atoms            (the leaves)

Every node of the tree is a unit-norm atom of the band's atom size.  Node `i`
at level `d` has children `i * K + c`, `c` in `[0, K)`, at level `d + 1`.

Each matching pursuit step:

    1. chooses the step's bins once (see --coeff-sampling),
    2. runs the coarse search over the K atoms of level 0, and picks the best,
    3. runs the coarse search over *that atom's* K children, picks the best,
       and so on, down to a leaf,
    4. computes the leaf's exact, full-resolution correlation, to choose its
       position and amplitude, and removes it from the residual.

Only leaves are ever removed from the residual (or stored: an event is a leaf
index, a position and an amplitude), so the dictionary has `K ** D` atoms,
but the search only costs `D * K` atoms' worth of coarse search, rather than
`K ** D`.  Internal nodes are routers.

Dictionary learning updates every node on the path to the chosen leaf: each
event's segment (the residual where the leaf was removed, with the leaf added
back) is added to the leaf, weighted by the event's amplitude (exactly as in
the flat version), and to every ancestor, weighted by that ancestor's own
coefficient, `<segment, ancestor>`.  Each internal node thus becomes
the (coefficient-weighted) centroid of everything routed through it, as in
hierarchical k-means / tree-structured VQ, and every leaf's update also moves
all of its ancestors.

Memory: every node's spectrum, at the band's size, is precomputed for each
batch (as the flat version does), so it's `~K ** D * (size / 2 + 1)` complex
values per band; this, not the search, is what limits the tree's size.
"""
import argparse
import itertools
import os
import time
from functools import partial
from typing import List, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from conjure import LmdbCollection, SupportedContentType, NumpySerializer, NumpyDeserializer, loggers, serve_conjure
from conjure.logger import encode_audio

from hyper_rnn import batch_stream, fft_frequency_decompose, max_norm
from jax_multiband_mp import (
    COEFF_SCHEDULES,
    Band,
    atom_audition,
    band_limit,
    choose_bins,
    event_bits,
    event_map,
    fft_frequency_recompose,
    make_bands,
    shift_phasor,
    snr_db,
    unit_norm,
)

# a tree is a tuple of levels, level `d` being a (K ** (d + 1), atom_size) array
Tree = Tuple[jnp.ndarray, ...]


def tree_shape(tree: Sequence) -> Tuple[int, int]:
    """(branching, depth)"""
    return tree[0].shape[0], len(tree)


def init_tree(key, branching: int, depth: int, band: Band) -> Tree:
    keys = jax.random.split(key, depth)
    return tuple(
        unit_norm(band_limit(
            jax.random.uniform(k, (branching ** (d + 1), band.atom_size), minval=-1, maxval=1), band))
        for d, k in enumerate(keys))


# ---------------------------------------------------------------------------
# tree-structured, randomized, frequency-domain matching pursuit

def coarse_feature_map(
        weighted_residual: jnp.ndarray,
        candidate_specs: jnp.ndarray,
        bins: jnp.ndarray,
        band: Band,
        selection: str) -> jnp.ndarray:
    """
    `jax_multiband_mp.coarse_feature_map`, for spectra already gathered at
    `bins` (and the residual already gathered and weighted), so that only
    the K candidates' coefficients are ever read.

    weighted_residual: (M,)
    candidate_specs:   (K, M)
    returns:           (K, n_positions), with invalid positions set to -1
    """
    k = band.n_positions
    products = weighted_residual[None, :] * jnp.conj(candidate_specs)
    folded = jnp.zeros((candidate_specs.shape[0], k), dtype=products.dtype).at[:, bins % k].add(products)
    fm = jnp.fft.ifft(folded, axis=-1)
    fm = jnp.abs(fm) if selection == 'envelope' else jnp.abs(fm.real)
    valid = jnp.arange(k) * band.stride < band.n_valid
    return jnp.where(valid[None, :], fm, -1.)


def descend(residual_spec: jnp.ndarray, level_specs: Sequence[jnp.ndarray], bins: jnp.ndarray,
            band: Band, selection: str) -> jnp.ndarray:
    """Greedy root-to-leaf search; returns the leaf's index"""
    branching = level_specs[0].shape[0]
    w = jnp.where((bins == 0) | (bins == band.size // 2), 1., 2.)
    r = residual_spec[bins] * w

    node = jnp.zeros((), dtype=jnp.int32)
    for specs in level_specs:
        children = node * branching + jnp.arange(branching, dtype=jnp.int32)
        fm = coarse_feature_map(r, specs[children[:, None], bins[None, :]], bins, band, selection)
        node = children[jnp.argmax(jnp.max(fm, axis=-1))]
    return node


def encode_one(
        x: jnp.ndarray,
        level_specs: Sequence[jnp.ndarray],
        key,
        band: Band,
        n_steps: int,
        sampling: str,
        selection: str):
    """
    Matching pursuit for a single band of a single example.

    x:           (size,)
    level_specs: per level, (K ** (d + 1), size // 2 + 1), rffts of the zero-padded, unit-norm atoms
    returns:     the residual (size,), and events (leaf index, position, amplitude), each (n_steps,)
    """
    valid = jnp.arange(band.size) < band.n_valid

    def step(residual_spec, step_key):
        bins = choose_bins(step_key, residual_spec, band, sampling)
        leaf = descend(residual_spec, level_specs, bins, band, selection)

        atom_spec = level_specs[-1][leaf]
        corr = jnp.fft.irfft(residual_spec * jnp.conj(atom_spec), n=band.size)
        position = jnp.argmax(jnp.where(valid, jnp.abs(corr), -1.))
        amp = corr[position]

        residual_spec = residual_spec - amp * atom_spec * shift_phasor(band, position)
        return residual_spec, (leaf, position, amp)

    residual_spec, events = jax.lax.scan(step, jnp.fft.rfft(x), jax.random.split(key, n_steps))
    return jnp.fft.irfft(residual_spec, n=band.size), events


@partial(jax.jit, static_argnames=('band', 'n_steps', 'sampling', 'selection'))
def encode_band(tree: Tree, x: jnp.ndarray, key, band: Band, n_steps: int, sampling: str, selection: str):
    """
    tree: per level, (K ** (d + 1), atom_size)
    x:    (batch, size)
    """
    level_specs = tuple(jnp.fft.rfft(atoms, n=band.size, axis=-1) for atoms in tree)
    keys = jax.random.split(key, x.shape[0])
    return jax.vmap(encode_one, in_axes=(0, None, 0, None, None, None, None))(
        x, level_specs, keys, band, n_steps, sampling, selection)


@partial(jax.jit, static_argnames=('band',))
def update_tree(
        tree: Tree,
        residual: jnp.ndarray,
        events: Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray],
        band: Band,
        lr: float):
    """
    `jax_multiband_mp.update_dictionary`, applied to every level: each
    event's segment updates the leaf and every one of its ancestors, each
    weighted by its own coefficient, `<segment, node>`.

    residual: (batch, size)
    events:   (leaf index, position, amplitude), each (batch, n_steps)
    returns:  the new tree, and per level, the number of events routed through each node
    """
    branching, depth = tree_shape(tree)
    leaf, position, amp = (e.reshape(-1) for e in events)
    batch_index = jnp.repeat(jnp.arange(residual.shape[0]), events[0].shape[1])

    segments = jax.vmap(
        lambda b, p: jax.lax.dynamic_slice(residual[b], (p,), (band.atom_size,)))(batch_index, position)
    segments = segments + amp[:, None] * tree[-1][leaf]

    # events that removed nothing don't count (see `update_dictionary`)
    removed = jnp.abs(amp) > 1e-8

    new_tree, all_counts = [], []
    for d, atoms in enumerate(tree):
        n_nodes = atoms.shape[0]
        node = leaf // branching ** (depth - 1 - d)
        # leaves use the event's amplitude, exactly as the flat version does.
        # Ancestors weren't removed, so they use their projection onto the
        # segment (which, since segments are cut from the *final* residual,
        # also includes whatever later, overlapping events took away)
        coeff = amp if d == depth - 1 else jnp.einsum('ea,ea->e', segments, atoms[node])
        coeff = jnp.where(removed, coeff, 0.)

        raw = jax.ops.segment_sum(coeff[:, None] * segments, node, num_segments=n_nodes)
        counts = jax.ops.segment_sum(removed.astype(amp.dtype), node, num_segments=n_nodes)
        # an internal node's coefficients can cancel; don't normalize noise
        ok = (counts > 0) & (jnp.linalg.norm(raw, axis=-1) > 1e-8)

        mixed = unit_norm((1 - lr) * atoms + lr * unit_norm(band_limit(raw, band)))
        new_tree.append(jnp.where(ok[:, None], mixed, atoms))
        all_counts.append(counts)

    return tuple(new_tree), tuple(all_counts)


# ---------------------------------------------------------------------------
# saving / loading

def save_trees(path: str, step: int, trees: List[Tree], bands: List[Band]):
    branching, depth = tree_shape(trees[0])
    np.savez(path, step=step, branching=branching, depth=depth, **{
        f'band_{b.size}_level_{d}': np.asarray(level)
        for b, tree in zip(bands, trees) for d, level in enumerate(tree)})


def load_trees(path: str, bands: List[Band], branching: int, depth: int) -> Tuple[List[Tree], int]:
    stored = np.load(path)
    if (int(stored['branching']), int(stored['depth'])) != (branching, depth):
        raise ValueError(f'{path} holds trees with --branching {int(stored["branching"])} '
                         f'--depth {int(stored["depth"])}')
    trees = []
    for band in bands:
        tree = []
        for d in range(depth):
            name = f'band_{band.size}_level_{d}'
            expected = (branching ** (d + 1), band.atom_size)
            if name not in stored or stored[name].shape != expected:
                raise ValueError(f'{path}:{name} is missing, or not {expected}.  Do --n-samples, '
                                 f'--min-band-size and --atom-size match the dictionaries?')
            tree.append(jnp.asarray(stored[name]))
        trees.append(tuple(tree))
    return trees, int(stored['step'])


# ---------------------------------------------------------------------------
# monitoring

def print_bands(bands: List[Band], branching: int, depth: int, n_samples: int, samplerate: int, amp_bits: int):
    n_leaves = branching ** depth
    n_nodes = sum(branching ** (d + 1) for d in range(depth))
    atom_seconds = bands[0].atom_size / bands[0].size * n_samples / samplerate
    print(f'{len(bands)} bands; trees with branching {branching}, depth {depth}: {n_leaves} leaves '
          f'({n_nodes} nodes) each, searching {branching * depth} atoms per step; '
          f'every atom {atom_seconds * 1000:.1f}ms long')
    print(f'{"band":>6} {"atom":>6} {"pass bins":>10} {"coeffs":>7} {"positions":>10} '
          f'{"tree cost":>10} {"flat cost":>10} {"specs MB":>9} {"bits/event":>11}')
    for b in bands:
        # rough multiply-adds per step: atom products + folded inverse FFTs
        per_atom = b.n_coeffs + b.n_positions * np.log2(b.n_positions)
        specs_mb = n_nodes * (b.size // 2 + 1) * 8 / 2 ** 20
        print(f'{b.size:>6} {b.atom_size:>6} {b.n_bins:>10} {b.n_coeffs:>7} {b.n_positions:>10} '
              f'{branching * depth * per_atom:>10.3g} {n_leaves * per_atom:>10.3g} {specs_mb:>9.0f} '
              f'{event_bits(b, n_leaves, amp_bits):>11}')


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=['train', 'overfit'], default='train')
    parser.add_argument('--batch-size', type=int, default=4, help='ignored in overfit mode')
    parser.add_argument('--n-samples', type=int, default=2 ** 17)
    parser.add_argument('--samplerate', type=int, default=22050)
    parser.add_argument('--min-band-size', type=int, default=2048,
                        help='size of the lowest band, in samples; bands double up to --n-samples')
    parser.add_argument('--atom-size', type=int, default=64,
                        help='atom length in the lowest band, in samples.  It doubles with each band, '
                             'so every atom spans the same duration')
    parser.add_argument('--branching', type=int, default=32, help='children per node (K)')
    parser.add_argument('--depth', type=int, default=2,
                        help='levels per tree (D); each band has K ** D leaf atoms')
    parser.add_argument('--n-steps', type=int, default=128, help='matching pursuit steps per band')
    parser.add_argument('--coeff-schedule', choices=list(COEFF_SCHEDULES), default='constant')
    parser.add_argument('--coeff-base', type=int, default=None,
                        help="coefficients in the lowest band; defaults to all of the lowest band's bins")
    parser.add_argument('--coeff-growth', type=float, default=2.)
    parser.add_argument('--coeff-sampling', choices=['uniform', 'magnitude', 'topk'], default='uniform')
    parser.add_argument('--n-positions', type=int, default=None,
                        help='positions on the coarse search grid (a power of two); defaults to --min-band-size')
    parser.add_argument('--selection', choices=['envelope', 'real'], default='envelope')
    parser.add_argument('--dict-lr', type=float, default=0.25,
                        help='blend of new into old atoms, for every node of the tree')
    parser.add_argument('--dict-path', type=str, default=None,
                        help='.npz file to load trees from (if it exists) and periodically save to')
    parser.add_argument('--save-every', type=int, default=100)
    parser.add_argument('--max-steps', type=int, default=None)
    parser.add_argument('--report-every', type=int, default=25,
                        help='print per-band SNR, timing and per-level node usage every this many steps')
    parser.add_argument('--amp-bits', type=int, default=32)
    parser.add_argument('--wav-bits', type=int, default=16)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--collection', type=str, default='jax_multiband_mp_hierarchical')
    parser.add_argument('--port', type=int, default=9996)
    args = parser.parse_args()

    def is_pow2(n):
        return n > 0 and (n & (n - 1)) == 0

    n_positions = args.n_positions or args.min_band_size
    for name, value in [('--n-samples', args.n_samples), ('--min-band-size', args.min_band_size),
                        ('--atom-size', args.atom_size), ('--n-positions', n_positions)]:
        if not is_pow2(value):
            parser.error(f'{name} must be a power of two')
    if args.min_band_size > args.n_samples:
        parser.error('--min-band-size must be <= --n-samples')
    if args.atom_size >= args.min_band_size:
        parser.error('--atom-size must be smaller than --min-band-size')
    if args.branching < 2 or args.depth < 1:
        parser.error('--branching must be >= 2 and --depth >= 1')
    if args.branching ** args.depth >= 2 ** 31:
        parser.error('too many leaves for int32 indices')

    coeff_base = args.coeff_base or (args.min_band_size // 2 + 1)
    bands = make_bands(
        args.n_samples, args.min_band_size, args.atom_size, n_positions,
        args.coeff_schedule, coeff_base, args.coeff_growth)
    print_bands(bands, args.branching, args.depth, args.n_samples, args.samplerate, args.amp_bits)

    n_leaves = args.branching ** args.depth
    bits_per_event = np.array([event_bits(b, n_leaves, args.amp_bits) for b in bands])
    seconds = args.n_samples / args.samplerate
    wav_bits = args.n_samples * args.wav_bits
    print(f'wav: {wav_bits / seconds / 1000:.1f} kbps ({args.wav_bits}-bit mono at {args.samplerate}Hz)')

    collection = LmdbCollection(path=args.collection)

    orig_audio, recon_audio, residual_audio, atoms_audio = loggers(
        ['orig', 'recon', 'residual', 'atoms'],
        'audio/wav',
        lambda x: encode_audio(x, samplerate=args.samplerate),
        collection)

    events_logger, = loggers(
        ['events'],
        SupportedContentType.Spectrogram.value,
        lambda x: x,
        collection,
        NumpySerializer(),
        NumpyDeserializer())

    serve_conjure(
        [orig_audio, recon_audio, residual_audio, atoms_audio, events_logger],
        port=args.port,
        n_workers=1,
        web_components_version='0.0.102')

    key = jax.random.key(args.seed)
    key, *tree_keys = jax.random.split(key, len(bands) + 1)
    trees = [init_tree(k, args.branching, args.depth, band) for k, band in zip(tree_keys, bands)]

    start_step = 0
    if args.dict_path and os.path.exists(args.dict_path):
        trees, start_step = load_trees(args.dict_path, bands, args.branching, args.depth)
        print(f'loaded trees from {args.dict_path}, trained for {start_step} steps')

    def save(step):
        if args.dict_path:
            save_trees(args.dict_path, step, trees, bands)

    decompose = jax.jit(jax.vmap(lambda x: fft_frequency_decompose(x, args.min_band_size)))
    recompose = jax.jit(lambda bs: fft_frequency_recompose(bs, args.n_samples))

    print(f'jax backend: {jax.default_backend()}, devices: {jax.devices()}')

    stream = batch_stream(args.mode, args.batch_size, args.n_samples, args.samplerate)
    band_ms = np.zeros(len(bands))

    for i, batch in zip(itertools.count(start_step), stream):
        if args.max_steps is not None and i >= args.max_steps:
            save(i)
            print(f'reached --max-steps {args.max_steps}; saved to {args.dict_path}')
            break

        band_signals = decompose(batch)

        recon_bands, residual_bands, all_events, leaf_counts = [], [], [], []
        snrs, used = [], []

        for k, (band, x) in enumerate(zip(bands, band_signals)):
            key, step_key = jax.random.split(key)

            start = time.perf_counter()
            residual, events = encode_band(
                trees[k], x, step_key, band, args.n_steps, args.coeff_sampling, args.selection)
            residual.block_until_ready()
            elapsed = (time.perf_counter() - start) * 1000
            # skip the first step, which includes compilation
            band_ms[k] = elapsed if i == start_step + 1 else (0.9 * band_ms[k] + 0.1 * elapsed)

            trees[k], counts = update_tree(trees[k], residual, events, band, args.dict_lr)

            recon_bands.append(x - residual)
            residual_bands.append(residual)
            all_events.append(events)
            leaf_counts.append(counts[-1])
            snrs.append(snr_db(np.asarray(x), np.asarray(residual)))
            used.append([int((c > 0).sum()) for c in counts])

        recon = recompose(recon_bands)
        residual = recompose(residual_bands)

        orig_audio(max_norm(np.asarray(batch[0])))
        recon_audio(max_norm(np.asarray(recon[0])))
        residual_audio(max_norm(np.asarray(residual[0])))
        events_logger(event_map(all_events, bands, n_frames=256))
        atoms_audio(atom_audition(
            [t[-1] for t in trees], leaf_counts, bands, args.n_samples, args.samplerate))

        total_snr = snr_db(np.asarray(batch), np.asarray(batch - recon))

        n_events = np.array([(np.abs(np.asarray(amp)) > 0).sum(axis=-1).mean() for _, _, amp in all_events])
        encoded_bits = float((n_events * bits_per_event).sum())
        ratio = wav_bits / encoded_bits

        print(f'{i} snr {total_snr:.2f}dB  '
              f'compression {ratio:.1f}x ({encoded_bits / seconds / 1000:.1f} kbps, '
              f'{int(n_events.sum())} events)  search {band_ms.sum():.1f}ms')

        if i > 0 and i % args.report_every == 0:
            levels = ' '.join(f'{"L" + str(d):>6}' for d in range(args.depth))
            print(f'    {"band":>6} {"snr dB":>7} {"ms":>7} {"kbps":>7}  nodes used per level: {levels}')
            for band, s, ms, u, n, b in zip(bands, snrs, band_ms, used, n_events, bits_per_event):
                per_level = ' '.join(f'{c:>6}' for c in u)
                print(f'    {band.size:>6} {s:>7.2f} {ms:>7.2f} {n * b / seconds / 1000:>7.2f}  '
                      f'{"":>21}{per_level}')

        if i > start_step and i % args.save_every == 0:
            save(i)


if __name__ == '__main__':
    main()
