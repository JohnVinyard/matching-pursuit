"""
Publishing `jax_multiband_mp` dictionaries and encodings in the cochlea codec
(`.sprs`, see ~/workspace/cochlea/codec/SPEC.md).

**Dictionaries as audio sprites.** Each band's atoms are resampled from the
band's samplerate to `SPRITE_RATE`, and laid end to end, one atom per
`slot` (the atom plus a short silent guard), in one WAV per band. Every atom
spans the same duration, so every slot, in every band, is the same length.
Each atom is peak-normalized in its sprite (so 16-bit PCM loses nothing
that matters), and its scale goes into the gain of the events that play it.
A `manifest.json` records the layout and scales.

**Encodings as documents.** Every event becomes a `sampler` that plays its
atom's slot from its band's sprite, at the event's time, with gain
`amplitude * scale`. Each band is its own `sequencer` (so viewers can solo
it), under one root sequencer.

Sprites and documents are immutable: they're keyed by a hash of the
dictionaries, so new dictionaries get new URLs, as the annotation API's
formats require.
"""
import io
import os
import json
from typing import List, Sequence, Tuple

import numpy as np
import soundfile as sf

from jax_multiband_mp import Band, dictionary_hash


def fft_resample(x: np.ndarray, desired_size: int, is_lowest_band: bool) -> np.ndarray:
    """`jax_multiband_mp.fft_resample`, in float64 numpy (jax's GPU FFTs are imprecise at these sizes)"""
    coeffs = np.fft.rfft(np.asarray(x, dtype=np.float64), axis=-1, norm='ortho')
    n_coeffs = coeffs.shape[-1]
    new = np.zeros(x.shape[:-1] + (desired_size // 2 + 1,), dtype=np.complex128)
    lo = 0 if is_lowest_band else n_coeffs // 2
    new[..., lo:n_coeffs] = coeffs[..., lo:n_coeffs]
    return np.fft.irfft(new, n=desired_size, axis=-1, norm='ortho')

SPRITE_RATE = 44100
GUARD_SECONDS = 0.002
# atoms are zero padded by this fraction of their length, on each side,
# before resampling.  Resampling an atom on its own treats it as periodic,
# which loses the interpolation's tails past its edges; on a MusicNet
# excerpt, sprites lose 0.39dB (vs decoding at band rate) without padding,
# and 0.13dB with 1/8
PAD_FRACTION = 1 / 8
CODEC_VERSION = '0.2'
MIME_TYPE = 'audio/vnd.cochlea.sprs+json'


def band_rate(band: Band, n_samples: int, samplerate: int) -> float:
    return samplerate * band.size / n_samples


def sprite_atoms(atoms: np.ndarray, band: Band, n_samples: int, samplerate: int) -> Tuple[np.ndarray, int]:
    """
    The band's (padded) atoms at `SPRITE_RATE`, scaled so that overlap-adding
    them gives the same (continuous) signal as `file_recompose` does at
    `samplerate`: `fft_resample` (ortho) scales by `sqrt(n / m)`, so its
    output is multiplied back up by `sqrt(SPRITE_RATE / samplerate)`.

    returns the atoms, and how many frames of padding precede each one
    """
    factor = SPRITE_RATE * n_samples / (samplerate * band.size)
    assert abs(factor - round(factor)) < 1e-9, 'atoms must land on whole samples at SPRITE_RATE'
    factor = int(round(factor))
    pad = int(band.atom_size * PAD_FRACTION)
    padded = np.pad(np.asarray(atoms, dtype=np.float64), ((0, 0), (pad, pad)))
    up = fft_resample(padded, padded.shape[-1] * factor, band.index == 0)
    return up * np.sqrt(SPRITE_RATE / samplerate), pad * factor


def build_sprites(dictionaries: Sequence[np.ndarray], bands: List[Band], n_samples: int, samplerate: int):
    """returns ({band name: WAV bytes}, manifest)"""
    atom_frames, pre_frames = None, None
    guard = int(round(GUARD_SECONDS * SPRITE_RATE))
    wavs, manifest_bands = {}, []

    for band, atoms in zip(bands, dictionaries):
        up, pre = sprite_atoms(atoms, band, n_samples, samplerate)
        atom_frames, pre_frames = atom_frames or up.shape[-1], pre_frames or pre
        assert (up.shape[-1], pre) == (atom_frames, pre_frames), 'every band should have the same slot layout'
        peaks = np.abs(up).max(axis=-1)
        # dead (all-zero) atoms keep a scale of 0, and are never played
        scales = np.where(peaks > 0, peaks, 0.)
        normed = up / np.where(peaks > 0, peaks, 1.)[:, None]

        slots = np.zeros((len(atoms), atom_frames + guard))
        slots[:, :atom_frames] = normed
        buf = io.BytesIO()
        sf.write(buf, slots.reshape(-1).astype(np.float32), SPRITE_RATE, subtype='PCM_16', format='WAV')
        name = f'band-{band.size}'
        wavs[name] = buf.getvalue()

        rate = band_rate(band, n_samples, samplerate)
        manifest_bands.append({
            'name': name,
            'file': f'{name}.wav',
            'band_size': band.size,
            'band_samplerate': rate,
            'atom_size': band.atom_size,
            'passband_hz': [0. if band.index == 0 else rate / 4, rate / 2],
            'n_atoms': len(atoms),
            'scales': [float(f'{s:.9g}') for s in scales],
        })

    manifest = {
        'format': 'jax-multiband-mp-sprites',
        'version': 1,
        'samplerate': SPRITE_RATE,
        'atom_frames': atom_frames,
        # padding before each atom: an event at time t plays its slot from t - pre_frames
        'pre_frames': pre_frames,
        'slot_frames': atom_frames + guard,
        'atom_seconds': atom_frames / SPRITE_RATE,
        'encoder_samplerate': samplerate,
        'encoder_n_samples': n_samples,
        'bands': manifest_bands,
    }
    return wavs, manifest


def _num(x: float, digits: int) -> float:
    return float(f'{x:.{digits}g}')


def build_document(encoded, bands: List[Band], manifest: dict, sprite_urls: dict, meta: dict) -> dict:
    """
    encoded:     an encoding written by `jax_multiband_mp --mode encode` (or `encode_files`)
    sprite_urls: {band name: URL of its sprite}
    """
    n_samples, samplerate = manifest['encoder_n_samples'], manifest['encoder_samplerate']
    slot_frames, atom_frames, pre_frames = manifest['slot_frames'], manifest['atom_frames'], manifest['pre_frames']
    seconds = lambda frames: _num(frames / SPRITE_RATE, 12)
    defs, band_nodes = {}, []

    for band, mb in zip(bands, manifest['bands']):
        assert mb['band_size'] == band.size
        name = mb['name']
        defs[name] = sprite_urls[name]
        scales = np.asarray(mb['scales'])
        atom_index = np.asarray(encoded[f'band_{band.size}_atom']).astype(np.int64)
        position = np.asarray(encoded[f'band_{band.size}_position']).astype(np.int64)
        gain = np.asarray(encoded[f'band_{band.size}_amp']).astype(np.float64) * scales[atom_index]

        # positions are in band samples, which land on whole frames at
        # SPRITE_RATE, so every time is an exact multiple of 1 / SPRITE_RATE
        factor = SPRITE_RATE * n_samples // (samplerate * band.size)
        frames = position * factor - pre_frames
        order = np.argsort(frames, kind='stable')
        events = []
        for i in order:
            if gain[i] == 0:
                continue
            # an event within `pre_frames` of the start skips that much of its padding
            skip = max(0, -int(frames[i]))
            events.append({
                'time_seconds': seconds(frames[i] + skip),
                'node': {
                    'type': 'sampler',
                    'url': {'$ref': f'#/defs/{name}'},
                    'start_seconds': seconds(atom_index[i] * slot_frames + skip),
                    'duration_seconds': seconds(atom_frames - skip),
                    'gain': _num(gain[i], 7),
                },
            })
        lo, hi = mb['passband_hz']
        band_nodes.append({
            'time_seconds': 0,
            'node': {'type': 'sequencer', 'label': f'band {band.size} ({lo:.0f}-{hi:.0f} Hz)', 'events': events},
        })

    return {
        'format': 'cochlea-codec',
        'version': CODEC_VERSION,
        'meta': meta,
        'defs': defs,
        'root': {'type': 'sequencer', 'label': 'multiband matching pursuit', 'events': band_nodes},
    }


def document_bytes(doc: dict) -> bytes:
    return json.dumps(doc, separators=(',', ':')).encode('utf-8')


def render_sprites(doc: dict, sprites: dict, rate: int = SPRITE_RATE) -> np.ndarray:
    """
    A reference renderer, for checking documents without the codec: overlap-adds every sampler.
    sprites: {band name: (samples, samplerate)}, which must be at `rate`
    """
    events = []
    for band in doc['root']['events']:
        events.extend(band['node']['events'])
    n = int(np.ceil(max(e['time_seconds'] + e['node']['duration_seconds'] for e in events) * rate)) + 1
    out = np.zeros(n)
    for e in events:
        node = e['node']
        samples, sr = sprites[node['url']['$ref'].split('/')[-1]]
        assert sr == rate
        t = int(round(e['time_seconds'] * rate))
        s = int(round(node['start_seconds'] * rate))
        d = int(round(node['duration_seconds'] * rate))
        out[t:t + d] += node['gain'] * samples[s:s + d]
    return out


# ---------------------------------------------------------------------------
# publishing: sprites to S3 (a public conjure collection), documents to S3,
# and documents as formats of their sounds in the cochlea annotation API

DEFAULT_BUCKET = 'matching-pursuit-sprs'
DEFAULT_KEY_FILE = '~/workspace/cochlea/.data/bots/matching-pursuit.key'
DEFAULT_CLIENT_PATH = '~/workspace/cochlea/clients/python'
MUSICNET_BASE_URL = 'https://music-net.s3.us-east-1.amazonaws.com'
# keys are content addressed, so objects never change
IMMUTABLE = 'public, max-age=31536000, immutable'


def bands_for(stored) -> List[Band]:
    """The band layout of stored dictionaries (only sizes matter here, not search settings)"""
    from jax_multiband_mp import make_bands
    sizes = sorted(int(k.split('_')[1]) for k in stored.files if k.startswith('band_'))
    atom_size = stored[f'band_{sizes[0]}'].shape[-1]
    bands = make_bands(sizes[-1], sizes[0], atom_size, sizes[0], 'constant', sizes[0] // 2 + 1, 2.)
    assert [b.size for b in bands] == sizes, f'unexpected bands {sizes}'
    for b in bands:
        assert stored[f'band_{b.size}'].shape[-1] == b.atom_size, f'band_{b.size} has the wrong atom size'
    return bands


class Store:
    def __init__(self, bucket: str):
        from conjure import S3Collection
        self.collection = S3Collection(bucket, is_public=True, cors_enabled=True)

    def __contains__(self, key: str) -> bool:
        return key in self.collection

    def __getitem__(self, key: str) -> bytes:
        return self.collection[key]

    def url(self, key: str) -> str:
        return self.collection.public_uri(key).geturl()

    def put(self, key: str, body: bytes, content_type: str, content_encoding: str = None) -> str:
        extra = {'ContentEncoding': content_encoding} if content_encoding else {}
        self.collection.client.put_object(
            Bucket=self.collection.bucket, Key=key, Body=body, ContentType=content_type,
            ACL=self.collection.acl, CacheControl=IMMUTABLE, **extra)
        return self.url(key)


def manifest_key(dict_hash: str) -> str:
    return f'dictionaries/{dict_hash}/manifest.json'


def publish_dictionary(args):
    stored = np.load(args.dict_path)
    bands = bands_for(stored)
    dictionaries = [stored[f'band_{b.size}'] for b in bands]
    dict_hash = dictionary_hash(dictionaries)
    store = Store(args.bucket)
    key = manifest_key(dict_hash)

    if key in store and not args.dry_run:
        print(f'dictionaries {dict_hash} are already published: {store.url(key)}')
        return

    wavs, manifest = build_sprites(dictionaries, bands, bands[-1].size, args.samplerate)
    prefix = f'dictionaries/{dict_hash}/'
    manifest['dictionary_hash'] = dict_hash
    manifest['trained_steps'] = int(stored['step']) if 'step' in stored else None
    manifest['dictionaries_npz'] = store.url(prefix + 'dictionaries.npz')
    for mb in manifest['bands']:
        mb['url'] = store.url(prefix + mb['file'])
    body = json.dumps(manifest, indent=1).encode('utf-8')

    print(f'dictionaries {dict_hash}: {len(bands)} sprites, {sum(map(len, wavs.values())) / 1e6:.1f}MB')
    if args.dry_run:
        os.makedirs(args.write_dir, exist_ok=True)
        for name, wav in wavs.items():
            open(os.path.join(args.write_dir, f'{name}.wav'), 'wb').write(wav)
        open(os.path.join(args.write_dir, 'manifest.json'), 'wb').write(body)
        print(f'dry run: wrote them to {args.write_dir}')
        return

    for name, wav in wavs.items():
        store.put(prefix + f'{name}.wav', wav, 'audio/wav')
    store.put(prefix + 'dictionaries.npz', open(args.dict_path, 'rb').read(), 'application/x-npz')
    # last, so a manifest means everything it lists is there
    print(f'published {store.put(key, body, "application/json")}')


def sound_index(client, base_url: str) -> dict:
    """{file id: sound}, for every sound whose audio is under `base_url`"""
    prefix = base_url.rstrip('/') + '/'
    return {s['audio_url'][len(prefix):]: s for s in client.feed_sounds(page_size=100)
            if s['audio_url'].startswith(prefix)}


def publish_encodings(args):
    import glob
    import gzip
    import hashlib
    import sys
    from jax_multiband_mp import event_bits, window_band

    sys.path.insert(0, os.path.expanduser(args.client_path))
    from cochlea_client import CochleaClient

    api_key = os.environ.get('COCHLEA_API_KEY') or open(os.path.expanduser(args.api_key_file)).read().strip()
    client = CochleaClient(args.api_url, api_key)
    me = client.me()
    store = Store(args.bucket)

    paths = sorted(glob.glob(os.path.join(args.encoded_dir, '**', '*.npz'), recursive=True))
    if args.limit:
        paths = paths[:args.limit]
    sounds = sound_index(client, args.audio_base_url)
    print(f'{len(paths)} encodings, {len(sounds)} sounds under {args.audio_base_url}; '
          f'publishing as {me["user_name"]}')

    manifests = {}
    counts = dict(added=0, existing=0, skipped=0)
    for i, path in enumerate(paths):
        encoded = np.load(path)
        stem = os.path.splitext(os.path.basename(path))[0]
        sound = sounds.get(stem)
        if sound is None:
            print(f'    {stem}: no sound with audio_url {args.audio_base_url}/{stem}; skipped')
            counts['skipped'] += 1
            continue

        dict_hash = str(encoded['dict_hash'])
        if dict_hash not in manifests:
            if manifest_key(dict_hash) not in store:
                raise ValueError(f'{path} was encoded with dictionaries {dict_hash}, which aren\'t '
                                 f'published; run publish-dictionary on them first')
            manifests[dict_hash] = json.loads(store[manifest_key(dict_hash)])
        manifest = manifests[dict_hash]

        stored_bands = [mb['band_size'] for mb in manifest['bands']]
        from jax_multiband_mp import make_bands
        bands = make_bands(int(encoded['n_samples']), int(encoded['min_band_size']), int(encoded['atom_size']),
                           int(encoded['min_band_size']), 'constant', 1, 2.)
        assert [b.size for b in bands] == stored_bands

        seconds = int(encoded['length']) / int(encoded['samplerate'])
        energy = sum(float(encoded[f'band_{b.size}_energy']) for b in bands)
        residual = sum(float(encoded[f'band_{b.size}_residual_energy']) for b in bands)
        n_events = sum(len(encoded[f'band_{b.size}_amp']) for b in bands)
        bits = sum(len(encoded[f'band_{b.size}_amp']) * event_bits(window_band(b), int(encoded['n_atoms']), 32)
                   for b in bands)
        stats = {
            'encoder': 'jax_multiband_mp',
            'dictionary': store.url(manifest_key(dict_hash)),
            'dictionary_hash': dict_hash,
            'events': n_events,
            'events_per_window': int(encoded['n_steps']),
            # of the band signals, before resampling to sprites
            'snr_db': round(10 * np.log10(energy / max(residual, 1e-12)), 3),
            # naive, fixed-length: atom index, position within the window, float32 amplitude
            'naive_bitrate': round(bits / seconds),
        }

        doc = build_document(
            encoded, bands, manifest, {mb['name']: mb['url'] for mb in manifest['bands']},
            meta={**stats, 'source': sound['audio_url'], 'sound': sound['id']})
        raw = document_bytes(doc)
        body = gzip.compress(raw, mtime=0)
        key = f'encodings/{stem}-{hashlib.sha256(raw).hexdigest()[:16]}.sprs'
        url = store.url(key)

        line = f'[{i + 1}/{len(paths)}] {stem} (sound {sound["id"]}, {seconds:.0f}s): {n_events} events, ' \
               f'{len(raw) / 1e6:.1f}MB ({len(body) / 1e6:.1f}MB gzipped), snr {stats["snr_db"]:.2f}dB'
        if any(f['url'] == url for f in sound['formats']):
            print(line + '; already added')
            counts['existing'] += 1
            continue

        if args.dry_run:
            os.makedirs(args.write_dir, exist_ok=True)
            open(os.path.join(args.write_dir, f'{stem}.sprs'), 'wb').write(raw)
            print(line + f'; dry run, wrote {args.write_dir}/{stem}.sprs')
            continue

        if key not in store:
            store.put(key, body, MIME_TYPE, content_encoding='gzip')
        client.add_format(sound['id'], url, MIME_TYPE, {
            'version': CODEC_VERSION,
            'size_bytes': len(body),
            'uncompressed_size_bytes': len(raw),
            **stats,
        })
        counts['added'] += 1
        print(line + f'; added {url}')

    print(f'added {counts["added"]}, already there {counts["existing"]}, skipped {counts["skipped"]}')


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    def common(p):
        p.add_argument('--bucket', default=DEFAULT_BUCKET, help='S3 bucket (a public conjure collection)')
        p.add_argument('--dry-run', action='store_true',
                       help='build everything, write it to --write-dir, and upload / register nothing')
        p.add_argument('--write-dir', default='sprs-dry-run')

    p = sub.add_parser('publish-dictionary', help='upload dictionaries as audio sprites, with a manifest')
    p.add_argument('--dict-path', required=True)
    p.add_argument('--samplerate', type=int, default=22050, help='the samplerate the dictionaries were trained at')
    common(p)

    p = sub.add_parser('publish-encodings',
                       help='upload encodings (from jax_multiband_mp --mode encode) as .sprs documents, '
                            'and add each as a format of its sound')
    p.add_argument('--encoded-dir', required=True)
    p.add_argument('--audio-base-url', default=MUSICNET_BASE_URL,
                   help="an encoding of <id>.wav belongs to the sound whose audio_url is <this>/<id>")
    p.add_argument('--api-url', default=os.environ.get('COCHLEA_API_URL', 'http://localhost:8080/v1'))
    p.add_argument('--api-key-file', default=DEFAULT_KEY_FILE, help='or set COCHLEA_API_KEY')
    p.add_argument('--client-path', default=DEFAULT_CLIENT_PATH, help='where the cochlea python client is')
    p.add_argument('--limit', type=int, default=None, help='only the first N encodings (by name)')
    common(p)

    args = parser.parse_args()
    {'publish-dictionary': publish_dictionary, 'publish-encodings': publish_encodings}[args.command](args)


if __name__ == '__main__':
    main()
