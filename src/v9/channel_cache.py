"""Prepare actual codecs once, before DataLoaders; reuse the unchanged V8 audio export."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

CODECS = {
    'mp3': ('libmp3lame', 'mp3', 16000, '64k'),
    'aac': ('aac', 'm4a', 16000, '32k'),
    'opus8': ('libopus', 'ogg', 8000, '12k'),
    'speex8': ('libspeex', 'ogg', 8000, '8k'),
}
DEV_CODECS = ('mp3', 'opus8', 'speex8')


def cache_recipe(train_manifest, dev_manifest, fraction=0.25, seed=1337):
    return {'revision': 1, 'fraction': fraction, 'seed': seed, 'codecs': CODECS,
            'dev_codecs': DEV_CODECS, 'dev_real': 200, 'dev_per_attack': 25,
            'train_sha256': hashlib.sha256(Path(train_manifest).read_bytes()).hexdigest(),
            'dev_sha256': hashlib.sha256(Path(dev_manifest).read_bytes()).hexdigest()}


def load_prepared_cache(directory, train_manifest, dev_manifest, working_directory):
    """Validate an uploaded cache and write manifests using the current mounts."""
    directory = Path(directory).resolve()
    recipe = cache_recipe(train_manifest, dev_manifest)
    fingerprint = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:16]
    root = directory if (directory/'ready.json').is_file() else directory/fingerprint
    if not (root/'ready.json').is_file():
        raise FileNotFoundError(f'No completed V9 codec cache at {root}')
    if json.loads((root/'ready.json').read_text()) != json.loads(json.dumps(recipe)):
        raise ValueError('Prepared codec cache does not match the V9 recipe and source manifests')
    originals = {}
    for manifest in (train_manifest, dev_manifest):
        frame = pd.read_csv(manifest, keep_default_na=False)
        for value in frame.path:
            source = cache_source(value, manifest)
            originals[source.name] = str(source)

    def mounted_path(value):
        if not value:
            return ''
        path = Path(value)
        # Accept both portable manifests and caches made by the old local runner.
        if path.parent.name in {'train_audio', 'dev_audio'}:
            mounted = root/path.parent.name/path.name
        else:
            if path.name not in originals:
                raise ValueError(f'Unknown original audio in prepared cache: {value}')
            mounted = Path(originals[path.name])
        if not mounted.is_file():
            raise FileNotFoundError(f'Prepared cache audio is not mounted: {mounted}')
        return str(mounted)

    destination = Path(working_directory).resolve()/f'{fingerprint}_mounted'
    destination.mkdir(parents=True, exist_ok=True)
    names = ['train_manifest.csv', 'dev_manifest.csv',
             *[f'dev_{codec}_manifest.csv' for codec in DEV_CODECS]]
    outputs = []
    for name in names:
        frame = pd.read_csv(root/name, keep_default_na=False)
        for column in ('path', 'codec_variant'):
            if column in frame:
                frame[column] = frame[column].map(mounted_path)
        output = destination/name
        frame.to_csv(output, index=False)
        outputs.append(str(output))
    print(f'Reusing uploaded channel cache; no FFmpeg needed: {root}', flush=True)
    return outputs[0], outputs[1], outputs[2:]


def cache_source(value, manifest):
    p = Path(str(value))
    if p.is_absolute():
        return p
    parent = Path(manifest).resolve().parent
    if parent.name == 'manifests' and p.parts[0] == 'audio':
        return parent.parent / p
    for candidate in (p, parent / p, parent.parent / p):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(value)


def convert_cached(source, destination, codec):
    if destination.is_file():
        return
    encoder, ext, rate, bitrate = CODECS[codec]
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoded = destination.with_suffix('.encoded.' + ext)
    partial = destination.with_suffix('.partial.flac')
    base = [os.environ.get('V9_FFMPEG', 'ffmpeg'), '-nostdin', '-hide_banner', '-loglevel', 'error', '-y', '-threads', '1']
    try:
        subprocess.run(base + ['-i', str(source), '-ac', '1', '-ar', str(rate),
                              '-c:a', encoder, '-b:a', bitrate, str(encoded)],
                       check=True, capture_output=True, timeout=120)
        subprocess.run(base + ['-i', str(encoded), '-ac', '1', '-ar', '16000',
                              '-c:a', 'flac', str(partial)],
                       check=True, capture_output=True, timeout=120)
        partial.replace(destination)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f'Codec {codec} failed for {source}: '
                           f'{exc.stderr.decode(errors="replace")[-1000:]}') from exc
    finally:
        encoded.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)


def prepare_channel_cache(train_manifest, dev_manifest, directory, fraction=0.25, seed=1337, workers=1):
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if not 0 <= fraction <= 1:
        raise ValueError('fraction must be between zero and one')
    if workers < 1:
        raise ValueError('workers must be positive')
    recipe = cache_recipe(train_manifest, dev_manifest, fraction, seed)
    fingerprint = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    # Separate caches for distinct recipes; interrupted preparation resumes file by file.
    root = root / fingerprint[:16]
    root.mkdir(exist_ok=True)
    train_out, dev_out = root/'train_manifest.csv', root/'dev_manifest.csv'
    channel_out = [root/f'dev_{codec}_manifest.csv' for codec in DEV_CODECS]
    stamp = root/'ready.json'
    if stamp.is_file() and all(p.is_file() for p in [train_out, dev_out, *channel_out]):
        print(f'Reusing completed channel cache: {root}', flush=True)
        return str(train_out), str(dev_out), [str(p) for p in channel_out]
    ffmpeg = os.environ.get('V9_FFMPEG', 'ffmpeg')
    if not shutil.which(ffmpeg):
        raise RuntimeError('ffmpeg is required for V9 codec preparation')
    encoders = subprocess.run([ffmpeg, '-hide_banner', '-encoders'],
                             capture_output=True, text=True, check=True).stdout
    missing = {v[0] for v in CODECS.values()} - set(encoders.split())
    if missing:
        raise RuntimeError(f'ffmpeg lacks required encoders: {missing}')
    train = pd.read_csv(train_manifest, keep_default_na=False)
    dev = pd.read_csv(dev_manifest, keep_default_na=False)
    if set(train.partition) != {'train'} or set(dev.partition) != {'dev'}:
        raise ValueError('Only train and dev manifests may enter the channel cache')
    for frame, manifest in ((train, train_manifest), (dev, dev_manifest)):
        frame['path'] = frame.path.map(lambda p: str(cache_source(p, manifest)))
    train['codec_variant'] = ''
    rng = np.random.default_rng(seed)
    groups = [train.index[train.label == 0].to_numpy()]
    groups += [train.index[(train.label == 1) & (train.attack_id == f'A{i:02d}')].to_numpy()
               for i in range(1, 9)]
    selected = []
    for group in groups:
        indices = rng.choice(group, round(len(group)*fraction), replace=False)
        for j, index in enumerate(indices):
            selected.append((int(index), list(CODECS)[j % len(CODECS)]))
    print(f'Preparing {len(selected):,} train codec variants once; no FFmpeg in training.', flush=True)
    def train_conversion(item):
        index, codec = item
        source = Path(train.at[index, 'path'])
        destination = root/'train_audio'/f'{source.stem}__{codec}.flac'
        convert_cached(source, destination, codec)
        return index, destination

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for position, (index, destination) in enumerate(executor.map(train_conversion, selected), 1):
            train.at[index, 'codec_variant'] = str(destination)
            if position == 1 or position % 250 == 0:
                print(f'  [codec train] {position:,}/{len(selected):,}', flush=True)
    # Fixed, class/attack-balanced dev subset. Same utterances under each channel;
    # these are validation views, never additional independent test examples.
    chosen = rng.choice(dev.index[dev.label == 0], min(200, int((dev.label == 0).sum())), replace=False).tolist()
    for i in range(9, 17):
        pool = dev.index[(dev.label == 1) & (dev.attack_id == f'A{i:02d}')]
        if not len(pool):
            raise ValueError(f'Dev lacks A{i:02d}')
        chosen += rng.choice(pool, min(25, len(pool)), replace=False).tolist()
    for codec, manifest_out in zip(DEV_CODECS, channel_out):
        view = dev.loc[chosen].copy().reset_index(drop=True)
        def dev_conversion(i):
            source = Path(view.at[i, 'path'])
            destination = root/'dev_audio'/f'{source.stem}__{codec}.flac'
            convert_cached(source, destination, codec)
            return i, destination

        with ThreadPoolExecutor(max_workers=workers) as executor:
            for i, destination in executor.map(dev_conversion, range(len(view))):
                view.at[i, 'path'] = str(destination)
                if (i+1) % 100 == 0:
                    print(f'  [codec dev {codec}] {i+1}/{len(view)}', flush=True)
        view['codec_id'] = codec
        view.to_csv(manifest_out, index=False)
    train.to_csv(train_out, index=False)
    dev.to_csv(dev_out, index=False)
    stamp.write_text(json.dumps(recipe, indent=2))
    print(f'Channel cache ready: {root}', flush=True)
    return str(train_out), str(dev_out), [str(p) for p in channel_out]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', required=True)
    parser.add_argument('--dev', required=True)
    parser.add_argument('--out', default='v9_channels')
    parser.add_argument('--workers', type=int, default=1,
                        help='parallel codec conversions (try 6 on a 10-core Mac)')
    args = parser.parse_args()
    prepare_channel_cache(args.train, args.dev, args.out, workers=args.workers)
