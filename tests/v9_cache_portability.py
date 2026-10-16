"""Real codec preparation, parallel determinism, and relocated-cache reuse."""
import os
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/v9'))
import channel_cache as cache


def main():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        corpus = root/'corpus'
        (corpus/'manifests').mkdir(parents=True)
        (corpus/'audio').mkdir()
        wave = .05*np.sin(np.arange(16000)*2*np.pi*220/16000)
        for split, attacks in [('train', range(1, 9)), ('dev', range(9, 17))]:
            rows = []
            for attack in [0, *attacks]:
                for j in range(16 if split == 'train' else 1):
                    name = f'{split}_{attack}_{j}.flac'
                    sf.write(corpus/'audio'/name, wave, 16000)
                    rows.append(dict(path=f'audio/{name}', label=int(attack > 0),
                                     attack_id=f'A{attack:02d}' if attack else '',
                                     partition=split, speaker_id=split, duration_sec=1))
            pd.DataFrame(rows).to_csv(corpus/'manifests'/f'{split}.csv', index=False)
        train, dev = [corpus/'manifests'/f'{split}.csv' for split in ('train', 'dev')]
        parallel = cache.prepare_channel_cache(train, dev, root/'parallel', workers=4)
        serial = cache.prepare_channel_cache(train, dev, root/'serial')
        first = pd.read_csv(parallel[0], keep_default_na=False)
        second = pd.read_csv(serial[0], keep_default_na=False)
        assert first.codec_variant.map(lambda p: Path(p).name if p else '').equals(
            second.codec_variant.map(lambda p: Path(p).name if p else ''))
        for value in first.codec_variant[first.codec_variant.ne('')]:
            original, rate = sf.read(value)
            reference, _ = sf.read(Path(serial[0]).parent/'train_audio'/Path(value).name)
            assert rate == 16000 and np.array_equal(original, reference)
        moved_corpus = root/'mounted_corpus'
        corpus.rename(moved_corpus)
        mounted = root/'mounted_cache'
        shutil.move(root/'parallel', mounted)
        train, dev = [moved_corpus/'manifests'/f'{split}.csv' for split in ('train', 'dev')]
        with patch.object(cache.subprocess, 'run', side_effect=AssertionError('FFmpeg invoked')):
            result = cache.load_prepared_cache(mounted, train, dev, root/'working')
            for manifest in [result[0], result[1], *result[2]]:
                frame = pd.read_csv(manifest, keep_default_na=False)
                for column in ('path', 'codec_variant'):
                    if column in frame:
                        assert all(Path(p).is_file() for p in frame[column] if p)
            variant = pd.read_csv(result[0], keep_default_na=False).codec_variant
            Path(variant[variant.ne('')].iloc[0]).unlink()
            try:
                cache.load_prepared_cache(mounted, train, dev, root/'working')
            except FileNotFoundError:
                pass
            else:
                raise AssertionError('Missing uploaded audio was accepted')
        with train.open('a') as stream:
            stream.write('\n')
        try:
            cache.load_prepared_cache(mounted, train, dev, root/'working')
        except (ValueError, FileNotFoundError):
            pass
        else:
            raise AssertionError('Changed source manifest was accepted')
        print('All four codecs, serial/parallel determinism, relocation without FFmpeg, '
              'missing-file rejection, and source-manifest checks passed')


if __name__ == '__main__':
    main()
