"""Build V8 manifests from the original ASVspoof5 train protocol.

Default: 18,797 real + 8,000 per A01-A08, with the retained dev/eval
manifests. Optional --export-dir hardlinks the selected audio for Kaggle.
"""
import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def speaker_round_robin(frame, budget, seed):
    if budget >= len(frame):
        return frame
    rng = np.random.default_rng(seed)
    queues = {speaker: rng.permutation(group.index.to_numpy()).tolist()
              for speaker, group in frame.groupby("speaker_id", sort=True)}
    speakers = rng.permutation(sorted(queues)).tolist()
    indices = []
    while len(indices) < budget:
        made_progress = False
        for speaker in speakers:
            if queues[speaker]:
                indices.append(queues[speaker].pop())
                made_progress = True
                if len(indices) == budget:
                    break
        if not made_progress:
            break
    return frame.loc[indices]


def resolve(path, manifest):
    p = Path(str(path))
    if p.is_absolute():
        return str(p)
    parent = manifest.resolve().parent
    for candidate in (p, parent / p, parent.parent / p):
        if candidate.exists():
            return str(candidate.resolve())
    raise FileNotFoundError(f"Cannot resolve {path} from {manifest}")


def parse_train(root):
    proto = root / "protocols/ASVspoof5.train.tsv"
    if not proto.exists():
        raise FileNotFoundError(proto)
    raw = pd.read_csv(proto, sep=r"\s+", header=None, dtype=str)
    if raw.shape[1] < 9:
        raise ValueError(f"Unexpected train protocol shape: {raw.shape}")
    df = pd.DataFrame({
        "path": (root / "train/flac_T").as_posix() + "/" + raw[1] + ".flac",
        "label": (raw[8] == "spoof").astype(int),
        "attack_id": raw[7].where(raw[8] == "spoof", ""),
        "speaker_id": raw[0],
        "codec_id": "", "partition": "train",
        "duration_sec": "", "sample_rate": 16000,
    })
    return df


def audit(train, dev, eval_df):
    expected = {"train": {f"A{i:02d}" for i in range(1, 9)},
                "dev": {f"A{i:02d}" for i in range(9, 17)},
                "eval": {f"A{i:02d}" for i in range(17, 33)}}
    frames = {"train": train, "dev": dev, "eval": eval_df}
    for split, df in frames.items():
        if set(df["partition"].astype(str)) != {split}:
            raise ValueError(f"Wrong partition marker in {split}")
        attacks = set(df.loc[df.label == 1, "attack_id"].astype(str))
        if attacks != expected[split]:
            raise ValueError(f"Wrong {split} attack set: {attacks}")
        if not (df.label == 0).any() or not (df.label == 1).any():
            raise ValueError(f"Missing class in {split}")
    names = list(frames)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            for key in ("speaker_id", "path"):
                overlap = set(frames[left][key]) & set(frames[right][key])
                if overlap:
                    raise ValueError(f"{left}/{right} share {len(overlap)} {key} values")
            def utt_ids(df):
                stems = df["path"].map(lambda p: Path(p).stem)
                return set(stems.str.replace(r"^(train__|dev__|eval__)+", "", regex=True))
            repeated_utterances = utt_ids(frames[left]) & utt_ids(frames[right])
            if repeated_utterances:
                raise ValueError(f"{left}/{right} share utterance IDs")
    for split, df in frames.items():
        missing = [p for p in df["path"] if not Path(p).is_file()]
        if missing:
            raise FileNotFoundError(f"{split}: {len(missing)} missing audio; e.g. {missing[0]}")


def export(frames, export_dir):
    export_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = export_dir / "audio"
    manifests = export_dir / "manifests"
    audio_dir.mkdir(exist_ok=True)
    manifests.mkdir(exist_ok=True)
    total = 0
    for split, df in frames.items():
        mapped = []
        for src in df["path"]:
            flat = f"{split}__{Path(src).name}"
            dst = audio_dir / flat
            if not dst.exists():
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
            total += dst.stat().st_size
            mapped.append(f"audio/{flat}")
        out = df.copy()
        out["path"] = mapped
        out.to_csv(manifests / f"{split}_manifest.csv", index=False)
        print(f"Exported {split}: {len(df):,} rows", flush=True)
    print(f"Logical audio export size: {total / 1e9:.2f} GB")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asv-root", type=Path,
                        default=Path("audio_deepfake_datasets/ASVspoof_5"))
    parser.add_argument("--source-manifests", "--v6-manifests", type=Path,
                        dest="source_manifests", default=None,
                        help="existing capped dev/eval manifests; defaults to V8 export, then V6")
    parser.add_argument("--out-dir", type=Path, default=Path("v8_dataset/manifests"))
    parser.add_argument("--export-dir", type=Path)
    parser.add_argument("--spoof-per-attack", type=int, default=8000)
    args = parser.parse_args(argv)
    if args.source_manifests is None:
        args.source_manifests = next(
            (p for p in (Path("v8_kaggle_export/manifests"),
                         Path("v6_kaggle_export/manifests")) if p.exists()),
            Path("v8_kaggle_export/manifests"))
    if args.spoof_per_attack < 1:
        raise ValueError("--spoof-per-attack must be positive")
    source = parse_train(args.asv_root.resolve())
    selected = [source[source.label == 0]]
    for i in range(1, 9):
        attack = f"A{i:02d}"
        rows = source[source.attack_id == attack]
        if len(rows) < args.spoof_per_attack:
            raise ValueError(f"{attack} has only {len(rows)} clips")
        selected.append(speaker_round_robin(rows, args.spoof_per_attack, 1337 + i))
    train = pd.concat(selected).sample(frac=1, random_state=1337).reset_index(drop=True)
    frames = {"train": train}
    for split in ("dev", "eval"):
        manifest = args.source_manifests / f"{split}_manifest.csv"
        df = pd.read_csv(manifest, keep_default_na=False)
        df["path"] = df["path"].map(lambda p: resolve(p, manifest))
        frames[split] = df
    audit(frames["train"], frames["dev"], frames["eval"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, df in frames.items():
        df.to_csv(args.out_dir / f"{split}_manifest.csv", index=False)
    print("V8 manifests passed class, attack, speaker, file and partition checks.")
    print(f"Train: {len(train):,} ({(train.label == 0).sum():,} real, "
          f"{(train.label == 1).sum():,} spoof); "
          f"dev: {len(frames['dev']):,}; eval: {len(frames['eval']):,}")
    if args.export_dir:
        export(frames, args.export_dir)


if __name__ == "__main__":
    main()
