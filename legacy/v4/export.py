"""Packages the V4 training data into a self-contained folder for Kaggle upload.

build_dataset.py's manifests only carry `path` columns pointing at the original
nested locations under audio_deepfake_datasets/ -- no audio was ever copied.
Kaggle can't reach into this machine's filesystem, so the referenced audio has
to be collected into one flat folder that gets zipped and uploaded.

SCOPE: training-only. One flat train_manifest.csv (per-epoch balancing happens
at runtime in train.py via WeightedRandomSampler) plus the four evaluation
manifests. The three external_*.csv manifests (ASVspoof2021 DF, In-The-Wild,
ASVspoof5 eval) are never used for training or model selection and are
deliberately excluded -- package those separately if that final evaluation is
ever run on Kaggle too. master_manifest.csv is likewise excluded: it logs the
full uncapped ~1.6M-row pool and would pull in ~230 GB of audio.

OUTPUT:
    v4_kaggle_export/
      audio/        hardlinked files, flat, collision-free names
      manifests/    the 5 manifests below, with `path` rewritten to audio/<flatname>
      metadata/     attack_mapping.json, generator_mapping.json, build_config.json

The rewritten `path` values are relative ("audio/<flatname>"), which is exactly
what V4RawAudioDataset's path resolution already falls back to: it tries
os.path.join(os.path.dirname(manifest_parent), p), which resolves correctly
whether manifests/ and audio/ sit under this repo or under
/kaggle/input/<dataset-slug>/. No loader changes needed.

Run: python export.py
"""

import os
import shutil
import sys
from pathlib import Path

import pandas as pd

from config import OUT_ROOT

SOURCE_MANIFEST_DIR = OUT_ROOT / "manifests"
SOURCE_METADATA_DIR = OUT_ROOT / "metadata"
EXPORT_ROOT = Path("v4_kaggle_export")
EXPORT_AUDIO_DIR = EXPORT_ROOT / "audio"
EXPORT_MANIFEST_DIR = EXPORT_ROOT / "manifests"
EXPORT_METADATA_DIR = EXPORT_ROOT / "metadata"

# Exactly the manifests needed to run the V4 training loop + its validation sets.
# External test manifests and master_manifest.csv are deliberately NOT listed.
NEEDED_MANIFESTS = [
    "train_manifest.csv",
    "dev_manifest.csv",
    "vc_dev_manifest.csv",
    "clone_dev_manifest.csv",
    "unseen_vc_test.csv",
]

METADATA_FILES = ["attack_mapping.json", "generator_mapping.json", "build_config.json"]


def flatten_name(path: str) -> str:
    """Turn a relative source path into a unique flat filename.

    A plain basename is not safe: WaveFake alone has clips with identical
    basenames across different vocoder subdirectories. Replacing '/' with '__'
    turns the ORIGINAL PATH into the filename, which is unique by construction.
    """
    return path.replace("/", "__").replace("\\", "__")


def link_or_copy(src: str, dst: Path) -> bool:
    """Hardlink src to dst; fall back to a real copy if that's not possible.
    Source and destination are on the same volume here, so this is normally
    instant and uses zero extra disk. Returns True if the file is new."""
    if dst.exists():
        return False
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    return True


def main() -> int:
    if not SOURCE_MANIFEST_DIR.exists():
        print(f"ERROR: {SOURCE_MANIFEST_DIR} not found. Run build_dataset.py first.")
        return 1

    EXPORT_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_METADATA_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading V4 training-relevant manifests ...")
    frames = {}
    for name in NEEDED_MANIFESTS:
        src = SOURCE_MANIFEST_DIR / name
        if not src.exists():
            print(f"  [warn] {src} missing -- skipping.")
            continue
        frames[name] = pd.read_csv(src, keep_default_na=False)
        print(f"  {name}: {len(frames[name]):,} rows")

    if not frames:
        print("ERROR: no manifests found to export.")
        return 1
    if "train_manifest.csv" not in frames:
        print("ERROR: train_manifest.csv is missing -- there is nothing to train on. "
              "Rerun build_dataset.py.")
        return 1

    all_paths = set()
    for df in frames.values():
        all_paths.update(df["path"].tolist())
    print(f"\n  unique audio files needed: {len(all_paths):,}")

    flat_map = {}
    seen_flat = set()
    for p in all_paths:
        flat = flatten_name(p)
        if flat in seen_flat:
            # Cannot happen given how flatten_name is constructed (a bijection on
            # distinct input paths), but fail loudly rather than silently
            # overwrite a file if it ever does.
            print(f"ERROR: flat-name collision on {p!r} -> {flat!r}")
            return 1
        seen_flat.add(flat)
        flat_map[p] = flat

    print(f"\n[2/4] Linking {len(flat_map):,} files into {EXPORT_AUDIO_DIR}/ ...")
    n_new, n_existing, n_missing, total_bytes = 0, 0, 0, 0
    for i, (src, flat) in enumerate(flat_map.items()):
        dst = EXPORT_AUDIO_DIR / flat
        if not os.path.exists(src):
            n_missing += 1
            continue
        is_new = link_or_copy(src, dst)
        total_bytes += dst.stat().st_size
        n_new += int(is_new)
        n_existing += int(not is_new)
        if (i + 1) % 100_000 == 0:
            print(f"  {i + 1:,} / {len(flat_map):,}")

    print(f"  linked new: {n_new:,}  already present: {n_existing:,}  missing source: {n_missing:,}")
    print(f"  total size: {total_bytes / 1e9:.1f} GB")
    if n_missing:
        print(f"  [warn] {n_missing:,} source files were not found on disk; "
              "their rows will still be written to the manifests below, "
              "pointing at audio that does not exist in this export.")

    print(f"\n[3/4] Writing rewritten manifests to {EXPORT_MANIFEST_DIR}/ ...")
    for name, df in frames.items():
        out = df.copy()
        out["path"] = out["path"].map(lambda p: f"audio/{flat_map[p]}")
        out.to_csv(EXPORT_MANIFEST_DIR / name, index=False)
        print(f"  {name}: {len(out):,} rows")

    print(f"\n[4/4] Copying metadata to {EXPORT_METADATA_DIR}/ ...")
    for name in METADATA_FILES:
        src = SOURCE_METADATA_DIR / name
        if src.exists():
            shutil.copy2(src, EXPORT_METADATA_DIR / name)
            print(f"  {name}")
        else:
            print(f"  [warn] {src} missing -- skipped.")

    n_audio_files = sum(1 for _ in EXPORT_AUDIO_DIR.iterdir())
    train_df = frames["train_manifest.csv"]
    n_gen = 0
    if "generator_id" in train_df.columns:
        spoof = train_df[train_df["label"] == 1]
        n_gen = spoof["generator_id"].astype(str).replace("", pd.NA).nunique()

    print(f"\n[+] V4 export complete -> {EXPORT_ROOT.resolve()}")
    print(f"    audio files:  {n_audio_files:,}")
    print(f"    total size:   {total_bytes / 1e9:.1f} GB")
    print(f"    train rows:   {len(train_df):,} ({n_gen} spoof generators for the DA head)")
    print()
    print("Next steps:")
    print(f"  1. zip {EXPORT_ROOT}/ (or upload the folder directly)")
    print("  2. go to kaggle.com -> Datasets -> New Dataset, upload it")
    print("  3. in your Kaggle notebook, point train.py's TRAIN_MANIFEST, VAL_MANIFEST,")
    print("     VC_DEV_MANIFEST and CLONE_DEV_MANIFEST at /kaggle/input/<dataset-slug>/manifests/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
