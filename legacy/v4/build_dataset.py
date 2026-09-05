"""Builds the V4 leakage-controlled, generator-disjoint training corpus. Optimizes
for GENERALIZATION TO UNSEEN VC/CLONING SYSTEMS, not in-distribution EER -- no
train/dev/test split may share speaker identity, source-utterance lineage,
exact/near-duplicate audio, or (for the unseen-VC test) generator identity.

Unlike V3's 16 curriculum epoch manifests with builder-side balancing, V4 emits
ONE flat train_manifest.csv; the balancing moved into the trainer's
build_balanced_sampler(). This builder's remaining jobs: index every corpus,
assign leakage-free splits to GROUPS (never individual files), cap the pool down
to something that fits on Kaggle, and refuse to emit anything if a leakage gate
fails.

Run: python build_dataset.py
"""

import json
import os
import random

import numpy as np
import pandas as pd

from config import (
    RANDOM_SEED, OUT_ROOT, MANIFEST_DIR, METADATA_DIR, REPORT_DIR,
    TRAIN_REAL_BUDGET, TRAIN_SPOOF_BUDGET, MAX_CLIPS_PER_GENERATOR, DEV_BUDGET,
    REAL_SOURCE_MIX, ASV5_DEV_SPLIT_FRACTIONS, ATTACK_CLASSES, TRAINED_ATTACK_CLASSES,
    ASV5_TRAIN_VC_ATTACKS, ASV5_UNSEEN_VC_ATTACKS, ATTACK_MAPPING_VERSION,
    GENERATOR_MAPPING_VERSION, DATA_ROOT, SPEAKER_SPLIT_SEED, VC, CLONE,
    ASV2019_ATTACKS, ASV5_ATTACKS, ASV5_SYSTEMS,
)
from indexers import (
    log, empty_master,
    index_asvspoof5, index_asvspoof2019, index_librispeech, index_wavefake,
    index_codecfake_cors, index_codecfake_cosg, index_chatterbox,
    index_asvspoof2021df, index_in_the_wild,
)
from splits import assert_generator_ids, assign_splits
from capping import cap_pool
from dedup import detect_duplicates, deduplicate
from audit import leakage_audit


def probe_durations(df: pd.DataFrame, workers: int = 16) -> pd.DataFrame:
    """Fill `duration_sec` for an evaluation manifest.

    The trainer needs this to decide the deterministic eval crop: pad below 4 s,
    center-crop 4-8 s, and tile multiple 4 s windows above 8 s. Without it every
    long recording is center-cropped, and a spoof artifact near the start or end
    is simply never seen -- 31% of unseen_vc_test clips are longer than 8 s.
    Training uses random crops and does not need durations. Reads audio headers
    only (~3.3k files/sec).
    """
    import concurrent.futures as cf
    import soundfile as sf

    if df.empty:
        return df

    def _probe(path):
        try:
            info = sf.info(path)
            return info.frames / info.samplerate if info.samplerate else 0.0
        except Exception:
            return 0.0

    paths = df["path"].tolist()
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        durations = list(ex.map(_probe, paths))

    out = df.copy()
    out["duration_sec"] = durations
    return out


def build_balanced_eval(pool: pd.DataFrame, family: str, seed: int) -> pd.DataFrame:
    """50% real / 50% one-family spoof, speaker-disjoint from training."""
    spoof = pool[(pool["label"] == 1) & (pool["attack_type"] == family)]
    real = pool[pool["label"] == 0]
    if len(spoof) == 0 or len(real) == 0:
        return empty_master()
    n = min(len(spoof), len(real))
    return pd.concat([
        spoof.sample(n, random_state=seed),
        real.sample(n, random_state=seed),
    ]).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def estimate_export_bytes(paths, sample: int = 3000, seed: int = RANDOM_SEED) -> float:
    """Projected export size, from a random sample of the referenced files.
    Stat'ing all ~107k files is slow on an external volume, and this only needs
    to be good enough to decide whether the budget constants need retuning
    BEFORE the export is run."""
    paths = list(paths)
    if not paths:
        return 0.0
    rng = random.Random(seed)
    pick = paths if len(paths) <= sample else rng.sample(paths, sample)
    sizes = []
    for p in pick:
        try:
            sizes.append(os.path.getsize(p))
        except OSError:
            continue
    if not sizes:
        return 0.0
    return (sum(sizes) / len(sizes)) * len(paths)


def dataset_statistics(master: pd.DataFrame, splits: dict) -> dict:
    """Everything needed to verify the intended dataset actually exists, BEFORE training."""
    def by(df, col):
        return {str(k): int(v) for k, v in df[col].value_counts().items()}

    stats = {"total_rows": int(len(master))}
    stats["dataset_to_count"] = by(master, "source_dataset")
    stats["dataset_to_real_spoof"] = {
        str(ds): {"real": int((g["label"] == 0).sum()), "spoof": int((g["label"] == 1).sum())}
        for ds, g in master.groupby("source_dataset")
    }

    stats["attack_type"] = {}
    for fam, g in master.groupby("attack_type"):
        name = fam if fam else "<unlabeled>"
        stats["attack_type"][name] = {
            "count": int(len(g)),
            "unique_generators": int(g["generator_id"].nunique()),
            "unique_speakers": int(g["speaker_id"].nunique()),
        }

    stats["generator"] = {
        str(gen): {"count": int(len(g)), "unique_speakers": int(g["speaker_id"].nunique())}
        for gen, g in master[master["generator_id"] != ""].groupby("generator_id")
    }

    stats["split"] = {}
    for name, df in splits.items():
        if df is None or len(df) == 0:
            continue
        stats["split"][name] = {
            "count": int(len(df)),
            "real": int((df["label"] == 0).sum()),
            "spoof": int((df["label"] == 1).sum()),
            "speakers": int(df["speaker_id"].nunique()),
            "generators": int(df[df["generator_id"] != ""]["generator_id"].nunique()),
            "attack_types": by(df, "attack_type"),
        }

    # What the shipped train_manifest.csv actually looks like after capping --
    # the distribution the WeightedRandomSampler will see, worth checking before
    # a training run rather than after.
    train = splits.get("train")
    if train is not None and len(train):
        spoof = train[train["label"] == 1]
        real = train[train["label"] == 0]
        stats["train_cap"] = {
            "rows": int(len(train)),
            "real": int(len(real)),
            "spoof": int(len(spoof)),
            "real_by_source": by(real, "source_dataset"),
            "spoof_by_generator": by(spoof, "generator_id"),
            "spoof_by_family": {(k or "<unlabeled>"): int(v) for k, v in
                                spoof["attack_type"].value_counts().items()},
            "generators": int(spoof["generator_id"].nunique()),
            "speakers": int(train["speaker_id"].nunique()),
        }
    return stats


def build_config_dict() -> dict:
    """Reproducibility manifest."""
    return {
        "version": "v4",
        "random_seed": RANDOM_SEED,
        "speaker_split_seed": SPEAKER_SPLIT_SEED,
        "attack_mapping_version": ATTACK_MAPPING_VERSION,
        "generator_mapping_version": GENERATOR_MAPPING_VERSION,
        "data_root": str(DATA_ROOT),
        "training_manifest": "single flat train_manifest.csv; per-epoch balancing "
                             "is done at runtime by WeightedRandomSampler in "
                             "train.py (50% real / 50% spoof, spoof mass uniform "
                             "over generator_id)",
        "train_real_budget": TRAIN_REAL_BUDGET,
        "train_spoof_budget": TRAIN_SPOOF_BUDGET,
        "max_clips_per_generator": MAX_CLIPS_PER_GENERATOR,
        "dev_budget": DEV_BUDGET,
        "real_source_mix": REAL_SOURCE_MIX,
        "asv5_dev_split_fractions": ASV5_DEV_SPLIT_FRACTIONS,
        "attack_classes": ATTACK_CLASSES,
        "trained_attack_classes": TRAINED_ATTACK_CLASSES,
        "asv5_train_vc_attacks": sorted(ASV5_TRAIN_VC_ATTACKS),
        "asv5_unseen_vc_attacks": sorted(ASV5_UNSEEN_VC_ATTACKS),
        "domain_adversarial_head": {
            "domain_key": "generator_id",
            "invariant": "every spoof row has a non-empty generator_id; every "
                         "bona fide row has an empty one",
        },
        "duplicate_detection": {
            "tier1": "sha256 of file bytes",
            "tier2": "sha256 of mono/16k/peak-normalized int16 waveform",
            "tier3": "robust acoustic fingerprint (candidate only, non-gating)",
        },
        "excluded": {
            "asvspoof2019_eval": "all 67 speakers also appear in ASVspoof2021 DF",
            "adversarial": "evaluation metadata only; never trained",
            "asvspoof5_a15_a16": "held out entirely as the unseen-generator test",
            "chatterbox_ref_leak": "Chatterbox clones whose reference speaker "
                                   "sits in dev/test/external",
            "chatterbox_real": "0_real/ was never materialized; those rows were "
                               "re-encoded copies of corpora indexed elsewhere",
        },
    }


def main() -> int:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    for d in (MANIFEST_DIR, METADATA_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    log("[1/7] Indexing corpora ...")
    frames = [
        index_asvspoof5("train"), index_asvspoof5("dev"), index_asvspoof5("eval"),
        index_asvspoof2019("train"), index_asvspoof2019("dev"), index_asvspoof2019("eval"),
        index_librispeech(),
        index_codecfake_cors(), index_codecfake_cosg(),
        index_wavefake(), index_chatterbox(),
        index_asvspoof2021df(), index_in_the_wild(),
    ]
    master = pd.concat([f for f in frames if len(f)], ignore_index=True)
    if master.empty:
        log("ERROR: no data indexed.")
        return 1
    for col in ("asv5_partition", "asv19_partition", "df21_subset"):
        if col not in master.columns:
            master[col] = ""
    master = master.fillna("")
    log(f"  master rows: {len(master):,}")

    log("\n[2/7] Assigning splits (group-first) ...")
    master = assign_splits(master)
    log(f"  {master['split'].value_counts().to_dict()}")

    if not assert_generator_ids(master):
        log("\n  Refusing to build: the DA head's domain targets are malformed.")
        return 1

    log("\n[3/7] Fingerprinting for duplicate detection ...")
    # Dedup runs on the FULL uncapped pool: capping first would hide a cross-split
    # duplicate whose train-side copy happened not to be sampled, and the dropped
    # copy has to be gone from master before anything is capped out of it.
    from indexers import quick_fingerprint
    trainable = master[master["split"].isin(["train", "dev", "test"])]
    log(f"  fingerprinting {len(trainable):,} train/dev/test files ...")
    sha = {}
    paths = trainable["path"].tolist()
    idxs = trainable.index.tolist()
    for n, (idx, path) in enumerate(zip(idxs, paths)):
        sha[idx] = quick_fingerprint(path)
        if n and n % 200_000 == 0:
            log(f"    {n:,} / {len(trainable):,}")
    master["sha256"] = pd.Series(sha).reindex(master.index).fillna("")

    dup_df = detect_duplicates(master[master["split"].isin(["train", "dev", "test"])])
    dup_df.to_csv(METADATA_DIR / "duplicate_report.csv", index=False)

    # Remove the redundant copies so no identical recording spans two splits,
    # then re-scan to confirm nothing survived.
    master, n_dropped = deduplicate(master, dup_df)
    dup_df = detect_duplicates(master[master["split"].isin(["train", "dev", "test"])])
    dup_df.to_csv(METADATA_DIR / "duplicate_report_after_dedup.csv", index=False)

    log("\n[4/7] Capping pools and building evaluation manifests ...")
    train_pool = master[master["split"] == "train"]
    dev_pool = master[master["split"] == "dev"]
    test_pool = master[master["split"] == "test"]
    log(f"  uncapped pools: train {len(train_pool):,} | dev {len(dev_pool):,} "
        f"| test {len(test_pool):,}")

    train_capped = cap_pool(
        train_pool, TRAIN_REAL_BUDGET, TRAIN_SPOOF_BUDGET, RANDOM_SEED + 11,
        real_weights=REAL_SOURCE_MIX, max_per_generator=MAX_CLIPS_PER_GENERATOR,
        label="train")

    # Dev is capped for the same reason train is: uncapped it is ~225k rows /
    # ~25 GB, dominated by CoRS's 15% speaker split. DEV_BUDGET stays far above
    # the trainer's DEV_EVAL_CAPS (~13k rows) so the final full-eval pass still
    # has real statistical weight.
    dev_capped = cap_pool(
        dev_pool, DEV_BUDGET // 2, DEV_BUDGET // 2, RANDOM_SEED + 23,
        real_weights=None, max_per_generator=None, label="dev")

    splits = {"train": None, "dev": dev_capped}
    # vc_dev/clone_dev are drawn from the CAPPED dev pool so the export's file
    # union stays bounded by DEV_BUDGET rather than reintroducing dropped rows.
    splits["vc_dev"] = build_balanced_eval(dev_capped, VC, RANDOM_SEED + 1)
    splits["clone_dev"] = build_balanced_eval(dev_capped, CLONE, RANDOM_SEED + 2)
    splits["unseen_vc_test"] = test_pool

    ext = master[master["split"] == "external"]
    splits["external_asvspoof5eval"] = ext[ext["source_dataset"] == "asvspoof5"]
    splits["external_asvspoof2021df"] = ext[ext["source_dataset"] == "asvspoof2021df"]
    splits["external_inthewild"] = ext[ext["source_dataset"] == "in_the_wild"]

    # Durations drive the deterministic eval crop (pad / center / tiled windows),
    # so every evaluation manifest needs them. Training uses random crops.
    log("  probing durations for evaluation manifests (header reads only) ...")
    for name in list(splits):
        if name == "train":
            continue
        splits[name] = probe_durations(splits[name])
        d = pd.to_numeric(splits[name]["duration_sec"], errors="coerce")
        n_long = int((d > 8).sum())
        log(f"  {name}: {len(splits[name]):,} rows ({n_long:,} over 8s -> multi-window)")

    log("\n[5/7] Building the flat training manifest ...")
    # One shuffle for good measure; the trainer re-orders every epoch anyway via
    # WeightedRandomSampler, so nothing here needs family interleaving.
    train_manifest = train_capped.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    splits["train"] = train_manifest
    log(f"  train_manifest: {len(train_manifest):,} rows | "
        f"real {int((train_manifest['label'] == 0).sum()):,} / "
        f"spoof {int((train_manifest['label'] == 1).sum()):,} | "
        f"{train_manifest.loc[train_manifest['label'] == 1, 'generator_id'].nunique()} generators")

    log("\n[6/7] Leakage audit ...")
    report, ok = leakage_audit(splits, dup_df)
    for k, v in report["checks"].items():
        log(f"    {k}: {v}")
    (REPORT_DIR / "leakage_report.json").write_text(json.dumps(report, indent=2))

    if not ok:
        log("\n  LEAKAGE AUDIT FAILED:")
        for v in report["violations"]:
            log(f"    - {v}")
        log("\n  Refusing to emit training manifests.")
        return 1
    log("  all gates passed.")

    log("\n[7/7] Writing manifests, metadata and reports ...")
    master.to_csv(MANIFEST_DIR / "master_manifest.csv", index=False)
    for name, df in splits.items():
        if name == "train":
            fname = "train_manifest.csv"
        elif name.startswith("external") or name.endswith("test"):
            fname = f"{name}.csv"
        else:
            fname = f"{name}_manifest.csv"
        df.to_csv(MANIFEST_DIR / fname, index=False)

    (METADATA_DIR / "attack_mapping.json").write_text(json.dumps({
        "version": ATTACK_MAPPING_VERSION,
        "keyed_on": "(source_dataset, attack_id) -- never attack_id alone",
        "asvspoof2019": ASV2019_ATTACKS,
        "asvspoof5": ASV5_ATTACKS,
        "notes": {
            "asvspoof2019_source": "local README.LA.txt (authoritative)",
            "asvspoof5_source": "ASVspoof 5 paper arXiv 2502.08857 Table 2",
            "unlabeled": "ASVspoof5 A09/A10 (ToucanTTS, zero-shot unconfirmed); "
                         "ASVspoof2019 A13/A14/A15 (TTS_VC hybrids); WaveFake",
            "adversarial": "eval metadata only; excluded from L_attack",
            "chatterbox": "synthetic_type 'clone' -> CLONE, 'tts' -> TTS; the tts "
                          "rows carry no reference speaker and are plain "
                          "non-cloning TTS",
        },
    }, indent=2))

    (METADATA_DIR / "generator_mapping.json").write_text(json.dumps({
        "version": GENERATOR_MAPPING_VERSION,
        "asvspoof5_systems": ASV5_SYSTEMS,
        "domain_key": "generator_id",
        "train_generators": sorted(
            train_manifest.loc[train_manifest["label"] == 1, "generator_id"].unique().tolist()),
    }, indent=2))

    speaker_groups = {
        name: sorted(df["speaker_id"].unique().tolist())
        for name, df in splits.items() if df is not None and len(df)
    }
    (METADATA_DIR / "speaker_groups.json").write_text(json.dumps(speaker_groups, indent=2))
    (METADATA_DIR / "build_config.json").write_text(json.dumps(build_config_dict(), indent=2))

    stats = dataset_statistics(master, splits)
    (REPORT_DIR / "dataset_statistics.json").write_text(json.dumps(stats, indent=2))

    export_paths = set()
    for name in ["train", "dev", "vc_dev", "clone_dev", "unseen_vc_test"]:
        df = splits.get(name)
        if df is not None and len(df):
            export_paths.update(df["path"].tolist())
    est_bytes = estimate_export_bytes(export_paths)

    spoof_counts = train_manifest.loc[train_manifest["label"] == 1, "generator_id"].value_counts()

    log(f"\n[+] V4 build complete -> {OUT_ROOT}/")
    log(f"    master rows          {len(master):,}")
    log(f"    train pool (uncapped){len(train_pool):>10,}")
    log(f"    train_manifest.csv   {len(train_manifest):,} rows "
        f"({len(spoof_counts)} generators, "
        f"{spoof_counts.min() if len(spoof_counts) else 0}-"
        f"{spoof_counts.max() if len(spoof_counts) else 0} clips each)")
    log(f"    dev_manifest.csv     {len(dev_capped):,} rows")
    log(f"    unseen_vc_test.csv   {len(splits['unseen_vc_test']):,} rows "
        f"(attacks {sorted(ASV5_UNSEEN_VC_ATTACKS)})")
    log("    leakage audit        PASSED")
    log(f"\n    projected Kaggle export: {len(export_paths):,} files, "
        f"~{est_bytes / 1e9:.1f} GB (sampled estimate)")
    log("    if that is too large, lower TRAIN_REAL_BUDGET / DEV_BUDGET and rerun; "
        "bona fide\n    clips are ~2x the size of spoof clips, so the real budget "
        "is the dominant lever.")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
