"""Builds the V6 train/dev/eval manifests from ASVspoof5 ONLY, audits them for
leakage, and exports a flat folder for Kaggle. Run: python build_dataset.py

V6 does not have to construct leakage-free splits the way V4's builder did, because
ASVspoof5 already ships them: its train/dev/eval partitions are disjoint in speaker,
utterance and attack simultaneously. This builder's jobs are therefore to (1) parse
the protocols faithfully, (2) cap each partition to something uploadable while
keeping every attack evenly represented, and (3) PROVE the disjointness still holds
after capping rather than taking the corpus's word for it -- the audit is a hard
gate, and a violation refuses to emit anything.
"""

import hashlib
import json
import os
import random
import shutil
from collections import defaultdict

import numpy as np
import pandas as pd

from config import (
    PARTITIONS, PROTO_COLS, PROTOCOL_DIR, MANIFEST_DIR, REPORT_DIR, EXPORT_ROOT,
    MANIFEST_COLUMNS, RANDOM_SEED, ATTACK_FAMILY, ATTACK_SYSTEMS,
    TRAIN_ATTACKS, DEV_ATTACKS, EVAL_ATTACKS,
    TRAIN_REAL_BUDGET, TRAIN_SPOOF_BUDGET, DEV_REAL_BUDGET, DEV_SPOOF_BUDGET,
    EVAL_REAL_BUDGET, EVAL_SPOOF_BUDGET,
)

BUDGETS = {
    "train": (TRAIN_REAL_BUDGET, TRAIN_SPOOF_BUDGET),
    "dev": (DEV_REAL_BUDGET, DEV_SPOOF_BUDGET),
    "eval": (EVAL_REAL_BUDGET, EVAL_SPOOF_BUDGET),
}
EXPECTED_ATTACKS = {"train": set(TRAIN_ATTACKS), "dev": set(DEV_ATTACKS), "eval": set(EVAL_ATTACKS)}


def log(msg: str = "") -> None:
    print(msg, flush=True)


def parse_protocol(partition: str) -> pd.DataFrame:
    """One ASVspoof5 track-1 protocol -> manifest rows (audio existence checked)."""
    proto_name, audio_dir = PARTITIONS[partition]
    proto = PROTOCOL_DIR / proto_name

    if not proto.exists() or not audio_dir.exists():
        log(f"  [error] {partition}: missing {proto} or {audio_dir}")
        return pd.DataFrame(columns=MANIFEST_COLUMNS)

    records, missing = [], 0
    with open(proto) as fh:
        for line in fh:
            f = line.split()
            if len(f) < 9:
                continue
            utt = f[PROTO_COLS["utt"]]
            path = audio_dir / f"{utt}.flac"
            if not path.exists():
                missing += 1
                continue

            is_spoof = f[PROTO_COLS["label"]] == "spoof"
            attack = f[PROTO_COLS["attack"]] if is_spoof else ""
            codec = f[PROTO_COLS["codec"]]

            records.append({
                "path": str(path),
                "label": 1 if is_spoof else 0,
                "attack_id": attack,
                "attack_family": ATTACK_FAMILY.get(attack, "") if attack else "",
                "speaker_id": f[PROTO_COLS["speaker"]],
                "codec_id": codec if codec != "-" else "",
                # Auditing only. This column is "-" for 100% of bonafide and AC*
                # for 100% of spoof, in every partition -- a perfect label
                # giveaway, and never a model input. See config.py.
                "acoustic_condition": f[PROTO_COLS["acoustic_condition"]],
                "partition": partition,
                "duration_sec": "",
                "sample_rate": 16000,
            })

    df = pd.DataFrame(records, columns=MANIFEST_COLUMNS)
    n_real = int((df["label"] == 0).sum())
    log(f"  {partition}: {len(df):,} rows ({n_real:,} real / {len(df) - n_real:,} spoof), "
        f"{df['speaker_id'].nunique()} speakers, {df[df['label'] == 1]['attack_id'].nunique()} attacks"
        + (f", {missing:,} missing on disk" if missing else ""))
    return df


def speaker_stratified_take(rows: pd.DataFrame, n: int, seed: int) -> list:
    """Draw up to n row indices, round-robin over speakers, so a capped partition
    keeps as much speaker diversity as the budget allows."""
    if n <= 0 or rows.empty:
        return []
    if n >= len(rows):
        return rows.index.tolist()

    rng = random.Random(seed)
    queues = {}
    for spk, g in rows.groupby("speaker_id", sort=True):
        idx = g.index.tolist()
        rng.shuffle(idx)
        queues[spk] = idx

    speakers = sorted(queues)
    rng.shuffle(speakers)

    picked = []
    while len(picked) < n:
        progressed = False
        for spk in speakers:
            if not queues[spk]:
                continue
            picked.append(queues[spk].pop())
            progressed = True
            if len(picked) >= n:
                break
        if not progressed:
            break
    return picked


def cap_partition(df: pd.DataFrame, real_budget: int, spoof_budget: int,
                  seed: int, label: str) -> pd.DataFrame:
    """Cap one partition: real by speaker round-robin, spoof evenly over attacks."""
    real = df[df["label"] == 0]
    spoof = df[df["label"] == 1]

    real_idx = speaker_stratified_take(real, real_budget, seed)

    attacks = sorted(spoof["attack_id"].unique())
    per_attack = spoof_budget // max(len(attacks), 1)
    spoof_idx, taken = [], {}
    for i, atk in enumerate(attacks):
        rows = spoof[spoof["attack_id"] == atk]
        idx = speaker_stratified_take(rows, per_attack, seed + 17 * (i + 1))
        taken[atk] = len(idx)
        spoof_idx.extend(idx)

    log(f"  {label}: real {len(real_idx):,}/{len(real):,} | "
        f"spoof {len(spoof_idx):,}/{len(spoof):,} over {len(attacks)} attacks "
        f"(~{per_attack:,} each)")
    short = {a: n for a, n in taken.items() if n < per_attack}
    if short:
        log(f"    [warn] attacks under quota (pool exhausted): {short}")

    out = df.loc[real_idx + spoof_idx]
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def probe_durations(df: pd.DataFrame, workers: int = 16) -> pd.DataFrame:
    """Fill duration_sec so evaluation can tile long clips into multiple windows.
    Header reads only."""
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

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        durations = list(ex.map(_probe, df["path"].tolist()))

    out = df.copy()
    out["duration_sec"] = durations
    return out


def quick_fingerprint(path: str, edge: int = 65536) -> str:
    """File size + first/last `edge` bytes. Cannot miss a duplicate, only produce
    false positives -- each is confirmed with a real SHA-256 before it gates."""
    try:
        size = os.path.getsize(path)
        h = hashlib.sha256(str(size).encode())
        with open(path, "rb") as fh:
            h.update(fh.read(edge))
            if size > 2 * edge:
                fh.seek(-edge, os.SEEK_END)
                h.update(fh.read(edge))
    except OSError:
        return ""
    return h.hexdigest()


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            while True:
                block = fh.read(chunk)
                if not block:
                    break
                h.update(block)
    except OSError:
        return ""
    return h.hexdigest()


def find_cross_split_duplicates(splits: dict) -> list:
    """Confirmed byte-identical files appearing in two different splits."""
    by_fp = defaultdict(list)
    for name, df in splits.items():
        for path in df["path"]:
            fp = quick_fingerprint(path)
            if fp:
                by_fp[fp].append((name, path))

    confirmed = []
    for fp, entries in by_fp.items():
        if len(entries) < 2 or len({n for n, _ in entries}) < 2:
            continue
        by_hash = defaultdict(list)
        for name, path in entries:
            by_hash[sha256_file(path)].append((name, path))
        for h, group in by_hash.items():
            if h and len({n for n, _ in group}) > 1:
                confirmed.append(group)
    return confirmed


def leakage_audit(splits: dict) -> tuple:
    """Hard gates. Any violation refuses the build.

    The corpus is supposed to guarantee most of this, but "supposed to" is not a
    measurement -- and the capping step above is new code that could in principle
    reorder or mix rows. Everything is therefore re-derived from the capped frames
    that will actually ship.
    """
    report = {"checks": {}, "violations": []}
    checks, violations = report["checks"], report["violations"]
    names = list(splits)

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            da, db = splits[a], splits[b]

            spk = set(da["speaker_id"]) & set(db["speaker_id"])
            atk = ({x for x in da[da["label"] == 1]["attack_id"]} &
                   {x for x in db[db["label"] == 1]["attack_id"]})
            paths = set(da["path"]) & set(db["path"])
            utts = ({os.path.basename(p) for p in da["path"]} &
                    {os.path.basename(p) for p in db["path"]})

            checks[f"{a}_vs_{b}_speaker_overlap"] = len(spk)
            checks[f"{a}_vs_{b}_attack_overlap"] = len(atk)
            checks[f"{a}_vs_{b}_path_overlap"] = len(paths)
            checks[f"{a}_vs_{b}_filename_overlap"] = len(utts)

            if spk:
                violations.append(f"{a}/{b} share {len(spk)} speakers e.g. {sorted(spk)[:5]}")
            if atk:
                violations.append(f"{a}/{b} share attacks {sorted(atk)}")
            if paths:
                violations.append(f"{a}/{b} share {len(paths)} file paths")
            if utts:
                violations.append(f"{a}/{b} share {len(utts)} filenames")

    # Each split must contain exactly the attacks its partition is defined to hold.
    for name, df in splits.items():
        present = {a for a in df[df["label"] == 1]["attack_id"] if a}
        expected = EXPECTED_ATTACKS[name]
        checks[f"{name}_attacks"] = sorted(present)
        unexpected = present - expected
        if unexpected:
            violations.append(f"{name} contains unexpected attacks {sorted(unexpected)}")
        if not present:
            violations.append(f"{name} contains no spoof attacks at all")

    # Both classes must survive capping, or EER is undefined.
    for name, df in splits.items():
        n_real = int((df["label"] == 0).sum())
        n_spoof = int((df["label"] == 1).sum())
        checks[f"{name}_real"], checks[f"{name}_spoof"] = n_real, n_spoof
        if n_real == 0 or n_spoof == 0:
            violations.append(f"{name} is single-class (real={n_real}, spoof={n_spoof})")

    log("  checking for byte-identical files across splits ...")
    dups = find_cross_split_duplicates(splits)
    checks["cross_split_duplicate_groups"] = len(dups)
    if dups:
        violations.append(f"{len(dups)} byte-identical file groups span splits, "
                          f"e.g. {dups[0][:2]}")

    report["passed"] = not violations
    return report, report["passed"]


def flatten_name(path: str) -> str:
    """Unique flat filename: the ASVspoof5 utterance id is already globally unique,
    but the partition is prefixed so the export stays self-describing."""
    parts = path.replace("\\", "/").split("/")
    return f"{parts[-3]}__{parts[-1]}" if len(parts) >= 3 else parts[-1]


def export_flat(splits: dict) -> float:
    """Hardlink every referenced file into one flat folder and rewrite the manifests
    to point at it, so the result can be zipped and uploaded as-is."""
    audio_dir = EXPORT_ROOT / "audio"
    man_dir = EXPORT_ROOT / "manifests"
    audio_dir.mkdir(parents=True, exist_ok=True)
    man_dir.mkdir(parents=True, exist_ok=True)

    all_paths = set()
    for df in splits.values():
        all_paths.update(df["path"])

    flat_map, seen = {}, set()
    for p in sorted(all_paths):
        flat = flatten_name(p)
        if flat in seen:
            raise RuntimeError(f"flat-name collision on {p} -> {flat}")
        seen.add(flat)
        flat_map[p] = flat

    total_bytes, n_new, n_missing = 0, 0, 0
    for src, flat in flat_map.items():
        dst = audio_dir / flat
        if not os.path.exists(src):
            n_missing += 1
            continue
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
            n_new += 1
        total_bytes += dst.stat().st_size

    for name, df in splits.items():
        out = df.copy()
        out["path"] = out["path"].map(lambda p: f"audio/{flat_map[p]}")
        out.to_csv(man_dir / f"{name}_manifest.csv", index=False)

    log(f"  linked {n_new:,} new files ({len(flat_map):,} referenced, "
        f"{n_missing:,} missing) -> {total_bytes / 1e9:.1f} GB")
    return total_bytes


def main() -> int:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    for d in (MANIFEST_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    log("[1/6] Parsing ASVspoof5 protocols ...")
    raw = {name: parse_protocol(name) for name in PARTITIONS}
    if any(df.empty for df in raw.values()):
        log("ERROR: one or more partitions produced no rows.")
        return 1

    log("\n[2/6] Capping partitions to budget ...")
    splits = {}
    for i, (name, df) in enumerate(raw.items()):
        real_b, spoof_b = BUDGETS[name]
        splits[name] = cap_partition(df, real_b, spoof_b, RANDOM_SEED + 101 * i, name)

    log("\n[3/6] Probing durations (evaluation windowing) ...")
    for name in splits:
        splits[name] = probe_durations(splits[name])
        d = pd.to_numeric(splits[name]["duration_sec"], errors="coerce")
        log(f"  {name}: median {d.median():.1f}s, {int((d > 8).sum()):,} clips over 8s")

    log("\n[4/6] Leakage audit ...")
    report, ok = leakage_audit(splits)
    for k, v in report["checks"].items():
        log(f"    {k}: {v}")
    (REPORT_DIR / "leakage_report.json").write_text(json.dumps(report, indent=2))

    if not ok:
        log("\n  LEAKAGE AUDIT FAILED:")
        for v in report["violations"]:
            log(f"    - {v}")
        log("\n  Refusing to emit manifests.")
        return 1
    log("  all gates passed.")

    log("\n[5/6] Writing manifests ...")
    for name, df in splits.items():
        df.to_csv(MANIFEST_DIR / f"{name}_manifest.csv", index=False)
        log(f"  {name}_manifest.csv: {len(df):,} rows")

    stats = {
        name: {
            "rows": int(len(df)),
            "real": int((df["label"] == 0).sum()),
            "spoof": int((df["label"] == 1).sum()),
            "speakers": int(df["speaker_id"].nunique()),
            "attacks": {a: int(n) for a, n in
                        df[df["label"] == 1]["attack_id"].value_counts().sort_index().items()},
            "codecs": {c: int(n) for c, n in
                       df[df["codec_id"] != ""]["codec_id"].value_counts().sort_index().items()},
        }
        for name, df in splits.items()
    }
    stats["attack_systems"] = {a: ATTACK_SYSTEMS.get(a, "") for a in
                               sorted(set(TRAIN_ATTACKS + DEV_ATTACKS + EVAL_ATTACKS))}
    (REPORT_DIR / "dataset_statistics.json").write_text(json.dumps(stats, indent=2))

    log("\n[6/6] Exporting flat folder for Kaggle ...")
    total_bytes = export_flat(splits)

    log(f"\n[+] V6 build complete -> {EXPORT_ROOT}/")
    for name, df in splits.items():
        n_real = int((df["label"] == 0).sum())
        atks = sorted({a for a in df[df["label"] == 1]["attack_id"] if a})
        log(f"    {name:5} {len(df):>7,} rows  ({n_real:,} real / {len(df) - n_real:,} spoof)  "
            f"{df['speaker_id'].nunique():>4} speakers  attacks {atks[0]}-{atks[-1]} ({len(atks)})")
    log(f"    export size ~{total_bytes / 1e9:.1f} GB")
    log("    leakage audit PASSED: zero speaker / attack / file overlap between any pair")
    log("\n    train A01-A08 -> dev A09-A16 -> eval A17-A32: every dev and eval number")
    log("    is an unseen-attack, unseen-speaker measurement.")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
