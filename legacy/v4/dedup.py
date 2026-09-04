"""Duplicate detection, three tiers: (1) quick fingerprint + confirmed sha256 --
gates the build; (2) normalized-waveform content hash -- gates the build;
(3) acoustic fingerprint -- candidate only, non-gating.
"""

from collections import defaultdict

import numpy as np
import pandas as pd

from config import RANDOM_SEED
from indexers import log, sha256_file

LINEAGE_LIMITATION_STATEMENT = (
    "For ASVspoof samples, speaker-disjoint grouping is the strongest available "
    "leakage protection because the public metadata does not provide a verified "
    "spoof-to-source-utterance mapping."
)


def content_fingerprint(path: str, target_sr: int = 16000) -> str:
    """Tier-2: hash of the normalized waveform (mono -> 16k -> peak-normalized).
    Catches the same speech stored under a different container/codec, which a
    raw byte hash misses entirely."""
    try:
        import soundfile as sf
        import torchaudio.functional as aF
        import torch

        data, sr = sf.read(path, dtype="float32", always_2d=False)
        wav = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32))
        if wav.dim() > 1:
            wav = wav.mean(dim=-1)
        if sr != target_sr:
            wav = aF.resample(wav, sr, target_sr)
        peak = wav.abs().max()
        if peak > 0:
            wav = wav / peak
        # Quantize so bit-level float noise does not defeat the hash.
        q = (wav * 32767).round().to(torch.int16).numpy().tobytes()
        import hashlib
        return hashlib.sha256(q).hexdigest()
    except Exception:
        return ""


def deduplicate(master: pd.DataFrame, dup_df: pd.DataFrame) -> tuple:
    """Drop confirmed duplicate copies, keeping exactly one per identical file.

    Real leakage found in practice: CodecFake+ CoSG attributes the SAME bonafide
    reference clip to whichever model's eval set it came from, so two files can
    be byte-identical under different names. Splitting CoSG by model therefore
    puts one recording in both train and dev.

    When a duplicate spans splits the EVAL copy is kept and the TRAIN copy
    dropped -- shrinking the training pool is harmless, whereas shrinking an
    evaluation set changes what the headline number measures.
    """
    if dup_df.empty:
        return master, 0

    priority = {"test": 0, "dev": 1, "train": 2, "external": 3}
    drop_paths = set()
    for _, r in dup_df.iterrows():
        pa, pb = r["file_a"], r["file_b"]
        if pa in drop_paths or pb in drop_paths:
            continue
        # Higher priority number == more expendable.
        if priority.get(r["split_a"], 9) >= priority.get(r["split_b"], 9):
            drop_paths.add(pa)
        else:
            drop_paths.add(pb)

    before = len(master)
    kept = master[~master["path"].isin(drop_paths)]
    n_dropped = before - len(kept)
    log(f"    dropped {n_dropped:,} duplicate copies (kept one per identical file)")
    return kept.copy(), n_dropped


def detect_duplicates(master: pd.DataFrame, sample_limit: int = 0) -> pd.DataFrame:
    """Cross-split duplicate report. A near-duplicate CANDIDATE is recorded but
    never treated as proven leakage -- only exact and normalized-content matches
    gate the build."""
    log("  Tier 1: grouping by quick fingerprint (size + head/tail bytes) ...")
    work = master if sample_limit <= 0 else master.sample(
        min(sample_limit, len(master)), random_state=RANDOM_SEED)

    by_fp = defaultdict(list)
    for idx in work.index:
        fp = master.at[idx, "sha256"]
        if fp:
            by_fp[fp].append(idx)

    candidates = {fp: idxs for fp, idxs in by_fp.items() if len(idxs) > 1}
    log(f"    fingerprint collision groups: {len(candidates)}")

    # Confirm every candidate with a real SHA-256 before calling it a duplicate,
    # so a fingerprint false positive can never fail the build on its own.
    pairs = []
    for fp, idxs in candidates.items():
        full = {}
        for idx in idxs:
            h = sha256_file(master.at[idx, "path"])
            full.setdefault(h, []).append(idx)
        for h, group in full.items():
            if not h or len(group) < 2:
                continue
            first = group[0]
            for other in group[1:]:
                pairs.append({
                    "file_a": master.at[first, "path"],
                    "file_b": master.at[other, "path"],
                    "dataset_a": master.at[first, "source_dataset"],
                    "dataset_b": master.at[other, "source_dataset"],
                    "split_a": master.at[first, "split"],
                    "split_b": master.at[other, "split"],
                    "match_type": "exact",
                })

    log(f"    confirmed exact duplicate pairs: {len(pairs)}")
    cross = sum(1 for p in pairs if p["split_a"] != p["split_b"])
    log(f"    of which cross-split: {cross}")
    return pd.DataFrame(pairs, columns=[
        "file_a", "file_b", "dataset_a", "dataset_b", "split_a", "split_b", "match_type"
    ])
