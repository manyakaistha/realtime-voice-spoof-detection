"""V16 stratified multi-corpus dataset & single-transform GPU augmentation pipeline."""
from __future__ import annotations

import io
import json
import math
import os
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.distributed as dist
import torch.nn as nn
import torchaudio.functional as AF
from torch.utils.data import Dataset, Sampler

from src.v14.audio_ops import GpuAugmentPipeline, IndexedAudioReader, _match_rms
from src.v14.config import CLIP_SAMPLES, SAMPLE_RATE, TRAIN_ATTACKS
from src.v14.data_prep import TarShardWriter

from .bank_common import atomic_write_json, load_sealed_ids_and_speakers
from .build_mlaad_vc_bank import is_banned_generator
from .config import (
    BANNED_TRAIN_CODECS,
    CORRUPT_ASVSPOOF5_TRAIN_ROOTS,
    DEV_SPLIT_PATH,
    F1_MANIFEST_PATH,
    F2_MANIFEST_PATH,
    ITW_MANIFEST_PATH,
    REPO_ROOT,
)

VIEW_CLEAN = 0
VIEW_LIVE_AUG = 1
VIEW_CACHED = 2
VIEW_NAMES = {VIEW_CLEAN: "clean", VIEW_LIVE_AUG: "live_aug", VIEW_CACHED: "cached"}

CORPUS_WEIGHTS = {
    "asv5": 0.80,
    "dfadd": 0.10,
    "asv19la": 0.07,
    "mlaad_en": 0.03,
}
BANK_WEIGHTS = {
    "v15_full": 0.30,
    "v15_priority": 0.35,
    "c11v2": 0.15,
    "neural_codecs": 0.20,
}


_SKIP_WALK_DIRS = frozenset({
    ".cache", "__pycache__", "wandb", ".git", "audio", "flac",
    "flac_T", "flac_D", "flac_E", "ASVspoof2019_LA_eval", "ASVspoof2019_LA_dev", "ASVspoof2019_LA_train",
})


def _iter_mount_roots(base: Path) -> list[Path]:
    """Return candidate dataset/work directories under ``base`` without traversing deep audio folders."""
    roots = [base]
    if not base.is_dir():
        return roots
    for child in sorted(base.iterdir()):
        if not child.is_dir() or child.name in _SKIP_WALK_DIRS or child.name.startswith("."):
            continue
        if child.name == "datasets":
            for owner in sorted(child.iterdir()):
                if not owner.is_dir() or owner.name.startswith("."):
                    continue
                for slug in sorted(owner.iterdir()):
                    if slug.is_dir() and not slug.name.startswith("."):
                        roots.append(slug)
        else:
            roots.append(child)
    return roots


def discover_input_file(explicit: str | Path | None, names: tuple[str, ...], input_root: str | Path = "/kaggle/input") -> Path | None:
    if explicit is not None and str(explicit).strip():
        p = Path(explicit)
        if p.is_file():
            return p.resolve()
        cand = Path(input_root) / str(explicit)
        if cand.is_file():
            return cand.resolve()
    roots = [Path(input_root), REPO_ROOT]
    for base in roots:
        if not base.exists():
            continue
        for mroot in _iter_mount_roots(base):
            for name in names:
                for sub in (mroot / name, mroot / "production" / name):
                    if sub.is_file():
                        return sub.resolve()
        base_depth = len(base.resolve().parts)
        for cur, dirs, files in os.walk(base, followlinks=True):
            dirs[:] = [d for d in dirs if d not in _SKIP_WALK_DIRS]
            if len(Path(cur).resolve().parts) - base_depth > 5:
                dirs[:] = []
            fset = set(files)
            for name in names:
                if Path(name).name in fset and (Path(cur) / Path(name).name).is_file():
                    if "/" in name:
                        cand = base / name
                        if cand.is_file():
                            return cand.resolve()
                    return (Path(cur) / Path(name).name).resolve()
    return None


def discover_dir_with_anchor(
    explicit: str | Path | None,
    anchor_file: str,
    input_root: str | Path = "/kaggle/input",
    *,
    parent_levels: int = 1,
) -> Path | None:
    if explicit is not None and str(explicit).strip():
        p = Path(explicit)
        if p.is_dir():
            return p.resolve()
    for base in (Path(input_root), REPO_ROOT):
        if not base.is_dir():
            continue
        for mroot in _iter_mount_roots(base):
            for sub in (
                mroot,
                mroot / "flac_T",
                mroot / "ASVspoof2019_LA_cm_protocols",
                mroot / "LA" / "ASVspoof2019_LA_cm_protocols",
                mroot / "production",
            ):
                if (sub / anchor_file).is_file():
                    out = sub.resolve()
                    for _ in range(max(0, parent_levels - 1)):
                        out = out.parent
                    return out
        base_depth = len(base.resolve().parts)
        for cur, dirs, files in os.walk(base, followlinks=True):
            dirs[:] = [d for d in dirs if d not in _SKIP_WALK_DIRS]
            if len(Path(cur).resolve().parts) - base_depth > 6:
                dirs[:] = []
            if anchor_file in files:
                out = Path(cur).resolve()
                for _ in range(max(0, parent_levels - 1)):
                    out = out.parent
                return out
    return None


def _resolve_bank_shard_path(shard_rel: str, bank_dir: Path) -> Path:
    rel = str(shard_rel).strip()
    base = Path(rel).name
    cands = [
        bank_dir / rel,
        bank_dir / f"{rel}.bin",
        bank_dir / base,
        bank_dir / f"{base}.bin",
        bank_dir / "shards" / base,
        bank_dir / "shards" / f"{base}.bin",
    ]
    for c in cands:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError(f"Could not resolve shard {shard_rel!r} inside {bank_dir}")


def _resolve_unique_shards(series: pd.Series, bank_dir: Path) -> list[str]:
    """Resolve each distinct shard string once to avoid per-row FUSE stat RPCs."""
    mapping = {sp: str(_resolve_bank_shard_path(sp, bank_dir)) for sp in series.astype(str).unique()}
    return [mapping[sp] for sp in series.astype(str)]


def _verify_bank_report(bank_dir: Path, name: str) -> None:
    vr = bank_dir / "verify_report.json"
    if not vr.is_file():
        raise FileNotFoundError(f"Verified bank {name} missing verify_report.json under {bank_dir}")
    data = json.loads(vr.read_text())
    if data.get("status") != "verified":
        raise ValueError(f"Bank {name} is not verified: {data}")
    if int(data.get("banned_codecs", 0)) != 0 or int(data.get("sealed_overlap", 0)) != 0:
        raise ValueError(f"Bank {name} failed safety counters: {data}")


def load_asvspoof5_train_roots(index_path: Path, flac_dir: Path) -> pd.DataFrame:
    df = pd.read_parquet(index_path).copy()
    if "partition" in df.columns:
        parts = set(df["partition"].astype(str).unique())
        if parts != {"train"}:
            raise ValueError(f"ASV5 train index contains non-train partitions: {sorted(parts)}")
    df["utt_id"] = df["utt_id"].astype(str)
    df["speaker_id"] = df["speaker_id"].astype(str)
    df["attack_id"] = df["attack_id"].fillna("").astype(str)
    df["label"] = df["label"].astype(int)
    df = df.loc[~df["utt_id"].isin(CORRUPT_ASVSPOOF5_TRAIN_ROOTS)].reset_index(drop=True)
    fnames = df["filename"].astype(str) if "filename" in df.columns else (df["utt_id"] + ".flac")
    flac_root = str(flac_dir.resolve())
    df["path"] = [f"{flac_root}/{fn}" for fn in fnames]
    df["shard_path"] = ""
    df["byte_offset"] = 0
    df["byte_length"] = 0
    df["corpus"] = "asv5"
    df["bank_tag"] = "clean_root"
    df["codec_family"] = "clean"
    df["codec_q"] = 0
    df["raw_utt_id"] = df["utt_id"]
    df["raw_speaker_id"] = df["speaker_id"]
    return df


def _parse_dfadd_meta(audio_name: str, label_raw: Any) -> tuple[str, str, int]:
    name = str(audio_name).strip()
    lbl_tok = str(label_raw).strip().lower()
    if lbl_tok in {"0", "bonafide", "bona_fide", "bona-fide", "real"}:
        lbl = 0
    elif lbl_tok in {"1", "spoof", "spoofed", "fake"}:
        lbl = 1
    else:
        raise ValueError(f"Unsupported DFADD label {label_raw!r} for {audio_name!r}")

    stem = Path(name).stem
    m_vctk = re.search(r"(p\d{3,4})_\d+", stem)
    spk = m_vctk.group(1) if m_vctk else stem.split("_")[0]
    if lbl == 0:
        return "dfadd_bf", f"dfadd:{spk}", 0

    m_suffix = re.match(r"^p\d{3,4}_\d+_(.+)$", stem)
    if m_suffix:
        gen = m_suffix.group(1)
    elif m_vctk and m_vctk.start() > 0:
        gen = stem[: m_vctk.start()].rstrip("_-") or "dfadd_spoof"
    else:
        gen = stem.split("_")[0] if "_" in stem else "dfadd_spoof"
    return f"dfadd:{gen}", f"dfadd:{spk}", 1


def prepare_dfadd_local_cache(
    dfadd_dir: Path,
    cache_dir: Path = Path("/tmp/v16_dfadd"),
    *,
    target_per_class: int = 12000,
    rank: int = 0,
    world_size: int = 1,
    seed: int = 2026,
) -> pd.DataFrame:
    """Rank-0 sequential Parquet extractor packing balanced DFADD train clips into /tmp uncompressed tar."""
    cache_dir = Path(cache_dir)
    idx_path = cache_dir / "dfadd_index.parquet"
    ready_path = cache_dir / "READY"

    if rank == 0 and not ready_path.is_file():
        parquets = sorted(p for p in Path(dfadd_dir).rglob("*.parquet") if p.is_file())
        if not parquets:
            raise FileNotFoundError(f"No parquet files found in DFADD dir {dfadd_dir}")
        bad_splits = [p.name for p in parquets if not p.name.startswith("train-")]
        # Only inspect train-* files; refuse if directory exclusively lacks train-* or enforce strict filter
        train_pqs = sorted(p for p in parquets if p.name.startswith("train-"))
        if not train_pqs:
            raise ValueError(f"No train-*.parquet shards found in {dfadd_dir}; found {bad_splits[:5]}")

        candidates: list[tuple[int, int, int, str, int, str, str, str]] = []
        skipped_non_train = 0
        for f_idx, pq_path in enumerate(train_pqs):
            pf = pq.ParquetFile(pq_path)
            for rg_idx in range(pf.metadata.num_row_groups):
                tbl = pf.read_row_group(rg_idx, columns=["audio_name", "split", "label"]).to_pydict()
                names = tbl["audio_name"]
                splits = tbl["split"]
                labels = tbl["label"]
                for row_in_rg, (aname, sp, lbl_raw) in enumerate(zip(names, splits, labels)):
                    if str(sp).strip().lower() != "train":
                        skipped_non_train += 1
                        continue
                    if is_banned_generator(aname):
                        continue
                    atk, spk, lbl = _parse_dfadd_meta(aname, lbl_raw)
                    candidates.append((f_idx, rg_idx, row_in_rg, str(aname), lbl, atk, spk, f"dfadd:{aname}"))

        rng = np.random.default_rng(seed)
        selected_keys: set[tuple[int, int, int]] = set()
        for lbl_val in (0, 1):
            by_atk: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
            for rec in candidates:
                if rec[4] == lbl_val:
                    by_atk[rec[5]].append((rec[0], rec[1], rec[2]))
            if not by_atk:
                raise RuntimeError(f"DFADD has no train rows for label={lbl_val}")
            per_grp = max(1, math.ceil(int(target_per_class) / len(by_atk)))
            picked: list[tuple[int, int, int]] = []
            for atk in sorted(by_atk):
                pool = by_atk[atk]
                idx = rng.permutation(len(pool))[:per_grp]
                picked.extend(pool[int(i)] for i in idx.tolist())
            if len(picked) > int(target_per_class):
                sub = rng.permutation(len(picked))[: int(target_per_class)]
                picked = [picked[int(i)] for i in sub.tolist()]
            selected_keys.update(picked)

        grouped: dict[tuple[int, int], set[int]] = defaultdict(set)
        for f_idx, rg_idx, r_idx in selected_keys:
            grouped[(f_idx, rg_idx)].add(r_idx)

        cache_dir.mkdir(parents=True, exist_ok=True)
        writer = TarShardWriter(cache_dir / "shards", "dfadd", base_dir=cache_dir)
        rows = []
        seen_uids: set[str] = set()
        try:
            for (f_idx, rg_idx) in sorted(grouped):
                want_rows = grouped[(f_idx, rg_idx)]
                pf = pq.ParquetFile(train_pqs[f_idx])
                tbl = pf.read_row_group(rg_idx, columns=["audio", "audio_name", "split", "label"]).to_pydict()
                for r_idx in sorted(want_rows):
                    aname = str(tbl["audio_name"][r_idx]).strip()
                    atk, spk, lbl = _parse_dfadd_meta(aname, tbl["label"][r_idx])
                    raw_audio = tbl["audio"][r_idx]
                    raw_bytes = raw_audio["bytes"] if isinstance(raw_audio, dict) else raw_audio
                    if not raw_bytes:
                        continue
                    try:
                        arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
                    except Exception:
                        continue
                    if arr.ndim == 2:
                        arr = arr.mean(axis=1)
                    if int(sr) != SAMPLE_RATE:
                        arr = AF.resample(torch.from_numpy(arr), int(sr), SAMPLE_RATE).numpy()
                    arr = np.clip(arr.astype(np.float32), -0.99, 0.99)
                    if len(arr) < SAMPLE_RATE // 4 or not np.isfinite(arr).all():
                        continue
                    uid = f"dfadd:{aname}"
                    if uid in seen_uids:
                        uid = f"{uid}_{f_idx}_{rg_idx}_{r_idx}"
                    seen_uids.add(uid)
                    buf = io.BytesIO()
                    sf.write(buf, arr, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
                    payload = buf.getvalue()
                    sp_rel, off, blen = writer.add_bytes(f"{uid}.flac", payload)
                    rows.append({
                        "utt_id": uid,
                        "speaker_id": spk,
                        "label": lbl,
                        "attack_id": atk,
                        "corpus": "dfadd",
                        "bank_tag": "clean_root",
                        "codec_family": "clean",
                        "codec_q": 0,
                        "path": "",
                        "shard_path": str((cache_dir / sp_rel).resolve()),
                        "byte_offset": int(off),
                        "byte_length": int(blen),
                        "num_frames": int(len(arr)),
                        "sample_rate": SAMPLE_RATE,
                        "duration_sec": float(len(arr) / SAMPLE_RATE),
                        "raw_utt_id": aname,
                        "raw_speaker_id": spk.split(":", 1)[1],
                    })
        finally:
            writer.close()

        df_out = pd.DataFrame(rows).sort_values(["utt_id"]).reset_index(drop=True)
        df_out.to_parquet(idx_path, index=False)
        gen_counts = df_out["attack_id"].value_counts().to_dict() if not df_out.empty else {}
        atomic_write_json(
            ready_path,
            {
                "rows": int(len(df_out)),
                "n_bf": int((df_out["label"] == 0).sum()),
                "n_spoof": int((df_out["label"] == 1).sum()),
                "skipped_non_train": int(skipped_non_train),
                "generators": gen_counts,
            },
        )
        print(
            f"[DFADD] packed {len(df_out)} clips (BF={(df_out['label']==0).sum()}, "
            f"Spoof={(df_out['label']==1).sum()}, skipped_non_train={skipped_non_train}, "
            f"generators={sorted(gen_counts)}) -> {cache_dir}",
            flush=True,
        )

    if world_size > 1 and dist.is_initialized():
        dist.barrier()
    return pd.read_parquet(idx_path)


def load_dfadd_ext_bank(dfadd_bank_dir: Path) -> pd.DataFrame:
    dfadd_bank_dir = Path(dfadd_bank_dir).resolve()
    _verify_bank_report(dfadd_bank_dir, "v16-ext-dfadd-train")
    pq_path = dfadd_bank_dir / "ext_dfadd_shards.parquet"
    df = pd.read_parquet(pq_path).copy()
    if df["attack_id"].map(is_banned_generator).any():
        bad = df.loc[df["attack_id"].map(is_banned_generator), "attack_id"].unique().tolist()
        raise ValueError(f"Banned generator found in DFADD bank: {bad[:5]}")
    if df["codec_family"].astype(str).isin(BANNED_TRAIN_CODECS).any():
        raise ValueError("Banned codec found in DFADD bank")
    df["utt_id"] = df["utt_id"].astype(str)
    df["speaker_id"] = df["speaker_id"].astype(str)
    df["attack_id"] = df["attack_id"].astype(str)
    df["label"] = df["label"].astype(int)
    df["shard_path"] = _resolve_unique_shards(df["shard_path"], dfadd_bank_dir)
    df["path"] = ""
    df["corpus"] = "dfadd"
    df["bank_tag"] = "clean_root"
    if "raw_utt_id" not in df.columns:
        df["raw_utt_id"] = df["utt_id"].astype(str)
    if "raw_speaker_id" not in df.columns:
        df["raw_speaker_id"] = df["speaker_id"].astype(str).map(lambda s: s.split(":", 1)[1] if ":" in s else s)
    return df


def load_asv19_la_train(la_root: Path, *, has_dfadd_bf: bool = False) -> pd.DataFrame:
    la_root = Path(la_root).resolve()
    proto: Path | None = None
    flac_parent: Path | None = None
    probe_roots = [la_root, la_root / "LA", la_root / "LA" / "LA"]
    for base in probe_roots:
        p_cand = base / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.train.trn.txt"
        if proto is None and p_cand.is_file():
            proto = p_cand
        d_cand = base / "ASVspoof2019_LA_train"
        if flac_parent is None and (d_cand / "flac").is_dir():
            flac_parent = d_cand
    if proto is None or flac_parent is None:
        # Bounded depth<=3 walk skipping huge audio/flac trees on GCS FUSE
        for dirpath, dirnames, filenames in os.walk(la_root):
            dp = Path(dirpath)
            rel_parts = dp.relative_to(la_root).parts if dp != la_root else ()
            if proto is None and "ASVspoof2019.LA.cm.train.trn.txt" in filenames:
                proto = dp / "ASVspoof2019.LA.cm.train.trn.txt"
            if flac_parent is None and dp.name == "ASVspoof2019_LA_train" and "flac" in dirnames:
                flac_parent = dp
            if proto is not None and flac_parent is not None:
                break
            if len(rel_parts) >= 3:
                dirnames[:] = []
            else:
                dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_WALK_DIRS and not d.startswith("."))
    if proto is None or not Path(proto).is_file():
        raise FileNotFoundError(f"Missing ASVspoof2019.LA.cm.train.trn.txt under {la_root}")
    if flac_parent is None or not (flac_parent / "flac").is_dir():
        raise FileNotFoundError(f"Missing ASVspoof2019_LA_train/flac under {la_root}")
    flac_dir = flac_parent / "flac"
    flac_root = str(flac_dir.resolve())
    existing_flacs = set(os.listdir(flac_dir))

    rows = []
    for line in proto.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        spk, uid, _, atk, key = parts[:5]
        if not uid.startswith("LA_T_"):
            raise ValueError(f"ASV19-LA non-train utterance in train protocol: {uid!r}")
        lbl = 0 if key == "bonafide" else 1
        # Deduplicate shared VCTK bona fide when DFADD VCTK bona fide is active
        if has_dfadd_bf and lbl == 0:
            continue
        fname = f"{uid}.flac"
        if fname not in existing_flacs:
            raise FileNotFoundError(f"Missing ASV19-LA train audio {flac_dir / fname}")
        rows.append({
            "utt_id": f"asv19la:{uid}",
            "speaker_id": f"asv19la:{spk}",
            "label": lbl,
            "attack_id": "asv19_bf" if lbl == 0 else f"asv19:{atk}",
            "corpus": "asv19la",
            "bank_tag": "clean_root",
            "codec_family": "clean",
            "codec_q": 0,
            "path": f"{flac_root}/{fname}",
            "shard_path": "",
            "byte_offset": 0,
            "byte_length": 0,
            "num_frames": 0,
            "sample_rate": SAMPLE_RATE,
            "duration_sec": 0.0,
            "raw_utt_id": uid,
            "raw_speaker_id": spk,
        })
    return pd.DataFrame(rows)


def load_mlaad_ext_bank(mlaad_dir: Path) -> pd.DataFrame:
    mlaad_dir = Path(mlaad_dir).resolve()
    _verify_bank_report(mlaad_dir, "v16-ext-mlaad-en-vc")
    pq_path = mlaad_dir / "ext_mlaad_shards.parquet"
    df = pd.read_parquet(pq_path).copy()
    if df["attack_id"].map(is_banned_generator).any():
        bad = df.loc[df["attack_id"].map(is_banned_generator), "attack_id"].unique().tolist()
        raise ValueError(f"Banned generator found in MLAAD bank: {bad[:5]}")
    if df["codec_family"].astype(str).isin(BANNED_TRAIN_CODECS).any():
        raise ValueError("Banned codec found in MLAAD bank")
    df["shard_path"] = _resolve_unique_shards(df["shard_path"], mlaad_dir)
    df["path"] = ""
    df["corpus"] = "mlaad_en"
    df["bank_tag"] = "clean_root"
    df["raw_utt_id"] = df["utt_id"].astype(str)
    df["raw_speaker_id"] = df["speaker_id"].astype(str)
    return df


def load_verified_codec_bank(bank_dir: Path, *, bank_tag: str) -> pd.DataFrame:
    bank_dir = Path(bank_dir).resolve()
    _verify_bank_report(bank_dir, bank_tag)
    pq_path = bank_dir / "train_codec_shards.parquet"
    df = pd.read_parquet(pq_path).copy()
    bad_codecs = set(df["codec_family"].astype(str)) & set(BANNED_TRAIN_CODECS)
    if bad_codecs:
        raise ValueError(f"Banned training codec(s) {sorted(bad_codecs)} found in {bank_tag}")
    df["utt_id"] = df["utt_id"].astype(str)
    df["speaker_id"] = df["speaker_id"].astype(str)
    df["attack_id"] = df["attack_id"].fillna("").astype(str)
    df["label"] = df["label"].astype(int)
    df = df.loc[~df["utt_id"].isin(CORRUPT_ASVSPOOF5_TRAIN_ROOTS)].reset_index(drop=True)
    df["shard_path"] = _resolve_unique_shards(df["shard_path"], bank_dir)
    df["path"] = ""
    df["corpus"] = "asv5_cached"
    df["bank_tag"] = str(bank_tag)
    df["raw_utt_id"] = df["utt_id"]
    df["raw_speaker_id"] = df["speaker_id"]
    return df


def run_gate_a_leakage_audit(
    frames: list[pd.DataFrame],
    *,
    dev_split_path: Path = DEV_SPLIT_PATH,
    dev_clean_index_path: Path | None = None,
) -> dict:
    """Fail-closed Gate A audit for zero dev/sealed utt_id & speaker_id overlap and zero banned codecs/generators."""
    dev_spks: set[str] = set()
    dev_utts: set[str] = set()
    if dev_split_path.is_file():
        raw = json.loads(dev_split_path.read_text())
        panel = raw.get("dev_2400_panel", {})
        if isinstance(panel, dict):
            dev_utts |= set(map(str, panel.keys()))
            dev_spks |= set(map(str, panel.values()))
        dev_utts |= set(map(str, raw.get("dev_ckpt_partition_utterance_ids", [])))
        dev_utts |= set(map(str, raw.get("dev_ckpt_panel_utts", [])))
        dev_spks |= set(map(str, raw.get("dev_ckpt_panel_speakers", [])))
        for fv in raw.get("dev_cal_folds", {}).values():
            dev_spks |= set(map(str, fv.get("speaker_ids", [])))
            dev_utts |= set(map(str, fv.get("utterance_ids", [])))
            dev_utts |= set(map(str, fv.get("utt_ids", [])))
    if dev_clean_index_path and Path(dev_clean_index_path).is_file():
        dci = pd.read_parquet(dev_clean_index_path, columns=["utt_id", "speaker_id"])
        dev_utts |= set(dci["utt_id"].astype(str))
        dev_spks |= set(dci["speaker_id"].astype(str))

    sealed_utts = set(dev_utts)
    sealed_spks = set(dev_spks)
    try:
        loaded = load_sealed_ids_and_speakers()
        sealed_utts |= set(loaded.get("dev_utts", ())) | set(loaded.get("eval_utts", ())) | set(loaded.get("itw_utts", ()))
        sealed_spks |= set(loaded.get("dev_spks", ())) | set(loaded.get("eval_spks", ())) | set(loaded.get("itw_spks", ()))
    except FileNotFoundError:
        pass
    for p in (F1_MANIFEST_PATH, F2_MANIFEST_PATH, ITW_MANIFEST_PATH):
        if p.is_file():
            mf = pd.read_csv(p, usecols=lambda c: c in {"utt_id", "utterance_id", "utt", "speaker_id", "speaker", "speaker_key", "spk"})
            for col in ("utt_id", "utterance_id", "utt"):
                if col in mf:
                    sealed_utts |= set(mf[col].dropna().astype(str).str.strip())
            for col in ("speaker_id", "speaker", "speaker_key", "spk"):
                if col in mf:
                    sealed_spks |= set(mf[col].dropna().astype(str).str.strip())

    all_df = pd.concat(frames, ignore_index=True)
    train_utts = set(all_df["utt_id"].astype(str)) | set(all_df["raw_utt_id"].astype(str))
    train_spks = set(all_df["speaker_id"].astype(str)) | set(all_df["raw_speaker_id"].astype(str))
    utt_overlap = train_utts & sealed_utts
    spk_overlap = train_spks & sealed_spks
    if utt_overlap:
        raise RuntimeError(f"GATE A FAIL: {len(utt_overlap)} utterance IDs overlap dev/sealed: {sorted(utt_overlap)[:5]}")
    if spk_overlap:
        raise RuntimeError(f"GATE A FAIL: {len(spk_overlap)} speaker IDs overlap dev/sealed: {sorted(spk_overlap)[:5]}")

    codecs = set(all_df["codec_family"].astype(str))
    bad_codecs = codecs & set(BANNED_TRAIN_CODECS)
    if bad_codecs:
        raise RuntimeError(f"GATE A FAIL: banned codec_family present: {sorted(bad_codecs)}")
    ext_rows = all_df.loc[all_df["corpus"].isin(["dfadd", "mlaad_en"])]
    if not ext_rows.empty and ext_rows["attack_id"].map(is_banned_generator).any():
        bad_gens = ext_rows.loc[ext_rows["attack_id"].map(is_banned_generator), "attack_id"].unique().tolist()
        raise RuntimeError(f"GATE A FAIL: banned generator present: {bad_gens[:5]}")

    return {
        "gate_a": "PASS",
        "total_index_rows": int(len(all_df)),
        "dev_sealed_utt_ref_count": int(len(sealed_utts)),
        "dev_sealed_spk_ref_count": int(len(sealed_spks)),
        "utt_overlap": 0,
        "speaker_overlap": 0,
        "banned_codecs": 0,
        "banned_generators": 0,
    }


def _cycle_indices(pool: np.ndarray, n: int, epoch: int, seed: int, stream: int) -> list[int]:
    if n <= 0 or len(pool) == 0:
        return []
    start = epoch * n
    out: list[int] = []
    while len(out) < n:
        cyc = start // len(pool)
        pos = start % len(pool)
        rng = np.random.default_rng(seed + 100_003 * stream + cyc)
        perm = rng.permutation(pool)
        take = min(n - len(out), len(pool) - pos)
        out.extend(perm[pos : pos + take].tolist())
        start += take
    return out


def _alloc_counts(total: int, weights: dict[str, float]) -> dict[str, int]:
    keys = [k for k, w in weights.items() if w > 0]
    if not keys or total <= 0:
        return {k: 0 for k in keys}
    wsum = sum(weights[k] for k in keys)
    raw = {k: total * (weights[k] / wsum) for k in keys}
    out = {k: int(math.floor(raw[k])) for k in keys}
    rem = total - sum(out.values())
    for k in sorted(keys, key=lambda x: -(raw[x] - out[x]))[:rem]:
        out[k] += 1
    return out


class V16StratifiedViewSampler(Sampler):
    """Class-symmetric (view -> corpus/bank -> attack/codec) stratified epoch sampler."""

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        draws_per_class: int = 24000,
        view_probs: tuple[float, float, float] = (0.40, 0.25, 0.35),
        corpus_weights: dict[str, float] = CORPUS_WEIGHTS,
        bank_weights: dict[str, float] = BANK_WEIGHTS,
        seed: int = 1337,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.draws_per_class = int(draws_per_class)
        vp = tuple(float(v) for v in view_probs)
        if len(vp) != 3 or not math.isclose(sum(vp), 1.0, abs_tol=1e-4):
            raise ValueError(f"view_probs must sum to 1.0, got {vp}")
        self.view_probs = vp
        self.corpus_weights = dict(corpus_weights)
        self.bank_weights = dict(bank_weights)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.epoch = 0

        self._build_pools()

    def _build_pools(self) -> None:
        lbls = self.df["label"].to_numpy()
        corpora = self.df["corpus"].astype(str).to_numpy()
        banks = self.df["bank_tag"].astype(str).to_numpy()
        atks = self.df["attack_id"].astype(str).to_numpy()
        fams = self.df["codec_family"].astype(str).to_numpy()
        qs = self.df["codec_q"].to_numpy()

        # Root pools keyed by (label, corpus) -> dict[attack_id, np.ndarray]
        self.root_pools: dict[tuple[int, str], dict[str, np.ndarray]] = {}
        for lbl in (0, 1):
            for corp in sorted(self.corpus_weights):
                mask = (lbls == lbl) & (corpora == corp)
                if not mask.any():
                    continue
                sub_idx = np.flatnonzero(mask)
                by_atk: dict[str, list[int]] = defaultdict(list)
                for idx in sub_idx.tolist():
                    by_atk[str(atks[idx])].append(int(idx))
                self.root_pools[(lbl, corp)] = {k: np.asarray(v, dtype=np.int64) for k, v in sorted(by_atk.items())}

        # Bank pools keyed by (label, bank_tag) -> dict[(codec_family, codec_q), np.ndarray]
        self.bank_pools: dict[tuple[int, str], dict[tuple[str, int], np.ndarray]] = {}
        for lbl in (0, 1):
            for btag in sorted(self.bank_weights):
                mask = (lbls == lbl) & (banks == btag)
                if not mask.any():
                    continue
                sub_idx = np.flatnonzero(mask)
                by_cq: dict[tuple[str, int], list[int]] = defaultdict(list)
                for idx in sub_idx.tolist():
                    by_cq[(str(fams[idx]), int(qs[idx]))].append(int(idx))
                self.bank_pools[(lbl, btag)] = {k: np.asarray(v, dtype=np.int64) for k, v in sorted(by_cq.items())}

        for lbl in (0, 1):
            if not any((lbl, c) in self.root_pools for c in self.corpus_weights):
                raise ValueError(f"No clean/live root pools available for label={lbl}")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        total = 2 * self.draws_per_class
        return (total + self.world_size - 1) // self.world_size

    def _plan_epoch_items(self) -> tuple[list[tuple[int, int]], dict[str, Any]]:
        items: list[tuple[int, int]] = []
        audit: dict[str, Any] = {
            "epoch": self.epoch,
            "by_class_view": defaultdict(int),
            "by_class_corpus": defaultdict(int),
            "by_class_bank": defaultdict(int),
        }
        stream = 1
        for lbl in (0, 1):
            have_banks = any((lbl, b) in self.bank_pools for b in self.bank_weights)
            v_weights = {
                "clean": self.view_probs[0],
                "live_aug": self.view_probs[1],
                "cached": self.view_probs[2] if have_banks else 0.0,
            }
            v_counts = _alloc_counts(self.draws_per_class, v_weights)

            # Root draws for clean & live_aug
            active_corp_w = {c: w for c, w in self.corpus_weights.items() if (lbl, c) in self.root_pools}
            for v_key, v_code in (("clean", VIEW_CLEAN), ("live_aug", VIEW_LIVE_AUG)):
                n_v = v_counts.get(v_key, 0)
                if n_v <= 0:
                    continue
                audit["by_class_view"][f"{lbl}:{v_key}"] += n_v
                corp_counts = _alloc_counts(n_v, active_corp_w)
                for corp, n_c in corp_counts.items():
                    if n_c <= 0:
                        continue
                    audit["by_class_corpus"][f"{lbl}:{corp}"] += n_c
                    strata = self.root_pools[(lbl, corp)]
                    atk_counts = _alloc_counts(n_c, {a: 1.0 for a in strata})
                    for atk, n_a in atk_counts.items():
                        stream += 1
                        for row_idx in _cycle_indices(strata[atk], n_a, self.epoch, self.seed, stream):
                            items.append((row_idx, v_code))

            # Cached draws
            n_cached = v_counts.get("cached", 0)
            if n_cached > 0:
                audit["by_class_view"][f"{lbl}:cached"] += n_cached
                active_bank_w = {b: w for b, w in self.bank_weights.items() if (lbl, b) in self.bank_pools}
                bank_counts = _alloc_counts(n_cached, active_bank_w)
                for btag, n_b in bank_counts.items():
                    if n_b <= 0:
                        continue
                    audit["by_class_bank"][f"{lbl}:{btag}"] += n_b
                    strata = self.bank_pools[(lbl, btag)]
                    cq_counts = _alloc_counts(n_b, {str(i): 1.0 for i in range(len(strata))})
                    strata_items = list(strata.items())
                    for s_i_str, n_cq in cq_counts.items():
                        _, pool = strata_items[int(s_i_str)]
                        stream += 1
                        for row_idx in _cycle_indices(pool, n_cq, self.epoch, self.seed, stream):
                            items.append((row_idx, VIEW_CACHED))

        rng = np.random.default_rng(self.seed + 7919 * self.epoch)
        order = rng.permutation(len(items))
        ordered = [items[int(i)] for i in order.tolist()]
        clean_audit = {k: dict(v) for k, v in audit.items() if isinstance(v, defaultdict)}
        clean_audit["epoch"] = self.epoch
        clean_audit["total_planned"] = len(ordered)
        return ordered, clean_audit

    def describe_epoch(self, epoch: int = 0) -> dict[str, Any]:
        old = self.epoch
        self.epoch = int(epoch)
        try:
            _, audit = self._plan_epoch_items()
        finally:
            self.epoch = old
        return audit

    def __iter__(self):
        ordered, _ = self._plan_epoch_items()
        return iter(ordered[self.rank :: self.world_size])


class V16TrainDataset(Dataset):
    """Reads fixed 4s clean/live_aug/cached items with optional crop-aligned clean partner."""

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        short_policy: str = "xfa",
        paired_kl_frac: float = 0.0,
        jitter_silence: bool = False,
        seed: int = 1337,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.short_policy = str(short_policy)
        self.paired_kl_frac = float(paired_kl_frac)
        self.jitter_silence = bool(jitter_silence)
        self.seed = int(seed)

        self.utt_ids = self.df["utt_id"].astype(str).tolist()
        self.labels = self.df["label"].astype(int).tolist()
        self.paths = self.df["path"].fillna("").astype(str).tolist()
        self.shards = self.df["shard_path"].fillna("").astype(str).tolist()
        self.offsets = self.df["byte_offset"].fillna(0).astype(int).tolist()
        self.lengths = self.df["byte_length"].fillna(0).astype(int).tolist()
        self.num_frames = self.df["num_frames"].fillna(0).astype(int).tolist()
        self.srs = self.df["sample_rate"].fillna(SAMPLE_RATE).astype(int).tolist()
        self.corpora = self.df["corpus"].astype(str).tolist()
        self.codec_families = self.df["codec_family"].astype(str).tolist()

        # Map ASV5 clean root utt_id -> row index so cached pairs can locate clean partner when paired_kl_frac > 0
        self.clean_root_by_utt: dict[str, int] = {}
        for i, (corp, uid) in enumerate(zip(self.corpora, self.utt_ids)):
            if corp == "asv5" and uid not in self.clean_root_by_utt:
                self.clean_root_by_utt[uid] = i

    def __len__(self) -> int:
        return len(self.df)

    def _read_row(self, row_idx: int, *, rng: random.Random | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        sp = self.shards[row_idx]
        if sp:
            return IndexedAudioReader.read_window(
                shard_path=sp,
                byte_offset=self.offsets[row_idx],
                byte_length=self.lengths[row_idx],
                clip_samples=CLIP_SAMPLES,
                train=True,
                short_policy=self.short_policy,
                jitter_silence=self.jitter_silence,
                rng=rng,
            )
        return IndexedAudioReader.read_window(
            path=self.paths[row_idx],
            num_frames=self.num_frames[row_idx],
            samplerate=self.srs[row_idx],
            clip_samples=CLIP_SAMPLES,
            train=True,
            short_policy=self.short_policy,
            jitter_silence=self.jitter_silence,
            rng=rng,
        )

    def __getitem__(self, item: tuple[int, int]) -> dict[str, Any]:
        row_idx, view_code = int(item[0]), int(item[1])
        want_pair = bool(self.paired_kl_frac > 0.0 and view_code != VIEW_CLEAN and random.random() < self.paired_kl_frac)
        crop_seed = random.randint(0, 2**31 - 1) if want_pair else None
        w, m = self._read_row(row_idx, rng=(random.Random(crop_seed) if crop_seed is not None else None))
        pair_w = w
        pair_m = m
        has_pair = False
        if want_pair:
            if view_code == VIEW_LIVE_AUG:
                # Exact pre-aug waveform already in memory!
                has_pair = True
            elif view_code == VIEW_CACHED:
                clean_idx = self.clean_root_by_utt.get(self.utt_ids[row_idx])
                if clean_idx is not None:
                    pair_w, pair_m = self._read_row(clean_idx, rng=random.Random(crop_seed))
                    has_pair = True
        return {
            "wave": w,
            "mask": m,
            "pair_wave": pair_w,
            "pair_mask": pair_m,
            "has_pair": bool(has_pair),
            "label": int(self.labels[row_idx]),
            "view_code": view_code,
        }


class V16SingleTransformGpuAug(nn.Module):
    """Applies EXACTLY ONE transform per live_aug slot; zero aug on clean/cached."""

    MODES = ("rir", "musan", "rawboost", "voip_bp")

    def __init__(
        self,
        *,
        rir_bank: torch.Tensor | None = None,
        musan_bank: torch.Tensor | None = None,
        musan_snr_min: float = 10.0,
        musan_snr_max: float = 25.0,
    ) -> None:
        super().__init__()
        self.pipe = GpuAugmentPipeline(
            rir_bank=rir_bank,
            musan_bank=musan_bank,
            p_rawboost=0.0,
            p_rir=0.0,
            p_musan=0.0,
            p_voip_bt=0.0,
            p_compound_rir_musan_bt=0.0,
            musan_snr_min=float(musan_snr_min),
            musan_snr_max=float(musan_snr_max),
        )

    @torch.no_grad()
    def forward(
        self,
        waves: torch.Tensor,
        view_codes: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, int]]:
        out = waves.clone()
        live_idx = torch.nonzero(view_codes == VIEW_LIVE_AUG, as_tuple=False).flatten()
        counts = {m: 0 for m in self.MODES}
        if live_idx.numel() == 0:
            if mask is not None:
                out = out * mask.float()
            return out, counts

        has_rir = self.pipe.rir_bank.numel() > 0
        has_musan = self.pipe.musan_bank.numel() > 0
        allowed = [
            mode for mode, ok in (("rir", has_rir), ("musan", has_musan), ("rawboost", True), ("voip_bp", True)) if ok
        ]
        # Assign EXACTLY ONE transform per live_aug row
        choices = torch.randint(0, len(allowed), (live_idx.numel(),), device=waves.device)
        for slot_i, mode in enumerate(allowed):
            sub_idx = live_idx[choices == slot_i]
            if sub_idx.numel() == 0:
                continue
            counts[mode] = int(sub_idx.numel())
            sub = out[sub_idx]
            all_active = torch.ones(sub.shape[0], dtype=torch.bool, device=sub.device)
            if mode == "rir":
                proc = self.pipe.apply_batched_rir(sub, all_active)
            elif mode == "musan":
                proc = self.pipe.apply_batched_musan(sub, all_active)
            elif mode == "rawboost":
                rb_choice = int(torch.randint(0, 3, (1,)).item())
                if rb_choice == 0:
                    proc = self.pipe.apply_rawboost_isd(sub)
                elif rb_choice == 1:
                    proc = self.pipe.apply_rawboost_lnl(sub)
                else:
                    proc = self.pipe.apply_rawboost_ssi(sub)
                proc = _match_rms(sub, proc)
            elif mode == "voip_bp":
                sub_nb = AF.resample(sub, SAMPLE_RATE, 8000)
                sub_wb = AF.resample(sub_nb, 8000, SAMPLE_RATE)
                if sub_wb.shape[-1] < sub.shape[-1]:
                    sub_wb = torch.nn.functional.pad(sub_wb, (0, sub.shape[-1] - sub_wb.shape[-1]))
                else:
                    sub_wb = sub_wb[..., : sub.shape[-1]]
                proc = self.pipe.apply_voip_bandpass(sub_wb, all_active)
            else:
                raise ValueError(mode)
            out[sub_idx] = torch.clamp(proc, -1.0, 1.0)
        if mask is not None:
            out = out * mask.float()
        return out, counts


class V16V14GpuAug(nn.Module):
    """V14 GpuAugmentPipeline wrapper for live_aug rows plus optional GPU aug on cached codec rows."""

    def __init__(
        self,
        *,
        rir_bank: torch.Tensor | None = None,
        musan_bank: torch.Tensor | None = None,
        p_rawboost: float = 0.45,
        p_rir: float = 0.30,
        p_musan: float = 0.35,
        p_voip_bt: float = 0.15,
        p_compound_rir_musan_bt: float = 0.12,
        musan_snr_min: float = 5.0,
        musan_snr_max: float = 25.0,
        p_gpu_on_cached: float = 0.0,
    ) -> None:
        super().__init__()
        self.p_gpu_on_cached = float(p_gpu_on_cached)
        self.pipe = GpuAugmentPipeline(
            rir_bank=rir_bank,
            musan_bank=musan_bank,
            p_rawboost=float(p_rawboost),
            p_rir=float(p_rir),
            p_musan=float(p_musan),
            p_voip_bt=float(p_voip_bt),
            p_compound_rir_musan_bt=float(p_compound_rir_musan_bt),
            musan_snr_min=float(musan_snr_min),
            musan_snr_max=float(musan_snr_max),
        )

    @torch.no_grad()
    def forward(
        self,
        waves: torch.Tensor,
        view_codes: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, int]]:
        out = waves.clone()
        live_mask = view_codes == VIEW_LIVE_AUG
        cached_mask = (
            (view_codes == VIEW_CACHED) & (torch.rand(waves.shape[0], device=waves.device) < self.p_gpu_on_cached)
            if self.p_gpu_on_cached > 0.0
            else torch.zeros_like(live_mask)
        )
        apply_mask = live_mask | cached_mask
        counts = {
            "live_v14_gpu": int(live_mask.sum().item()),
            "cached_v14_gpu": int(cached_mask.sum().item()),
        }
        if apply_mask.any():
            aug_sub = self.pipe(out[apply_mask]).clamp(-1.0, 1.0)
            out[apply_mask] = aug_sub.to(dtype=out.dtype)
        if mask is not None:
            out = out * mask.float()
        return out, counts
