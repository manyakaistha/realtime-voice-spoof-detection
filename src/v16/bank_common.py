"""Shared leakage checks, balanced source selection, and shard verification for V16 local banks."""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tarfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import soundfile as sf

from src.v14.data_prep import TarShardWriter, _encode_flac_bytes
from src.v15.codec_bank import AUDIO_DIRS, DATA_ROOT, PROTOCOLS, SR, Source, read_protocol, read_source_flac, sha256_file, stable_hash

from .config import (
    BANNED_TRAIN_CODECS,
    CORRUPT_ASVSPOOF5_TRAIN_ROOTS,
    DEV_SPLIT_PATH,
    F1_MANIFEST_PATH,
    F2_MANIFEST_PATH,
    ITW_MANIFEST_PATH,
    REPO_ROOT,
)


def atomic_write_json(path: Path, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def load_sealed_ids_and_speakers() -> dict[str, set[str]]:
    """Collect every sealed dev/eval/ITW speaker and utterance ID for fail-closed leakage gates."""
    dev_split = json.loads(DEV_SPLIT_PATH.read_text())
    dev_utts = set(dev_split.get("dev_2400_panel", {}).keys())
    dev_spks = set(dev_split.get("dev_2400_panel", {}).values())
    for fold in dev_split.get("dev_cal_folds", {}).values():
        dev_utts.update(map(str, fold.get("utterance_ids", [])))
        dev_spks.update(map(str, fold.get("speaker_ids", [])))

    eval_utts: set[str] = set()
    eval_spks: set[str] = set()
    for p in (
        REPO_ROOT / "v8_kaggle_export/manifests/eval_manifest.csv",
        F1_MANIFEST_PATH,
        F2_MANIFEST_PATH,
    ):
        if p.is_file():
            df = pd.read_csv(p, dtype=str, keep_default_na=False)
            for col in ("utt_id", "utterance_id", "utt"):
                if col in df:
                    eval_utts.update(s for s in df[col].str.strip() if s)
            for col in ("speaker_id", "speaker", "spk"):
                if col in df:
                    eval_spks.update(s for s in df[col].str.strip() if s)

    itw_spks: set[str] = set()
    itw_utts: set[str] = set()
    if ITW_MANIFEST_PATH.is_file():
        itw = pd.read_csv(ITW_MANIFEST_PATH, dtype=str, keep_default_na=False)
        for col in ("speaker_id", "speaker", "speaker_key", "speaker_norm", "spk"):
            if col in itw:
                itw_spks.update(s for s in itw[col].str.strip().str.casefold() if s)
        for col in ("utt_id", "utterance_id", "utt", "file", "filename"):
            if col in itw:
                itw_utts.update(s for s in itw[col].str.strip().str.casefold() if s)

    return {
        "dev_utts": dev_utts,
        "dev_spks": dev_spks,
        "eval_utts": eval_utts,
        "eval_spks": eval_spks,
        "itw_spks": itw_spks,
        "itw_utts": itw_utts,
    }


def select_balanced_asvspoof5_train_pairs(
    count_per_class: int,
    *,
    seed: int = 2026,
    data_root: Path = DATA_ROOT,
    protocols_dir: Path | None = None,
    excluded_utts: Iterable[str] = CORRUPT_ASVSPOOF5_TRAIN_ROOTS,
) -> tuple[list[tuple[Source, Source]], dict[str, np.ndarray]]:
    """Select exact class-balanced (and attack-balanced A01-A08) ASVspoof 5 train roots."""
    protocols_dir = protocols_dir or (data_root / "protocols")
    sources = read_protocol(protocols_dir, "train")
    sealed = load_sealed_ids_and_speakers()
    excluded = set(excluded_utts)

    for src in sources.values():
        if src.speaker_id in sealed["dev_spks"] or src.speaker_id in sealed["eval_spks"]:
            raise RuntimeError(f"Train source speaker overlaps sealed dev/eval: {src.speaker_id}")
        if src.utt_id in sealed["dev_utts"] or src.utt_id in sealed["eval_utts"]:
            raise RuntimeError(f"Train source utterance overlaps sealed dev/eval: {src.utt_id}")

    pools = defaultdict(list)
    for src in sources.values():
        if src.utt_id in excluded:
            continue
        pools[(src.label, src.attack_id)].append(src)

    attacks = sorted(atk for lbl, atk in pools if lbl == 1)
    if len(attacks) != 8:
        raise RuntimeError(f"Expected 8 ASVspoof 5 train attacks A01-A08, got {attacks}")

    def ordered(label: int, attack: str):
        return sorted(
            pools[(label, attack)],
            key=lambda s: (stable_hash(seed, s.label, s.speaker_id, s.utt_id), s.utt_id),
        )

    bf_list = ordered(0, "bonafide")
    sp_iters = {atk: iter(ordered(1, atk)) for atk in attacks}
    chosen_bf: list[Source] = []
    chosen_sp: list[Source] = []
    waves: dict[str, np.ndarray] = {}

    for src in bf_list:
        if len(chosen_bf) >= count_per_class:
            break
        try:
            w = read_source_flac(data_root / AUDIO_DIRS["train"] / f"{src.utt_id}.flac")
        except ValueError:
            continue
        chosen_bf.append(src)
        waves[src.utt_id] = w

    idx = 0
    while len(chosen_sp) < count_per_class:
        atk = attacks[idx % len(attacks)]
        idx += 1
        src = next(sp_iters[atk], None)
        if src is None:
            raise RuntimeError(f"Exhausted attack pool {atk} before reaching {count_per_class}")
        try:
            w = read_source_flac(data_root / AUDIO_DIRS["train"] / f"{src.utt_id}.flac")
        except ValueError:
            continue
        chosen_sp.append(src)
        waves[src.utt_id] = w

    assert len(chosen_bf) == count_per_class and len(chosen_sp) == count_per_class
    return list(zip(chosen_bf, chosen_sp)), waves


def write_bank_row(
    writer: TarShardWriter,
    *,
    utt_id: str,
    speaker_id: str,
    label: int,
    attack_id: str,
    codec_family: str,
    codec_q: int,
    codec_name: str,
    actual_encoder: str,
    tool_version: str,
    target_kbps: float,
    observed_kbps: float,
    observed_bandwidth: str,
    sample_rate_enc: int,
    is_proxy: bool,
    wave: np.ndarray,
    extra: dict | None = None,
) -> dict:
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim != 1 or not len(wave) or not np.isfinite(wave).all() or np.max(np.abs(wave)) < 1.0 / 32768.0:
        raise ValueError(f"Invalid rendered waveform for {utt_id} / {codec_family}:{codec_q}")
    data = _encode_flac_bytes(wave.clip(-1.0, 1.0))
    safe_uid = re.sub(r"[^A-Za-z0-9._-]+", "_", utt_id)
    member_name = f"{safe_uid}_{codec_family}_{codec_q}.flac"
    shard, offset, length = writer.add_bytes(member_name, data)
    return {
        "utt_id": utt_id,
        "speaker_id": speaker_id,
        "label": int(label),
        "attack_id": str(attack_id),
        "codec_family": str(codec_family),
        "codec_q": int(codec_q),
        "mp3_q": 0,
        "encodec_q": 0,
        "codec_name": str(codec_name),
        "actual_encoder": str(actual_encoder),
        "tool_version": str(tool_version),
        "target_kbps": float(target_kbps),
        "observed_kbps": float(observed_kbps),
        "observed_bandwidth": str(observed_bandwidth),
        "sample_rate_enc": int(sample_rate_enc),
        "is_proxy": bool(is_proxy),
        "member_name": member_name,
        "output_sha256": hashlib.sha256(data).hexdigest(),
        "shard_path": shard,
        "byte_offset": int(offset),
        "byte_length": int(length),
        "num_frames": int(len(wave)),
        "sample_rate": SR,
        "duration_sec": float(len(wave) / SR),
        **(extra or {}),
    }


def finalize_and_verify_v16_bank(
    bank_dir: Path,
    parquet_name: str,
    *,
    require_symmetric: bool = True,
    n_decode_sample: int = 128,
    metadata: dict | None = None,
) -> dict:
    """Verify every shard tar header, byte SHA256, zero sealed-panel overlap, zero banned codecs, and sampled FLAC decode."""
    root = Path(bank_dir).resolve()
    table_path = root / parquet_name
    df = pd.read_parquet(table_path)
    if df.empty:
        raise RuntimeError(f"Empty index {table_path}")

    sealed = load_sealed_ids_and_speakers()
    utts = set(df["utt_id"].astype(str))
    spks = set(df["speaker_id"].astype(str))
    if utts & (sealed["dev_utts"] | sealed["eval_utts"]):
        raise RuntimeError("Bank utt_ids overlap dev/eval!")
    if spks & (sealed["dev_spks"] | sealed["eval_spks"]):
        raise RuntimeError("Bank speaker_ids overlap dev/eval!")
    for banned in BANNED_TRAIN_CODECS:
        if (df["codec_family"].astype(str).str.lower() == banned).any():
            raise RuntimeError(f"Forbidden held codec {banned!r} found in {table_path}")

    if require_symmetric:
        counts = df.groupby(["codec_family", "codec_q", "label"]).size().unstack(fill_value=0)
        for idx, row in counts.iterrows():
            if int(row.get(0, 0)) == 0 or int(row.get(0, 0)) != int(row.get(1, 0)):
                raise RuntimeError(f"Asymmetric class count at {idx}: {row.to_dict()}")

    # Verify every shard header, payload SHA256, and sample decoded audio
    descriptors: dict[str, int] = {}
    seen_offsets: set[tuple[str, int]] = set()
    decode_indices = set(df.index[::max(1, len(df) // n_decode_sample)].tolist())
    decoded = 0
    with ExitStack() as stack:
        for row in df.itertuples():
            key = (row.shard_path, int(row.byte_offset))
            if key in seen_offsets:
                raise RuntimeError(f"Duplicate tar offset {key}")
            seen_offsets.add(key)
            if row.shard_path not in descriptors:
                fd = os.open(root / row.shard_path, os.O_RDONLY)
                stack.callback(os.close, fd)
                descriptors[row.shard_path] = fd
            fd = descriptors[row.shard_path]
            hdr = os.pread(fd, 512, int(row.byte_offset) - 512)
            info = tarfile.TarInfo.frombuf(hdr, "utf-8", "strict")
            if not info.isfile() or info.name != row.member_name or info.size != int(row.byte_length):
                raise RuntimeError(f"Tar header mismatch for {row.utt_id}: {info.name} vs {row.member_name}")
            audio = os.pread(fd, int(row.byte_length), int(row.byte_offset))
            if len(audio) != int(row.byte_length) or hashlib.sha256(audio).hexdigest() != row.output_sha256:
                raise RuntimeError(f"Payload SHA256 mismatch for {row.utt_id}")
            if row.Index in decode_indices:
                with sf.SoundFile(io.BytesIO(audio)) as f:
                    if f.format != "FLAC" or f.samplerate != SR or f.channels != 1:
                        raise RuntimeError(f"Bad FLAC header for {row.utt_id}")
                    pcm = f.read(dtype="float32")
                if len(pcm) != int(row.num_frames) or not np.isfinite(pcm).all() or np.max(np.abs(pcm)) < 1e-5:
                    raise RuntimeError(f"Bad decoded PCM for {row.utt_id}")
                decoded += 1

    files = {
        p.relative_to(root).as_posix(): sha256_file(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name not in {"complete.json", "verify_report.json"}
    }
    complete = {
        "schema_version": 1,
        "parquet": parquet_name,
        "rows": int(len(df)),
        "unique_utts": int(df["utt_id"].nunique()),
        "label_counts": {str(int(k)): int(v) for k, v in df["label"].value_counts().to_dict().items()},
        "family_counts": {str(k): int(v) for k, v in df["codec_family"].value_counts().to_dict().items()},
        "files": files,
        **(metadata or {}),
    }
    atomic_write_json(root / "complete.json", complete)
    verify = {
        "status": "verified",
        "rows_hashed": int(len(df)),
        "decoded_checked": int(decoded),
        "files_verified": int(len(files)),
        "sealed_overlap": 0,
        "banned_codecs": 0,
    }
    atomic_write_json(root / "verify_report.json", verify)
    return {"complete": complete, "verify": verify}
