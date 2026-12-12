"""Build curated V16 DFADD training bank from raw Parquets into verified uncompressed tar shards.

Reads only ``train-*.parquet`` under ``--dfadd-dir``, verifies ``split == "train"``,
strips any banned generators (e.g. xtts/yourtts/sesame/csm/mimi/dac) and sealed IDs/speakers,
balances bona fide and spoof across all DFADD generators, RMS-normalizes to -23 dBFS at 16 kHz,
packs uncompressed tar shards, verifies 128 decoded samples + SHA-256 + zero Gate A leakage,
and emits ``verify_report.json`` + ``complete.json`` compatible with ``stage_codec_bank_dataset``.
"""
from __future__ import annotations

import argparse
import io
import math
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio.functional as AF

from src.v14.data_prep import TarShardWriter

from .bank_common import atomic_write_json, load_sealed_ids_and_speakers
from .build_mlaad_vc_bank import _sha256_bytes, _sha256_file, is_banned_generator
from .config import BANNED_TRAIN_CODECS, DEV_SPLIT_PATH, F1_MANIFEST_PATH, F2_MANIFEST_PATH, ITW_MANIFEST_PATH
from .data_loader import _parse_dfadd_meta

SR = 16000
TARGET_RMS = 10.0 ** (-23.0 / 20.0)


def _prepare_dfadd_wave(raw_bytes: bytes) -> np.ndarray | None:
    try:
        arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    except Exception:
        return None
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    if arr.ndim != 1 or not np.isfinite(arr).all():
        return None
    if int(sr) != SR:
        arr = AF.resample(torch.from_numpy(arr), int(sr), SR).numpy()
    if len(arr) > SR * 12:
        arr = arr[: SR * 12]
    if len(arr) < SR // 4:
        return None
    rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    if rms < 1e-4:
        return None
    scale = min(TARGET_RMS / rms, 0.95 / max(float(np.max(np.abs(arr))), 1e-6))
    out = np.clip((arr * scale).astype(np.float32), -0.99, 0.99)
    if not np.isfinite(out).all() or float(np.max(np.abs(out))) < 1e-3:
        return None
    return out


def _collect_sealed() -> tuple[set[str], set[str]]:
    sealed_ids: set[str] = set()
    sealed_speakers: set[str] = set()
    if DEV_SPLIT_PATH.is_file():
        import json

        raw = json.loads(DEV_SPLIT_PATH.read_text())
        panel = raw.get("dev_2400_panel", {})
        if isinstance(panel, dict):
            sealed_ids |= set(map(str, panel.keys()))
            sealed_speakers |= set(map(str, panel.values()))
        sealed_ids |= set(map(str, raw.get("dev_ckpt_partition_utterance_ids", [])))
        sealed_ids |= set(map(str, raw.get("dev_ckpt_panel_utts", [])))
        sealed_speakers |= set(map(str, raw.get("dev_ckpt_panel_speakers", [])))
        for fv in raw.get("dev_cal_folds", {}).values():
            sealed_speakers |= set(map(str, fv.get("speaker_ids", [])))
            sealed_ids |= set(map(str, fv.get("utterance_ids", [])))
            sealed_ids |= set(map(str, fv.get("utt_ids", [])))
    try:
        loaded = load_sealed_ids_and_speakers()
        sealed_ids |= set(loaded.get("dev_utts", ())) | set(loaded.get("eval_utts", ())) | set(loaded.get("itw_utts", ()))
        sealed_speakers |= set(loaded.get("dev_spks", ())) | set(loaded.get("eval_spks", ())) | set(loaded.get("itw_spks", ()))
    except FileNotFoundError:
        pass
    for p in (F1_MANIFEST_PATH, F2_MANIFEST_PATH, ITW_MANIFEST_PATH):
        if p.is_file():
            mf = pd.read_csv(p, usecols=lambda c: c in {"utt_id", "utterance_id", "utt", "speaker_id", "speaker", "speaker_key", "spk"})
            for col in ("utt_id", "utterance_id", "utt"):
                if col in mf:
                    sealed_ids |= set(mf[col].dropna().astype(str).str.strip())
            for col in ("speaker_id", "speaker", "speaker_key", "spk"):
                if col in mf:
                    sealed_speakers |= set(mf[col].dropna().astype(str).str.strip())
    return sealed_ids, sealed_speakers


def build_dfadd_bank(
    *,
    dfadd_dir: Path,
    out_dir: Path,
    target_per_class: int = 12000,
    seed: int = 2026,
) -> dict:
    dfadd_dir = Path(dfadd_dir).resolve(strict=True)
    out_dir = Path(out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Destination exists and is non-empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    parquets = sorted(p for p in dfadd_dir.rglob("*.parquet") if p.is_file())
    train_pqs = sorted(p for p in parquets if p.name.startswith("train-"))
    if not train_pqs:
        raise FileNotFoundError(f"No train-*.parquet shards found in {dfadd_dir}")

    sealed_ids, sealed_speakers = _collect_sealed()

    # Scan metadata across train-* Parquets without decoding audio
    pools_by_class_atk: dict[int, dict[str, list[tuple[int, int, int]]]] = {0: defaultdict(list), 1: defaultdict(list)}
    skipped_non_train = 0
    excluded_sealed = 0
    excluded_banned: dict[str, int] = defaultdict(int)

    for f_idx, pq_path in enumerate(train_pqs):
        pf = pq.ParquetFile(pq_path)
        for rg_idx in range(pf.metadata.num_row_groups):
            tbl = pf.read_row_group(rg_idx, columns=["audio_name", "split", "label"]).to_pydict()
            for r_idx, (aname_raw, sp_raw, lbl_raw) in enumerate(zip(tbl["audio_name"], tbl["split"], tbl["label"])):
                if str(sp_raw).strip().lower() != "train":
                    skipped_non_train += 1
                    continue
                aname = str(aname_raw).strip()
                if is_banned_generator(aname):
                    excluded_banned[aname.split("_")[-1]] += 1
                    continue
                atk, spk, lbl = _parse_dfadd_meta(aname, lbl_raw)
                if is_banned_generator(atk):
                    excluded_banned[atk] += 1
                    continue
                raw_spk = spk.split(":", 1)[1] if ":" in spk else spk
                if (
                    aname in sealed_ids
                    or f"dfadd:{aname}" in sealed_ids
                    or spk in sealed_speakers
                    or raw_spk in sealed_speakers
                ):
                    excluded_sealed += 1
                    continue
                pools_by_class_atk[lbl][atk].append((f_idx, rg_idx, r_idx))

    rng = np.random.default_rng(seed)
    quotas: dict[tuple[int, str], int] = {}
    ordered_by_key: dict[tuple[int, str], list[tuple[int, int, int]]] = {}
    for lbl in (0, 1):
        atks = sorted(pools_by_class_atk[lbl])
        if not atks:
            raise RuntimeError(f"No eligible DFADD train rows for label={lbl}")
        base_q = int(target_per_class) // len(atks)
        rem = int(target_per_class) % len(atks)
        for i, atk in enumerate(atks):
            pool = pools_by_class_atk[lbl][atk]
            perm = rng.permutation(len(pool))
            ordered_by_key[(lbl, atk)] = [pool[int(j)] for j in perm.tolist()]
            quotas[(lbl, atk)] = min(len(pool), base_q + (1 if i < rem else 0))

    with tempfile.TemporaryDirectory(dir=out_dir.parent, prefix=".dfadd-") as tmp:
        stage = Path(tmp) / "bank"
        stage.mkdir()
        atomic_write_json(stage / "excluded_sources.json", {
            "banned_generators": dict(sorted(excluded_banned.items())),
            "excluded_sealed": excluded_sealed,
            "skipped_non_train": skipped_non_train,
        })

        writer = TarShardWriter(stage / "shards", "ext_dfadd", base_dir=stage)
        rows: list[dict] = []
        seen_uids: set[str] = set()
        packed_counts: dict[tuple[int, str], int] = defaultdict(int)
        offsets: dict[tuple[int, str], int] = defaultdict(int)
        skipped_corrupt = 0

        try:
            # Multi-pass extraction so every attack hits its exact quota even if a few clips fail audio validation
            pass_num = 0
            while True:
                grouped: dict[tuple[int, int], list[tuple[int, tuple[int, str]]]] = defaultdict(list)
                for key, want in quotas.items():
                    need = want - packed_counts[key]
                    if need <= 0:
                        continue
                    pool = ordered_by_key[key]
                    start = offsets[key]
                    if start >= len(pool):
                        continue
                    take = min(len(pool) - start, need + (64 if pass_num == 0 else need + 32))
                    for f_idx, rg_idx, r_idx in pool[start : start + take]:
                        grouped[(f_idx, rg_idx)].append((r_idx, key))
                    offsets[key] = start + take
                if not grouped:
                    break

                for f_idx, rg_idx in sorted(grouped):
                    pf = pq.ParquetFile(train_pqs[f_idx])
                    tbl = pf.read_row_group(rg_idx, columns=["audio", "audio_name", "split", "label"]).to_pydict()
                    for r_idx, key in sorted(grouped[(f_idx, rg_idx)], key=lambda x: x[0]):
                        if packed_counts[key] >= quotas[key]:
                            continue
                        aname = str(tbl["audio_name"][r_idx]).strip()
                        atk, spk, lbl = _parse_dfadd_meta(aname, tbl["label"][r_idx])
                        if (lbl, atk) != key or is_banned_generator(atk):
                            continue
                        raw_audio = tbl["audio"][r_idx]
                        raw_bytes = raw_audio["bytes"] if isinstance(raw_audio, dict) else raw_audio
                        if not raw_bytes:
                            skipped_corrupt += 1
                            continue
                        wave = _prepare_dfadd_wave(raw_bytes)
                        if wave is None:
                            skipped_corrupt += 1
                            continue
                        uid = f"dfadd:{aname}"
                        if uid in seen_uids:
                            uid = f"{uid}_{f_idx}_{rg_idx}_{r_idx}"
                        seen_uids.add(uid)
                        buf = io.BytesIO()
                        sf.write(buf, wave, SR, format="FLAC", subtype="PCM_16")
                        payload = buf.getvalue()
                        sp_rel, off, blen = writer.add_bytes(f"{uid}.flac", payload)
                        raw_spk = spk.split(":", 1)[1] if ":" in spk else spk
                        rows.append({
                            "utt_id": uid,
                            "speaker_id": spk,
                            "label": int(lbl),
                            "attack_id": atk,
                            "corpus": "dfadd",
                            "bank_tag": "clean_root",
                            "codec_family": "clean",
                            "codec_q": 0,
                            "codec_name": "clean",
                            "is_proxy": False,
                            "actual_encoder": atk,
                            "tool_version": "v16-dfadd-v1",
                            "output_sha256": _sha256_bytes(payload),
                            "shard_path": sp_rel,
                            "byte_offset": int(off),
                            "byte_length": int(blen),
                            "num_frames": int(len(wave)),
                            "sample_rate": SR,
                            "duration_sec": float(len(wave) / SR),
                            "raw_utt_id": aname,
                            "raw_speaker_id": raw_spk,
                        })
                        packed_counts[key] += 1
                        if len(rows) % 2000 == 0:
                            print(f"[dfadd-bank] packed {len(rows)} rows (skipped_corrupt={skipped_corrupt})", flush=True)
                pass_num += 1
        finally:
            writer.close()

        if not rows:
            raise RuntimeError("No valid DFADD rows packed")
        df = pd.DataFrame(rows).sort_values(["utt_id"]).reset_index(drop=True)
        df.to_parquet(stage / "ext_dfadd_shards.parquet", index=False)

        assert not df["attack_id"].map(is_banned_generator).any()
        assert not df["codec_family"].isin(BANNED_TRAIN_CODECS).any()
        assert not ((set(df["utt_id"]) | set(df["raw_utt_id"])) & sealed_ids)
        assert not ((set(df["speaker_id"]) | set(df["raw_speaker_id"])) & sealed_speakers)

        shard_files = sorted((stage / "shards").glob("*.tar"))
        rng_chk = np.random.default_rng(seed + 1)
        chk_idx = rng_chk.choice(len(df), size=min(128, len(df)), replace=False)
        decoded_ok = 0
        for r_i in chk_idx:
            row = df.iloc[int(r_i)]
            sp = stage / str(row["shard_path"])
            with sp.open("rb") as f:
                f.seek(int(row["byte_offset"]))
                blob = f.read(int(row["byte_length"]))
            assert _sha256_bytes(blob) == row["output_sha256"]
            w, srr = sf.read(io.BytesIO(blob), dtype="float32")
            assert srr == SR and np.isfinite(w).all() and len(w) >= SR // 4
            decoded_ok += 1

        files_map: dict[str, str] = {}
        for rel_p in [stage / "ext_dfadd_shards.parquet", stage / "excluded_sources.json", *shard_files]:
            files_map[rel_p.relative_to(stage).as_posix()] = _sha256_file(rel_p)

        gen_counts = {str(k): int(v) for k, v in df["attack_id"].value_counts().items()}
        verify = {
            "status": "verified",
            "rows_hashed": int(len(df)),
            "n_bf": int((df["label"] == 0).sum()),
            "n_spoof": int((df["label"] == 1).sum()),
            "decoded_checked": int(decoded_ok),
            "generators": int(df["attack_id"].nunique()),
            "generator_counts": gen_counts,
            "files_verified": int(len(files_map)),
            "sealed_overlap": 0,
            "banned_codecs": 0,
            "skipped_corrupt": int(skipped_corrupt),
            "skipped_non_train": int(skipped_non_train),
            "excluded_sealed": int(excluded_sealed),
            "excluded_banned": dict(sorted(excluded_banned.items())),
        }
        atomic_write_json(stage / "verify_report.json", verify)
        atomic_write_json(stage / "complete.json", {
            "status": "verified",
            "files": files_map,
            "verify": verify,
            "metadata": {"seed": int(seed), "target_per_class": int(target_per_class)},
        })
        shutil.rmtree(out_dir)
        stage.rename(out_dir)

    print(f"[dfadd-bank] COMPLETE & VERIFIED at {out_dir}: {verify}", flush=True)
    return {"verify": verify, "files": files_map}


def main(argv=None):
    p = argparse.ArgumentParser(description="Build verified V16 DFADD tar-shard bank")
    p.add_argument("--dfadd-dir", type=Path, default=Path("<EXTERNAL_VOLUME> volume/v16/tmp/dfadd_raw"))
    p.add_argument("--out-dir", type=Path, default=Path("<EXTERNAL_VOLUME> volume/v16/banks/v16-ext-dfadd-train"))
    p.add_argument("--target-per-class", type=int, default=12000)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args(argv)
    build_dfadd_bank(
        dfadd_dir=args.dfadd_dir,
        out_dir=args.out_dir,
        target_per_class=args.target_per_class,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
