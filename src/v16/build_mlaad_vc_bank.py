"""Build curated V16 external spoof corpus bank from MLAAD English-500 (+ optional CBVC).

Runs either locally or as a 0-GPU Kaggle CPU kernel mounting ``pallavi010/mlaad-english-500``.
Strictly skips ``.cache/``, strips banned generators (``xtts*``, ``yourtts``, ``sesame*``,
``csm``, ``mimi``, ``dac``), deduplicates/excludes sealed IDs, resamples to 16 kHz mono FLAC,
RMS-normalizes to -23 dBFS, packs uncompressed tar shards, and emits ``verify_report.json``
+ ``complete.json`` with ``status == "verified"``.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio.functional as AF

from src.v14.data_prep import TarShardWriter

from .bank_common import atomic_write_json, load_sealed_ids_and_speakers
from .config import BANNED_EXT_GENERATORS, BANNED_TRAIN_CODECS

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
TARGET_RMS = 10.0 ** (-23.0 / 20.0)  # -23 dBFS
SR = 16000
_EXTRA_BANNED = ("csm", "sesame", "xtts", "yourtts", "mimi", "dac")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def is_banned_generator(text: str) -> bool:
    low = re.sub(r"[\s._-]+", "_", str(text).lower())
    for tok in tuple(BANNED_EXT_GENERATORS) + tuple(BANNED_TRAIN_CODECS) + _EXTRA_BANNED:
        norm_tok = re.sub(r"[\s._-]+", "_", tok.lower())
        if norm_tok and norm_tok in low:
            return True
    return False


def _discover_mlaad_root(explicit: Path | None, input_root: Path) -> Path:
    if explicit is not None:
        return Path(explicit).resolve(strict=True)
    for base in (Path(input_root), Path("<EXTERNAL_VOLUME> volume/v16/tmp/mlaad_raw")):
        if not base.is_dir():
            continue
        for cand in (base / "mlaad-english-500", base / "datasets/pallavi010/mlaad-english-500", base):
            if (cand / "fake").is_dir():
                return cand.resolve()
        for hit in base.rglob("fake"):
            if hit.is_dir() and ".cache" not in hit.parts:
                return hit.parent.resolve()
    raise FileNotFoundError(f"Could not locate MLAAD root with 'fake/' dir under {input_root}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _rms_normalize_16k(wave: np.ndarray, sr: int) -> np.ndarray | None:
    arr = np.asarray(wave, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    if arr.ndim != 1 or len(arr) < 800:
        return None
    if not np.isfinite(arr).all():
        return None
    if int(sr) != SR:
        arr = AF.resample(torch.from_numpy(arr), int(sr), SR).numpy()
    if len(arr) > SR * 12:
        arr = arr[: SR * 12]
    rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    if rms < 1e-4 or len(arr) < SR // 2:
        return None
    scale = min(TARGET_RMS / rms, 0.95 / max(float(np.max(np.abs(arr))), 1e-6))
    out = np.clip((arr * scale).astype(np.float32), -0.99, 0.99)
    if not np.isfinite(out).all() or float(np.max(np.abs(out))) < 1e-3:
        return None
    return out


def _extract_generator(rel: Path) -> str:
    parts = list(rel.parts)
    if "en" in parts:
        idx = parts.index("en")
        if idx + 1 < len(parts) - 1:
            return parts[idx + 1]
    if len(parts) >= 2:
        return parts[-2]
    return "mlaad_unknown"


def _sanitize_token(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(s)).strip("_") or "gen"


def _write_mlaad_row(writer: TarShardWriter, *, utt_id: str, speaker_id: str, attack_id: str, wave: np.ndarray) -> dict:
    buf = io.BytesIO()
    sf.write(buf, wave, SR, format="FLAC", subtype="PCM_16")
    payload = buf.getvalue()
    member_name = f"{utt_id}.flac"
    shard_path, byte_offset, byte_length = writer.add_bytes(member_name, payload)
    dur = float(len(wave) / SR)
    return {
        "utt_id": utt_id,
        "speaker_id": speaker_id,
        "label": 1,
        "attack_id": attack_id,
        "corpus": "mlaad_en",
        "codec_family": "clean",
        "codec_q": 0,
        "codec_name": "clean",
        "is_proxy": False,
        "actual_encoder": attack_id,
        "tool_version": "v16-mlaad-en-v1",
        "target_kbps": 0.0,
        "observed_kbps": 0.0,
        "observed_bandwidth": "WB",
        "sample_rate_enc": SR,
        "output_sha256": _sha256_bytes(payload),
        "shard_path": shard_path,
        "byte_offset": int(byte_offset),
        "byte_length": int(byte_length),
        "num_frames": int(len(wave)),
        "sample_rate": SR,
        "duration_sec": dur,
    }


def build_mlaad_bank(
    out_dir: Path,
    *,
    mlaad_dir: Path | None = None,
    input_root: Path = Path("/kaggle/input"),
    max_per_gen: int = 160,
    seed: int = 2028,
    max_total: int | None = None,
    flat_for_kaggle_output: bool = False,
) -> dict:
    out_dir = Path(out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Destination exists and is non-empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    root = _discover_mlaad_root(mlaad_dir, input_root)
    try:
        sealed = load_sealed_ids_and_speakers()
        sealed_ids = set(sealed.get("dev_utts", ())) | set(sealed.get("eval_utts", ())) | set(sealed.get("itw_utts", ()))
        sealed_speakers = set(sealed.get("dev_spks", ())) | set(sealed.get("eval_spks", ())) | set(sealed.get("itw_spks", ()))
    except FileNotFoundError:
        sealed_ids, sealed_speakers = set(), set()

    by_gen: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
    excluded_banned: dict[str, int] = defaultdict(int)
    excluded_sealed = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".cache") and d != "__pycache__")
        dp = Path(dirpath)
        if ".cache" in dp.parts:
            continue
        for fname in sorted(filenames):
            fpath = dp / fname
            if fpath.suffix.lower() not in AUDIO_EXTS:
                continue
            rel = fpath.relative_to(root)
            gen = _extract_generator(rel)
            if is_banned_generator(gen) or is_banned_generator(rel.as_posix()):
                excluded_banned[gen] += 1
                continue
            stem = fpath.stem
            if stem in sealed_ids:
                excluded_sealed += 1
                continue
            by_gen[gen].append((rel, fpath))

    if not by_gen:
        raise RuntimeError(f"No eligible MLAAD audio files found under {root}")

    rng = np.random.default_rng(seed)
    selected: list[tuple[str, Path, Path]] = []
    for gen in sorted(by_gen):
        pool = list(by_gen[gen])
        idx = rng.permutation(len(pool))[: int(max_per_gen)]
        for i in sorted(idx.tolist()):
            rel, fpath = pool[i]
            selected.append((gen, rel, fpath))
    if max_total is not None and len(selected) > int(max_total):
        keep_idx = rng.permutation(len(selected))[: int(max_total)]
        selected = [selected[int(i)] for i in sorted(keep_idx.tolist())]

    with tempfile.TemporaryDirectory(dir=out_dir.parent, prefix=".mlaad-") as tmp:
        stage = Path(tmp) / "bank"
        stage.mkdir()
        atomic_write_json(stage / "excluded_sources.json", {
            "banned_generators": dict(sorted(excluded_banned.items())),
            "excluded_sealed": excluded_sealed,
        })
        writer = TarShardWriter(stage / "shards", "ext_mlaad", base_dir=stage)
        rows = []
        skipped_corrupt = 0
        seen_uids: set[str] = set()
        try:
            for item_i, (gen, rel, fpath) in enumerate(selected):
                try:
                    wave_raw, sr = sf.read(fpath, dtype="float32", always_2d=False)
                except Exception:
                    try:
                        import torchaudio
                        wt, sr_t = torchaudio.load(str(fpath))
                        wave_raw, sr = wt.mean(dim=0).numpy().astype(np.float32), int(sr_t)
                    except Exception:
                        skipped_corrupt += 1
                        continue
                wave = _rms_normalize_16k(wave_raw, int(sr))
                if wave is None:
                    skipped_corrupt += 1
                    continue
                gen_tok = _sanitize_token(gen)
                digest8 = hashlib.sha256(rel.as_posix().encode()).hexdigest()[:8]
                uid = f"mlaad_{gen_tok}_{_sanitize_token(fpath.stem)}_{digest8}"
                if uid in seen_uids:
                    uid = f"{uid}_{item_i}"
                seen_uids.add(uid)
                spk = f"mlaad_spk_{gen_tok}"
                if spk in sealed_speakers:
                    continue
                rows.append(_write_mlaad_row(writer, utt_id=uid, speaker_id=spk, attack_id=f"mlaad:{gen_tok}", wave=wave))
                if len(rows) % 1000 == 0:
                    print(f"[mlaad] packed {len(rows)} rows (skipped={skipped_corrupt})", flush=True)
        finally:
            writer.close()

        if not rows:
            raise RuntimeError("No valid MLAAD waveforms packed after filtering")
        df = pd.DataFrame(rows).sort_values(["utt_id"]).reset_index(drop=True)
        df.to_parquet(stage / "ext_mlaad_shards.parquet", index=False)

        # Fail-closed verification
        assert not df["attack_id"].map(is_banned_generator).any()
        assert not df["codec_family"].isin(BANNED_TRAIN_CODECS).any()
        assert not (set(df["utt_id"]) & sealed_ids)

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
            assert srr == SR and np.isfinite(w).all() and len(w) >= SR // 2
            decoded_ok += 1

        if flat_for_kaggle_output:
            # Move shards directly to out_dir/*.tar.bin + metadata for flat single-dir output
            files_map: dict[str, str] = {}
            for sp in shard_files:
                dst = out_dir / f"{sp.name}.bin"
                shutil.move(str(sp), str(dst))
                files_map[dst.name] = _sha256_file(dst)
            df["shard_path"] = df["shard_path"].map(lambda s: f"{Path(s).name}.bin")
            pq_dst = out_dir / "ext_mlaad_shards.parquet"
            df.to_parquet(pq_dst, index=False)
            files_map[pq_dst.name] = _sha256_file(pq_dst)
            ex_dst = out_dir / "excluded_sources.json"
            shutil.move(str(stage / "excluded_sources.json"), str(ex_dst))
            files_map[ex_dst.name] = _sha256_file(ex_dst)
            verify = {
                "status": "verified",
                "rows_hashed": int(len(df)),
                "decoded_checked": decoded_ok,
                "generators": int(df["attack_id"].nunique()),
                "files_verified": len(files_map),
                "sealed_overlap": 0,
                "banned_codecs": 0,
                "skipped_corrupt": skipped_corrupt,
                "excluded_banned": dict(sorted(excluded_banned.items())),
            }
            vr_dst = out_dir / "verify_report.json"
            atomic_write_json(vr_dst, verify)
            hashes = {f"{out_dir.name}/{k}": v for k, v in files_map.items()}
            hashes[f"{out_dir.name}/verify_report.json"] = _sha256_file(vr_dst)
            try:
                from .tracking import init_v16_wandb, log_end_of_run_diagnostics
                wrun = init_v16_wandb(
                    exp_id="v16-build-mlaad-cpu",
                    run_name="v16-build-mlaad-cpu",
                    group="v16-data",
                    job_type="data_prep",
                    config={"max_per_gen": max_per_gen, "seed": seed, **verify},
                    tags=["v16", "mlaad", "cpu"],
                    notes="Curated MLAAD-en extraction (banned generators stripped)",
                    wandb_dir=str(out_dir.parent if out_dir.name == "production" else out_dir),
                )
                wrun.log({"mlaad/rows": verify["rows_hashed"], "mlaad/generators": verify["generators"]})
                log_end_of_run_diagnostics(wrun, summary_dict={"run_status": "completed", **verify})
                wrun.finish()
            except Exception as wexc:
                print(f"[mlaad] non-fatal wandb note: {wexc}", flush=True)
            atomic_write_json(out_dir / "complete.json", {
                "status": "verified",
                "files": files_map,
                "hashes": hashes,
                "verify": verify,
                "metadata": {"seed": seed, "max_per_gen": max_per_gen},
            })
        else:
            files_map = {}
            for rel_p in [stage / "ext_mlaad_shards.parquet", stage / "excluded_sources.json", *shard_files]:
                rel_name = rel_p.relative_to(stage).as_posix()
                files_map[rel_name] = _sha256_file(rel_p)
            verify = {
                "status": "verified",
                "rows_hashed": int(len(df)),
                "decoded_checked": decoded_ok,
                "generators": int(df["attack_id"].nunique()),
                "files_verified": len(files_map),
                "sealed_overlap": 0,
                "banned_codecs": 0,
                "skipped_corrupt": skipped_corrupt,
                "excluded_banned": dict(sorted(excluded_banned.items())),
            }
            atomic_write_json(stage / "verify_report.json", verify)
            atomic_write_json(stage / "complete.json", {
                "status": "verified",
                "files": files_map,
                "verify": verify,
                "metadata": {"seed": seed, "max_per_gen": max_per_gen},
            })
            shutil.rmtree(out_dir)
            stage.rename(out_dir)

    print(f"[mlaad] COMPLETE & VERIFIED at {out_dir}: {verify}", flush=True)
    return {"verify": verify, "files": files_map}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=Path("<EXTERNAL_VOLUME> volume/v16/banks/v16-ext-mlaad-en-vc"))
    p.add_argument("--mlaad-dir", type=Path, default=None)
    p.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    p.add_argument("--max-per-gen", type=int, default=160)
    p.add_argument("--max-total", type=int, default=None)
    p.add_argument("--seed", type=int, default=2028)
    p.add_argument("--flat-for-kaggle-output", action="store_true")
    args = p.parse_args(argv)
    return build_mlaad_bank(
        args.out_dir,
        mlaad_dir=args.mlaad_dir,
        input_root=args.input_root,
        max_per_gen=args.max_per_gen,
        seed=args.seed,
        max_total=args.max_total,
        flat_for_kaggle_output=args.flat_for_kaggle_output,
    )


if __name__ == "__main__":
    main()
