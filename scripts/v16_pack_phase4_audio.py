"""Pack and verify Phase-4 sealed F1 (24k) and external ITW (8k) FLACs into portable .tar.bin Kaggle datasets.

Performs container archiving and header-only metadata verification (zero decoding or model inference).
Never touches F2_reserve.csv.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

import pandas as pd
import soundfile as sf

from src.v15.eval_confirm import FROZEN_MANIFEST_SHA256, normalize_manifest, read_manifest, resolve_audio_index
from src.v16.config import F1_MANIFEST_PATH, ITW_MANIFEST_PATH, REPO_ROOT, V15_SCRATCH_ROOT, V16_SCRATCH_ROOT
from src.v16.kaggle_ops_v16 import stage_and_upload_private_dataset

SHARD_MAX_BYTES = 512 * 1024 * 1024

PANEL_SPECS = {
    "f1": {
        "manifest": F1_MANIFEST_PATH,
        "expected_sha256": FROZEN_MANIFEST_SHA256["f1"],
        "audio_dir": REPO_ROOT / "audio_deepfake_datasets/ASVspoof_5/eval/flac_E_eval",
        "prefix": "f1",
        "slug": "v16-phase4-f1-audio",
        "title": "v16 phase4 f1 audio",
    },
    "itw": {
        "panel_name": "external_itw",
        "manifest": ITW_MANIFEST_PATH,
        "expected_sha256": FROZEN_MANIFEST_SHA256["external_itw"],
        "audio_dir": V15_SCRATCH_ROOT / "confirm_staging/itw_raw_flac",
        "prefix": "itw",
        "slug": "v16-phase4-itw-audio",
        "title": "v16 phase4 itw audio",
    },
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def pack_panel(key: str, *, out_root: Path, upload: bool = False) -> dict:
    spec = PANEL_SPECS[key]
    panel_name = spec.get("panel_name", key)
    manifest_src = Path(spec["manifest"]).resolve(strict=True)
    actual_manifest_sha = _sha256_file(manifest_src)
    if actual_manifest_sha != spec["expected_sha256"]:
        raise RuntimeError(f"{key} manifest SHA-256 mismatch: {actual_manifest_sha} != {spec['expected_sha256']}")

    frame = normalize_manifest(read_manifest(manifest_src), panel_name)
    audio_dir = Path(spec["audio_dir"]).resolve(strict=True)
    prefix = spec["prefix"]
    stage_dir = out_root / prefix
    stage_dir.mkdir(parents=True, exist_ok=True)
    index_path = stage_dir / f"{prefix}_audio_index.parquet"
    complete_path = stage_dir / "complete.json"
    manifest_dst = stage_dir / manifest_src.name

    # Idempotent short-circuit if already cleanly packed & verified
    if index_path.is_file() and complete_path.is_file() and manifest_dst.is_file():
        try:
            resolved = resolve_audio_index(frame, index_path)
            if len(resolved) == len(frame):
                print(f"[pack] Reusing already-verified {key} stage at {stage_dir} ({len(resolved)} rows)", flush=True)
                files = {p.name: p for p in sorted(stage_dir.iterdir()) if p.is_file()}
                res = {"panel": panel_name, "stage_dir": str(stage_dir), "n_rows": len(resolved), "n_shards": len(list(stage_dir.glob(f"{prefix}_shard_*.tar.bin")))}
                if upload:
                    res["kaggle"] = stage_and_upload_private_dataset(
                        account="<KAGGLE_ACCOUNT_ALT>",
                        slug=spec["slug"],
                        title=spec["title"],
                        files=files,
                        version_notes=f"V16 Phase-4 {panel_name} verified .tar.bin audio shards",
                        rename_tar_to_bin=False,
                        share_with=("<ACCOUNT_SLUG>",),
                    )
                return res
        except Exception as exc:
            print(f"[pack] Rebuilding incomplete {key} stage ({exc})", flush=True)

    # Clean partial shards safely
    for old in stage_dir.glob(f"{prefix}_shard_*.tar.bin*"):
        old.unlink()

    rows_meta: dict[str, dict] = {}
    utt_ids = sorted(frame["utt_id"].astype(str).tolist())
    shard_idx = 0
    shard_bytes = 0
    shard_paths: list[Path] = []
    cur_path = stage_dir / f"{prefix}_shard_{shard_idx:03d}.tar.bin"
    cur_tar = tarfile.open(cur_path, mode="w", format=tarfile.PAX_FORMAT)
    shard_paths.append(cur_path)

    for i, uid in enumerate(utt_ids, 1):
        flac_p = audio_dir / f"{uid}.flac"
        if not flac_p.is_file():
            cur_tar.close()
            raise FileNotFoundError(f"Missing {key} audio for {uid}: {flac_p}")
        sz = flac_p.stat().st_size
        if shard_bytes > 0 and shard_bytes + sz > SHARD_MAX_BYTES:
            cur_tar.close()
            shard_idx += 1
            shard_bytes = 0
            cur_path = stage_dir / f"{prefix}_shard_{shard_idx:03d}.tar.bin"
            cur_tar = tarfile.open(cur_path, mode="w", format=tarfile.PAX_FORMAT)
            shard_paths.append(cur_path)
        info = sf.info(str(flac_p))
        audio_sha = _sha256_file(flac_p)
        cur_tar.add(flac_p, arcname=f"{uid}.flac")
        shard_bytes += sz
        rows_meta[uid] = {
            "utt_id": uid,
            "num_frames": int(info.frames),
            "sample_rate": int(info.samplerate),
            "audio_sha256": audio_sha,
        }
        if i % 4000 == 0:
            print(f"[pack:{key}] packed {i}/{len(utt_ids)} FLACs into {shard_idx + 1} shards", flush=True)
    cur_tar.close()

    # Read exact byte_offset & byte_length back from written tar headers
    records = []
    shard_hashes: dict[str, str] = {}
    for sp in shard_paths:
        shard_hashes[sp.name] = _sha256_file(sp)
        with tarfile.open(sp, mode="r:") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                uid = Path(member.name).stem
                meta = rows_meta[uid]
                records.append({
                    "utt_id": uid,
                    "shard_path": sp.name,
                    "byte_offset": int(member.offset_data),
                    "byte_length": int(member.size),
                    "num_frames": meta["num_frames"],
                    "sample_rate": meta["sample_rate"],
                    "audio_sha256": meta["audio_sha256"],
                })

    if len(records) != len(utt_ids):
        raise RuntimeError(f"{key}: expected {len(utt_ids)} records in shards, got {len(records)}")

    # Check random sample raw slice SHA matches original FLAC bytes
    for rec in records[:: max(1, len(records) // 10)]:
        sp = stage_dir / rec["shard_path"]
        with sp.open("rb") as f:
            f.seek(rec["byte_offset"])
            raw = f.read(rec["byte_length"])
        if hashlib.sha256(raw).hexdigest() != rec["audio_sha256"]:
            raise RuntimeError(f"{key}: raw tar slice SHA mismatch for {rec['utt_id']}")

    shutil.copy2(manifest_src, manifest_dst)
    complete_tmp = complete_path.with_name("complete.json.tmp")
    complete_tmp.write_text(json.dumps({"status": "completed", "panel": panel_name, "hashes": shard_hashes}, indent=2) + "\n")
    complete_tmp.replace(complete_path)

    idx_df = pd.DataFrame(records).sort_values("utt_id").reset_index(drop=True)
    idx_tmp = index_path.with_name(index_path.name + ".tmp")
    idx_df.to_parquet(idx_tmp, index=False)
    idx_tmp.replace(index_path)

    # Full local verification with frozen eval_confirm loader
    resolved = resolve_audio_index(frame, index_path)
    assert len(resolved) == len(frame)
    print(f"[pack:{key}] VERIFIED {len(resolved)} rows across {len(shard_paths)} shards -> {stage_dir}", flush=True)

    result = {
        "panel": panel_name,
        "stage_dir": str(stage_dir),
        "n_rows": int(len(resolved)),
        "n_shards": len(shard_paths),
        "index_sha256": _sha256_file(index_path),
        "manifest_sha256": actual_manifest_sha,
    }
    if upload:
        files = {p.name: p for p in sorted(stage_dir.iterdir()) if p.is_file()}
        result["kaggle"] = stage_and_upload_private_dataset(
            account="<KAGGLE_ACCOUNT_ALT>",
            slug=spec["slug"],
            title=spec["title"],
            files=files,
            version_notes=f"V16 Phase-4 {panel_name} verified .tar.bin audio shards",
            rename_tar_to_bin=False,
            share_with=("<ACCOUNT_SLUG>",),
        )
        print(f"[pack:{key}] UPLOADED {result['kaggle']}", flush=True)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panels", nargs="+", choices=("f1", "itw"), default=["itw", "f1"])
    p.add_argument("--out-root", default=str(V16_SCRATCH_ROOT / "phase4_audio_staging"))
    p.add_argument("--upload", action="store_true")
    args = p.parse_args(argv)
    out_root = Path(args.out_root).resolve()
    summary = {k: pack_panel(k, out_root=out_root, upload=args.upload) for k in args.panels}
    (out_root / "phase4_pack_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
