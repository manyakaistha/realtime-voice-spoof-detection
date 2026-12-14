"""V15 Step 6: frozen one-shot confirmation scorer for the 18k, F1 and external In-the-Wild panels.

Every hash (calibrator, checkpoints, sealed manifests) and every leakage guard is checked before any model is
built. Scoring reuses the Stage 5 path (``V14EvalDataset`` windows, mean aggregation, MIL blend, frozen
calibrator), optionally through ``SharedXLSRDualHead``. The utterance parquet keeps the Stage 5 schema
(``{member}__logit``, ``{member}__mil_logit``, ``{member}__blended``, ``ensemble_llr``) so the archived V14 18k
file is a drop-in baseline for ``compare_confirm``. Run once per system: the V14 baseline uses its frozen
calibrator and frozen digests without a lock; the V15 candidate uses ``candidate_lock.json``.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import time
from pathlib import Path

os.environ["WANDB_MODE"] = "offline"

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from src.v14.calibrate_ensemble import blend_model_scores
from src.v14.eval_stage5 import _discover_checkpoint, _discover_eval_manifest
from src.v14.metrics import aggregate_utterance_scores, act_dcf, eer, evaluate_condition_metrics, min_dcf, per_codec
from src.v14.models import build_detector, load_trainable_state
from src.v14.models.backbone_utils import resolve_backbone_name
from src.v14.train import (
    DistributedEvalSampler, V14EvalDataset, _gather_dict_lists, choose_device, score_eval_dataset, seed_all,
    setup_distributed, teardown_distributed,
)

from .calibrate_v15 import QUALITY_FEATURES, _sanitize, apply_v15_calibrator, quality_frame
from .config import (
    DCF_LLR_THRESHOLD, EVAL_ATTACKS, EVAL_FAMILIES, EVAL_MAX_WINDOWS, OPERATIONAL_MIL_ALPHA, V8_DEV_IDS_PATH,
    V12_PANEL_IDS_PATH, V14_FROZEN_SPECS, load_id_set,
)
from .deploy_bench import ARCH_TO_SLOT, VARIANTS, SharedXLSRDualHead, XLSR_BACKBONE
from .train import _complete, _portable_table, _resolve_input_file, finish_offline_run, init_offline_run, sha256_file, write_json

PANELS = ("eval_18k", "f1", "external_itw")
# experiments/v15/preregistration.json :: sealed_confirm_metadata_sha256 / external_itw.manifest_sha256
FROZEN_MANIFEST_SHA256 = {
    "f1": "9a3cef86810c61519be2679db5e5192c7e908ef96dcebcb9f83b17427ac8bbab",
    "external_itw": "c2bfe9a26a31e6e03e2a5bc6357634205a32010c6048e0fa80fede165f06370e",
}
ITW_SPOOF_ATTACK = "itw_spoof"
ITW_MIN_SPEAKERS_PER_CLASS = 30
AUDIO_EXTS = (".flac", ".wav")
_ALIASES = {
    "utt_id": ("utt_id", "utterance_id", "utt"),
    "speaker_id": ("speaker_id", "spk", "speaker_key", "speaker"),
    "label": ("label", "key"),
    "attack_id": ("attack_id", "attack"),
    "codec_id": ("codec_id", "codec"),
}
_BONA = {"0", "bonafide", "bona-fide", "bona_fide", "bona fide", "real"}
_SPOOF = {"1", "spoof", "fake"}
_UNCODED = {"", "-", "none", "nan", "uncompressed"}
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")


def _strip_split_prefix(name):
    return re.sub(r"^(train__|dev__|eval__)+", "", str(name))


# ---------------------------------------------------------------------------------------------- manifests
def read_manifest(path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _label(value):
    token = str(value).strip().casefold()
    if token.endswith(".0"):
        token = token[:-2]
    if token in _BONA:
        return 0
    if token in _SPOOF:
        return 1
    raise ValueError(f"Labels must be binary bona fide (0) / spoof (1), got {value!r}")


def normalize_manifest(raw: pd.DataFrame, panel: str) -> pd.DataFrame:
    """Alias ``utt/utterance_id``, ``spk/speaker_key/speaker``, ``key``, ``attack``, ``codec`` to Stage 5 names.

    Without an ID column the Stage 5 rule applies: ``utt_id`` is the audio stem minus ``train__/dev__/eval__``.
    """
    frame = raw.copy()
    for target, aliases in _ALIASES.items():
        source = next((a for a in aliases if a in frame.columns), None)
        if source is None:
            if target in ("attack_id", "codec_id"):
                frame[target] = ""
                continue
            if target == "utt_id" and "path" in frame.columns:
                frame["utt_id"] = frame["path"].map(lambda p: _strip_split_prefix(Path(str(p)).stem))
                continue
            raise ValueError(f"{panel} manifest lacks a {target} column (aliases {aliases})")
        if source != target:
            if target in frame.columns:
                frame = frame.drop(columns=target)
            frame = frame.rename(columns={source: target})
    if frame["utt_id"].isna().any():
        raise ValueError("Null utt_id in manifest")
    frame["utt_id"] = frame["utt_id"].astype(str).str.strip()
    frame["label"] = [_label(v) for v in frame["label"]]
    frame["speaker_id"] = frame["speaker_id"].map(lambda v: "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v).strip())
    codec = frame["codec_id"].map(lambda v: "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v).strip())
    frame["codec_id"] = ["" if c.casefold() in _UNCODED else c for c in codec]
    attacks = []
    for label, value in zip(frame["label"], frame["attack_id"]):
        token = "" if value is None or (isinstance(value, float) and math.isnan(value)) else str(value).strip()
        if label == 0:
            if token.casefold() not in ("", "-", "bonafide", "bona-fide"):
                raise ValueError(f"Bona fide row carries spoof attack {token!r}")
            attacks.append("")
        else:
            if token.casefold() in ("", "-", "bonafide", "bona-fide"):
                if panel != "external_itw":
                    raise ValueError("Every spoof row needs an attack ID")
                token = ITW_SPOOF_ATTACK
            attacks.append(token)
    frame["attack_id"] = attacks
    return frame.reset_index(drop=True)


def assert_no_dev_leakage(ids) -> dict:
    """Zero overlap with the V8 dev IDs and the V12 panel; both ID files must exist and be non-empty."""
    norm = {_strip_split_prefix(i) for i in ids}
    counts = {}
    for name, path in (("v8_dev", V8_DEV_IDS_PATH), ("v12_panel", V12_PANEL_IDS_PATH)):
        reference = load_id_set(path)
        if not Path(path).is_file() or not reference:
            raise FileNotFoundError(f"Leakage reference {path} is missing or empty")
        overlap = norm & reference
        if overlap:
            raise ValueError(f"Leakage detected: {len(overlap)} IDs overlap {name}, e.g. {sorted(overlap)[:3]}")
        counts[name] = {"reference_ids": len(reference), "overlap": 0}
    return counts


def validate_panel(frame: pd.DataFrame, panel: str, *, min_speakers_per_class=ITW_MIN_SPEAKERS_PER_CLASS) -> dict:
    if frame.empty or frame["utt_id"].eq("").any():
        raise ValueError("Manifest requires non-empty utterance IDs")
    if frame["utt_id"].duplicated().any():
        raise ValueError(f"Duplicate utt_id entries: {frame.loc[frame['utt_id'].duplicated(), 'utt_id'].head(3).tolist()}")
    if set(frame["label"]) != {0, 1}:
        raise ValueError(f"Manifest must contain both classes, got {sorted(set(frame['label']))}")
    bad = frame["speaker_id"].str.casefold().isin(["", "unknown", "-", "nan", "none"])
    if bad.any():
        raise ValueError(f"{int(bad.sum())} rows lack a known speaker_id")
    checks = {"n_rows": int(len(frame)), "n_speakers": int(frame["speaker_id"].nunique())}
    if panel in ("eval_18k", "f1"):
        if "partition" in frame and set(frame["partition"].astype(str)) != {"eval"}:
            raise ValueError(f"Expected partition == eval, got {sorted(set(frame['partition'].astype(str)))}")
        attacks = set(frame.loc[frame["label"] == 1, "attack_id"])
        if not attacks or not attacks <= set(EVAL_ATTACKS):
            raise ValueError(f"{panel} spoof attacks must be a non-empty subset of A17-A32, got {sorted(attacks)}")
        checks["leakage"] = assert_no_dev_leakage(frame["utt_id"])
    if panel == "external_itw":
        both = frame.groupby("speaker_id")["label"].nunique().eq(2)
        checks["n_both_class_speakers"] = int(both.sum())
        if int(both.sum()) < min_speakers_per_class:
            raise ValueError(f"External panel has {int(both.sum())} speakers with both classes, need {min_speakers_per_class}")
    return checks


def check_reference_alignment(frame: pd.DataFrame, reference_path) -> dict:
    """Exact Stage 5 alignment: identical utterance set and speaker, label, attack and codec keys."""
    ref = normalize_manifest(read_manifest(reference_path), "eval_18k")
    keys = ["utt_id", "speaker_id", "label", "attack_id", "codec_id"]
    if ref["utt_id"].duplicated().any() or len(ref) != len(frame) or set(ref["utt_id"]) != set(frame["utt_id"]):
        raise ValueError("eval_18k manifest does not match the Stage 5 reference utterance set")
    joined = frame[keys].merge(ref[keys], on="utt_id", suffixes=("", "_ref"), validate="one_to_one")
    for key in keys[1:]:
        if not joined[key].astype(str).eq(joined[f"{key}_ref"].astype(str)).all():
            raise ValueError(f"eval_18k manifest disagrees with the Stage 5 reference on {key}")
    return {"reference": str(reference_path), "reference_sha256": sha256_file(reference_path), "n_matched": int(len(joined))}


def _discover_audio_dir(input_root, utt_id):
    root = Path(input_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Cannot discover audio: input root {root} is not a directory")
    matches = []
    base_depth = len(root.resolve().parts)
    for directory, subdirs, files in os.walk(root, followlinks=True):
        subdirs[:] = [d for d in subdirs if d not in ("wandb", "__pycache__")]
        if len(Path(directory).resolve().parts) - base_depth > 6:
            subdirs[:] = []
        names = set(files) if len(files) > 64 else files
        for ext in AUDIO_EXTS:
            if f"{utt_id}{ext}" in names:
                matches.append(Path(directory))
                break
    if not matches:
        raise FileNotFoundError(f"No audio for {utt_id} under {root}")
    if len(set(matches)) > 1:
        raise ValueError(f"Ambiguous audio directories for {utt_id}: {sorted(map(str, matches))}")
    return matches[0]


def resolve_audio(frame: pd.DataFrame, manifest_path: Path, audio_dir=None, input_root=None) -> pd.DataFrame:
    """Resolve every row to an existing file and fill frame counts (V14EvalDataset needs them for windows)."""
    frame = frame.copy()
    has_path = "path" in frame and frame["path"].astype(str).str.strip().ne("").all()
    manifest_dir = manifest_path.resolve().parent
    if has_path:
        roots = [manifest_dir, manifest_dir.parent] + ([Path(audio_dir)] if audio_dir else [])
        resolved = []
        for raw in frame["path"].astype(str):
            p = Path(raw)
            options = [p] if p.is_absolute() else [r / p for r in roots]
            hit = next((o for o in options if o.is_file()), None)
            if hit is None:
                raise FileNotFoundError(f"Audio not found for manifest path {raw!r}")
            resolved.append(str(hit.resolve()))
        frame["path"] = resolved
    else:
        base = Path(audio_dir) if audio_dir else _discover_audio_dir(input_root, frame["utt_id"].iloc[0])
        paths = []
        for uid in frame["utt_id"]:
            hit = next((base / f"{uid}{ext}" for ext in AUDIO_EXTS if (base / f"{uid}{ext}").is_file()), None)
            if hit is None:
                raise FileNotFoundError(f"Audio not found for {uid} in {base}")
            paths.append(str(hit.resolve()))
        frame["path"] = paths
    frames, rates = [], []
    have = ("num_frames" in frame and "sample_rate" in frame)
    for i, path in enumerate(frame["path"]):
        nf = pd.to_numeric(frame.at[i, "num_frames"], errors="coerce") if have else np.nan
        sr = pd.to_numeric(frame.at[i, "sample_rate"], errors="coerce") if have else np.nan
        if not (np.isfinite(nf) and nf > 0 and np.isfinite(sr) and sr > 0):
            info = sf.info(path)
            nf, sr = info.frames, info.samplerate
        frames.append(int(nf))
        rates.append(int(sr))
    frame["num_frames"] = frames
    frame["sample_rate"] = rates
    frame["duration_sec"] = frame["num_frames"] / frame["sample_rate"]
    if (frame["num_frames"] <= 0).any():
        raise ValueError("Empty audio files in manifest")
    return frame


def resolve_audio_index(frame: pd.DataFrame, index_path: Path) -> pd.DataFrame:
    """Resolve confirmation audio against a verified ``.tar.bin`` shard index parquet."""
    index = _portable_table(index_path)
    required = {"utt_id", "shard_path", "byte_offset", "byte_length", "num_frames", "sample_rate"}
    missing = sorted(required - set(index.columns))
    if missing:
        raise ValueError(f"Audio index {index_path} lacks columns {missing}")
    index = index.copy()
    index["utt_id"] = index["utt_id"].astype(str).str.strip()
    if index["utt_id"].duplicated().any():
        raise ValueError(f"Audio index {index_path} contains duplicate utt_id entries")
    frame_ids = set(frame["utt_id"].astype(str))
    index_ids = set(index["utt_id"])
    if frame_ids != index_ids:
        miss = sorted(frame_ids - index_ids)[:3]
        extra = sorted(index_ids - frame_ids)[:3]
        raise ValueError(f"Audio index utt_id set differs from manifest (missing={miss}, extra={extra})")
    for col in ("byte_offset", "byte_length", "num_frames", "sample_rate"):
        vals = pd.to_numeric(index[col], errors="raise")
        if not np.isfinite(vals).all() or not np.all(vals == np.floor(vals)):
            raise ValueError(f"Audio index column {col} must be finite integers")
        index[col] = vals.astype(np.int64)
    if (index["byte_offset"] < 0).any() or (index["byte_length"] <= 0).any():
        raise ValueError("Audio index requires byte_offset >= 0 and byte_length > 0")
    if (index["num_frames"] <= 0).any() or (index["sample_rate"] <= 0).any():
        raise ValueError("Audio index requires positive num_frames and sample_rate")
    if "audio_sha256" in index.columns:
        digests = index["audio_sha256"].astype(str).str.strip()
        if not digests.map(lambda v: bool(_SHA256.fullmatch(v))).all():
            raise ValueError("Audio index audio_sha256 contains invalid SHA-256 digests")
        index["audio_sha256"] = digests

    complete_path = Path(index_path).parent / "complete.json"
    expected_hashes = None
    if complete_path.is_file():
        complete_data = json.loads(complete_path.read_text())
        if isinstance(complete_data.get("hashes"), dict) and complete_data["hashes"]:
            expected_hashes = complete_data["hashes"]

    base_dir = Path(index_path).resolve().parent
    resolved_paths = {}
    shard_sizes = {}
    for raw_sp in index["shard_path"].astype(str).unique():
        if not raw_sp:
            raise ValueError("Audio index contains empty shard_path")
        sp = Path(raw_sp)
        if not sp.is_absolute():
            cand = (base_dir / sp).resolve()
            if cand.is_file():
                sp = cand
        if not sp.is_file():
            raise FileNotFoundError(f"Audio shard not found: {raw_sp}")
        resolved_sp = str(sp)
        resolved_paths[raw_sp] = resolved_sp
        shard_sizes[resolved_sp] = sp.stat().st_size
        if expected_hashes is not None:
            expected = expected_hashes.get(sp.name)
            if expected is None:
                raise KeyError(f"Audio shard {sp.name!r} missing from complete.json hashes")
            actual = sha256_file(sp)
            if actual != expected.lower():
                raise RuntimeError(f"Audio shard SHA-256 mismatch for {sp.name}: {actual} != {expected}")
    index["shard_path"] = index["shard_path"].astype(str).map(resolved_paths)
    bounds_ok = (index["byte_offset"] + index["byte_length"]) <= index["shard_path"].astype(str).map(shard_sizes)
    if not bounds_ok.all():
        raise ValueError("Audio index slice extends past end of shard file")

    keyed = index.set_index("utt_id").loc[frame["utt_id"].astype(str)].reset_index(drop=True)
    out = frame.copy()
    for col in ("shard_path", "byte_offset", "byte_length", "num_frames", "sample_rate"):
        out[col] = keyed[col].to_numpy()
    if "audio_sha256" in keyed.columns:
        out["audio_sha256"] = keyed["audio_sha256"].to_numpy()
    out["path"] = ""
    out["duration_sec"] = out["num_frames"] / out["sample_rate"]
    return out


# ---------------------------------------------------------------------------------------------- locks
def load_calibrator(path, expected_sha256, lock=None):
    digest = sha256_file(path)
    if not expected_sha256 or not _SHA256.fullmatch(expected_sha256) or digest != expected_sha256.lower():
        raise RuntimeError(f"Calibrator SHA-256 {digest} != expected {expected_sha256}")
    if lock is not None and lock["calibrator"]["sha256"] != digest:
        raise RuntimeError(f"Calibrator SHA-256 {digest} != candidate lock {lock['calibrator']['sha256']}")
    cal = json.loads(Path(path).read_text())
    names = cal["model_names"]
    if cal.get("score_direction") != "higher_is_spoof" or cal["feature_names"] != names or len(set(names)) != len(names):
        raise ValueError("Confirmation requires a score-only higher_is_spoof calibrator with unique members")
    router = cal.get("router")
    if router and list(router.get("feature_names", [])) != list(QUALITY_FEATURES):
        raise ValueError("Locked router features differ from this extractor")
    if lock is not None:
        if set(lock["members"]) != set(names):
            raise ValueError("Candidate lock members disagree with the calibrator")
        if bool(lock.get("router")) != bool(router):
            raise ValueError("Candidate lock and calibrator disagree on the quality router")
    return cal, digest


def _parse_checkpoint_args(values):
    specs = {}
    for value in values or []:
        name, sep, rest = value.partition("=")
        if not sep or not name or not rest or name in specs:
            raise ValueError(f"--checkpoint expects unique NAME=PATH[:SHA256], got {value!r}")
        path, _, tail = rest.rpartition(":")
        if path and _SHA256.fullmatch(tail):
            specs[name] = (path, tail.lower())
        else:
            specs[name] = (rest, None)
    return specs


def _resolve_locked(path, input_root):
    try:
        return _resolve_input_file(path, input_root)
    except FileNotFoundError:
        p = Path(path)
        return _resolve_input_file(str(Path(p.parent.name) / p.name), input_root)


def resolve_checkpoints(names, args, lock) -> dict:
    """Return ``{name: (path, sha256)}`` after verifying every digest; nothing is loaded yet."""
    overrides = _parse_checkpoint_args(args.checkpoint)
    unknown = set(overrides) - set(names)
    if unknown:
        raise ValueError(f"--checkpoint names {sorted(unknown)} are not calibrator members")
    out = {}
    for name in names:
        expected = {
            "lock": (lock or {}).get("members", {}).get(name, {}).get("sha256"),
            "argument": overrides.get(name, (None, None))[1],
            "frozen_v14": V14_FROZEN_SPECS.get(name, {}).get("ckpt_sha256"),
        }
        digests = {v.lower() for v in expected.values() if v}
        if not digests:
            raise ValueError(f"{name}: no expected SHA-256 (lock, NAME=PATH:SHA or frozen V14 spec)")
        if len(digests) > 1:
            raise RuntimeError(f"{name}: expected SHA-256 sources disagree: {expected}")
        if name in overrides:
            path = _resolve_input_file(overrides[name][0], args.input_root)
        elif lock and name in lock.get("members", {}):
            try:
                path = _resolve_locked(lock["members"][name]["path"], args.input_root)
            except FileNotFoundError:
                if name not in V14_FROZEN_SPECS:
                    raise
                path = _discover_checkpoint(Path(args.input_root), V14_FROZEN_SPECS[name]["kernel_slug"])
        elif name in V14_FROZEN_SPECS:
            path = _discover_checkpoint(Path(args.input_root), V14_FROZEN_SPECS[name]["kernel_slug"])
        else:
            raise ValueError(f"{name}: no checkpoint path")
        actual = sha256_file(path)
        if actual != digests.pop():
            raise RuntimeError(f"{name}: checkpoint SHA-256 {actual} does not match the locked digest")
        out[name] = (Path(path), actual)
    return out


def load_member(name, path, digest):
    saved = torch.load(path, map_location="cpu", weights_only=False)  # SHA-256 already verified
    if not isinstance(saved, dict) or saved.get("score_direction") != "higher_is_spoof":
        raise ValueError(f"{name}: checkpoint is not a higher_is_spoof dict")
    if saved.get("arch") not in OPERATIONAL_MIL_ALPHA or saved.get("version") not in (14, 15):
        raise ValueError(f"{name}: unsupported arch/version {saved.get('arch')}/{saved.get('version')}")
    if name in V14_FROZEN_SPECS and saved.get("exp_id") != name:
        raise ValueError(f"{name}: frozen V14 checkpoint exp_id is {saved.get('exp_id')!r}")
    return saved, {"path": str(path), "sha256": digest, "arch": saved["arch"], "backbone": saved.get("backbone"),
                   "mode": saved.get("mode"), "lora_r": int(saved.get("lora_r", 16)), "exp_id": saved.get("exp_id"),
                   "version": saved.get("version"), "best_epoch": saved.get("best_epoch"),
                   "short_policy": str(saved.get("short_policy", "xfa"))}


def _build(saved):
    model = build_detector(arch=saved["arch"], backbone_name=saved["backbone"], mode=saved["mode"],
                           lora_r=int(saved.get("lora_r", 16)), grad_ckpt=False)
    load_trainable_state(model, saved["model_state_dict"])
    return model.eval()


def _build_ranked(saved, rank, world_size):
    """Rank 0 populates any pretrained cache first (Stage 5 convention)."""
    if world_size > 1 and rank != 0:
        dist.barrier()
    model = _build(saved)
    if world_size > 1 and rank == 0:
        dist.barrier()
    return model


# ---------------------------------------------------------------------------------------------- scoring
def _frames_from_windows(ds, merged, logit_key, mil_key):
    win = pd.DataFrame({"row": merged["row"], "win": merged["win"], "label": merged["label"],
                        "logit": merged[logit_key], "mil_logit": merged[mil_key]})
    if win["row"].nunique() != len(ds.df):
        raise RuntimeError(f"Expected {len(ds.df)} utterances, scored {win['row'].nunique()}")
    labels, logit, mil, rows = aggregate_utterance_scores(
        merged["row"], merged["label"], merged[logit_key], merged[mil_key], mode="mean")
    sub = ds.df.iloc[rows].reset_index(drop=True)
    utt = pd.DataFrame({"utt_id": sub["utt_id"].astype(str).tolist(), "speaker_id": sub["speaker_id"].astype(str).tolist(),
                        "label": labels, "attack_id": sub["attack_id"].astype(str).tolist(), "logit": logit,
                        "mil_logit": mil})
    win["utt_id"] = win["row"].map(lambda r: str(ds.df.at[int(r), "utt_id"]))
    return utt, win


@torch.no_grad()
def score_shared(dual, ds, device, *, batch_size, num_workers, rank, world_size, slot_names):
    """One pass of ``SharedXLSRDualHead`` with the Stage 5 sampler, gather and mean window aggregation."""
    dual.eval()
    sampler = DistributedEvalSampler(ds, rank, world_size) if world_size > 1 else None
    loader = DataLoader(ds, batch_size=batch_size, sampler=sampler, shuffle=False, num_workers=num_workers,
                        pin_memory=device.type == "cuda", persistent_workers=num_workers > 0)
    local = {"row": [], "win": [], "label": []}
    for slot in slot_names:
        local[f"{slot}__logit"], local[f"{slot}__mil_logit"] = [], []
    for wave, mask, y, row_idx, win in loader:
        wave, mask = wave.to(device, non_blocking=True), mask.to(device, non_blocking=True)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            outputs = dual(wave, mask)
        local["row"].extend(row_idx.tolist())
        local["win"].extend(win.tolist())
        local["label"].extend(y.tolist())
        for slot in slot_names:
            local[f"{slot}__logit"].extend(outputs[slot]["logit"].float().cpu().tolist())
            local[f"{slot}__mil_logit"].extend(outputs[slot].get("mil_logit", outputs[slot]["logit"]).float().cpu().tolist())
    merged = _gather_dict_lists(local, world_size)
    return {name: _frames_from_windows(ds, merged, f"{slot}__logit", f"{slot}__mil_logit")
            for slot, name in slot_names.items()}


def _quality_features(frame, rank, world_size):
    part = frame.iloc[rank::world_size] if world_size > 1 else frame
    cols = [col for col in ("path", "shard_path", "byte_offset", "byte_length") if col in part.columns]
    local = quality_frame(part[cols])
    local["row"] = part.index.to_numpy()
    if world_size > 1:
        gathered = [None] * world_size
        dist.all_gather_object(gathered, local.to_dict("records"))
        local = pd.DataFrame([r for chunk in gathered for r in chunk])
    q = local.set_index("row").sort_index()
    if len(q) != len(frame) or not np.array_equal(q.index.to_numpy(), frame.index.to_numpy()):
        raise RuntimeError("Quality features do not cover every manifest row")
    return q.reset_index(drop=True)


# ---------------------------------------------------------------------------------------------- CLI
def _parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp-id", default=None)
    parser.add_argument("--panel", choices=PANELS, required=True)
    parser.add_argument("--manifest", help="CSV/parquet; eval_18k defaults to eval_manifest.csv under --input-root")
    parser.add_argument("--expected-manifest-sha256", default=None,
                        help="Defaults to the preregistered digest for f1 and external_itw")
    parser.add_argument("--reference-scores", help="eval_18k: archived Stage 5 utterance parquet to align against")
    parser.add_argument("--audio-dir", default=None)
    parser.add_argument("--audio-index", default=None, help="Optional .tar.bin shard index parquet for packed audio")
    parser.add_argument("--candidate-lock", default=None)
    parser.add_argument("--checkpoint", action="append", default=[], metavar="NAME=PATH[:SHA256]")
    parser.add_argument("--calibrator-path", default=None)
    parser.add_argument("--expected-calibrator-sha256", required=True)
    parser.add_argument("--shared-xlsr-base-sha256", default=None)
    parser.add_argument("--deploy-variant", choices=VARIANTS, default=None)
    parser.add_argument("--short-policy", choices=("xfa", "mask_zero"), default=None)
    parser.add_argument("--min-speakers-per-class", type=int, default=ITW_MIN_SPEAKERS_PER_CLASS)
    parser.add_argument("--eval-batch-size", type=int, default=48)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--input-root", default="/kaggle/input")
    parser.add_argument("--out-dir", required=True)
    return parser


def _prepare(args):
    """Every pre-scoring guard. Returns the validated inputs; loads no model weights."""
    lock = lock_sha = None
    if args.candidate_lock:
        lock_path = _resolve_input_file(args.candidate_lock, args.input_root)
        lock = json.loads(Path(lock_path).read_text())
        lock_sha = sha256_file(lock_path)
    cal_arg = args.calibrator_path
    if cal_arg is None and lock is not None:
        cal_arg = str(Path(lock_path).parent / lock["calibrator"]["path"])
    if cal_arg is None:
        raise ValueError("--calibrator-path (or --candidate-lock) is required")
    cal_path = _resolve_input_file(cal_arg, args.input_root)
    calibrator, cal_sha = load_calibrator(cal_path, args.expected_calibrator_sha256, lock)
    names = list(calibrator["model_names"])

    lock_variant = (lock or {}).get("deploy_variant")
    variant = args.deploy_variant or lock_variant or ("duo_fp16" if len(names) == 2 else "default_trio_fp16")
    trio = {"default_trio_fp16", "shared_xlsr_trio_fp16"}
    if lock_variant and variant != lock_variant and not {variant, lock_variant} <= trio:
        raise ValueError(f"--deploy-variant {variant} conflicts with the locked {lock_variant}")
    if (variant == "duo_fp16") != (len(names) == 2) or len(names) not in (2, 3):
        raise ValueError(f"Deploy variant {variant} does not fit {len(names)} calibrator members")

    checkpoints = resolve_checkpoints(names, args, lock)
    members = {}
    for name, (path, digest) in checkpoints.items():
        saved, meta = load_member(name, path, digest)
        alpha = float((calibrator.get("mil_alpha") or {}).get(name, 0.0))
        if not math.isclose(alpha, OPERATIONAL_MIL_ALPHA[meta["arch"]]):
            raise ValueError(f"{name}: calibrator mil_alpha {alpha} differs from the operational readout")
        meta["mil_alpha"] = alpha
        members[name] = (saved, meta)
    policies = {meta["short_policy"] for _, meta in members.values()}
    short_policy = args.short_policy or (lock or {}).get("short_policy") or (policies.pop() if len(policies) == 1 else None)
    if short_policy is None or any(meta["short_policy"] != short_policy for _, meta in members.values()):
        raise ValueError(f"Members disagree with the short-audio policy {short_policy!r}")
    if lock and lock.get("short_policy") not in (None, short_policy):
        raise ValueError("--short-policy conflicts with the candidate lock")
    slots = None
    if variant == "shared_xlsr_trio_fp16":
        slots = {ARCH_TO_SLOT[m["arch"]]: n for n, (_, m) in members.items() if m["arch"] in ARCH_TO_SLOT}
        if set(slots) != {"aasist", "nes2net"}:
            raise ValueError("shared_xlsr_trio_fp16 needs one SLS-AASIST and one Nes2Net-X member")
        for name in slots.values():
            meta = members[name][1]
            if meta["mode"] != "lora" or resolve_backbone_name(meta["backbone"]) != XLSR_BACKBONE:
                raise ValueError(f"{name}: shared XLS-R requires a LoRA {XLSR_BACKBONE} member")

    if args.manifest:
        manifest_path = _resolve_input_file(args.manifest, args.input_root)
    elif args.panel == "eval_18k":
        manifest_path = _discover_eval_manifest(Path(args.input_root))
    else:
        raise ValueError(f"--manifest is required for panel {args.panel}")
    manifest_sha = sha256_file(manifest_path)
    expected_manifest = args.expected_manifest_sha256 or FROZEN_MANIFEST_SHA256.get(args.panel)
    if expected_manifest and manifest_sha != expected_manifest.lower():
        raise RuntimeError(f"{args.panel} manifest SHA-256 {manifest_sha} != expected {expected_manifest}")
    frame = normalize_manifest(read_manifest(manifest_path), args.panel)
    checks = validate_panel(frame, args.panel, min_speakers_per_class=args.min_speakers_per_class)
    if args.panel == "eval_18k":
        if not args.reference_scores:
            raise ValueError("eval_18k requires --reference-scores (archived Stage 5 utterance parquet)")
        checks["stage5_alignment"] = check_reference_alignment(
            frame, _resolve_input_file(args.reference_scores, args.input_root))
    if args.audio_index:
        frame = resolve_audio_index(frame, _resolve_input_file(args.audio_index, args.input_root))
    else:
        frame = resolve_audio(frame, Path(manifest_path), args.audio_dir, args.input_root)
    frame["row"] = np.arange(len(frame), dtype=np.int64)
    return {
        "lock": lock, "lock_sha256": lock_sha, "calibrator": calibrator, "calibrator_path": cal_path,
        "calibrator_sha256": cal_sha, "variant": variant, "variant_override": bool(lock_variant and variant != lock_variant),
        "members": members, "short_policy": short_policy, "slots": slots, "manifest_path": manifest_path,
        "manifest_sha256": manifest_sha, "frame": frame, "checks": checks,
    }


def main(argv=None):
    started = time.perf_counter()
    parser = _parser()
    args = parser.parse_args(argv)
    if args.eval_batch_size < 1 or args.num_workers < 0:
        parser.error("--eval-batch-size must be positive and --num-workers non-negative")
    exp_id = args.exp_id or f"v15-step6-{args.panel.replace('_', '-')}"
    rank, world_size, local_rank = setup_distributed()
    device = torch.device("cuda", local_rank) if world_size > 1 else choose_device(args.device)
    out = Path(args.out_dir).resolve()
    run, summary, report = None, None, None
    try:
        seed_all(1337)
        if rank == 0:
            out.mkdir(parents=True, exist_ok=True)
            if any(out.iterdir()):
                raise FileExistsError(f"Expected an empty output directory, got {out}")
        prep = _prepare(args)  # all hash, lock and leakage guards before any inference
        calibrator, frame = prep["calibrator"], prep["frame"]
        names = list(calibrator["model_names"])
        router_enabled = bool(calibrator.get("router"))
        if rank == 0:
            print(f"[confirm] {args.panel}: {len(frame):,} utts, variant={prep['variant']}, "
                  f"calibrator={prep['calibrator_sha256'][:12]}, router={router_enabled}, world_size={world_size}", flush=True)
            run = init_offline_run(
                exp_id=exp_id, run_name=f"{exp_id}-{prep['variant']}", group="v15-step6", job_type="confirm",
                config={"panel": args.panel, "deploy_variant": prep["variant"], "calibrator_sha256": prep["calibrator_sha256"],
                        "manifest_sha256": prep["manifest_sha256"], "n_utterances": int(len(frame)),
                        "checkpoints": {n: m["sha256"] for n, (_, m) in prep["members"].items()},
                        "router_enabled": router_enabled, "short_policy": prep["short_policy"], "world_size": world_size},
                tags=["v15", "step6", "confirm", args.panel], notes="Frozen one-shot confirmation scoring", wandb_dir=out,
            )

        ds = V14EvalDataset(frame, max_windows=EVAL_MAX_WINDOWS, short_policy=prep["short_policy"])
        utt_frames, win_frames, timing = {}, {}, {}
        shared_names = set(prep["slots"].values()) if prep["slots"] else set()
        if prep["slots"]:
            began = time.perf_counter()
            pair = {slot: _build_ranked(prep["members"][name][0], rank, world_size) for slot, name in prep["slots"].items()}
            dual = SharedXLSRDualHead(pair["aasist"], pair["nes2net"],
                                      expected_base_sha256=args.shared_xlsr_base_sha256 or (prep["lock"] or {}).get("shared_xlsr_base_sha256"))
            del pair
            dual = dual.to(device).eval()
            scored = score_shared(dual, ds, device, batch_size=args.eval_batch_size, num_workers=args.num_workers,
                                  rank=rank, world_size=world_size, slot_names=prep["slots"])
            prep["shared_base_sha256"] = dual.base_sha256
            for name, (utt, win) in scored.items():
                utt_frames[name], win_frames[name] = utt, win
                timing[name] = time.perf_counter() - began
            del dual
        for name in names:
            if name in shared_names:
                continue
            began = time.perf_counter()
            model = _build_ranked(prep["members"][name][0], rank, world_size).to(device)
            utt_frames[name], win_frames[name] = score_eval_dataset(
                model, ds, device, batch_size=args.eval_batch_size, num_workers=args.num_workers,
                rank=rank, world_size=world_size)
            timing[name] = time.perf_counter() - began
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if world_size > 1:
                dist.barrier()
        quality = _quality_features(frame, rank, world_size) if router_enabled else None
        if rank != 0:
            return None

        merged = frame[["row", "utt_id", "speaker_id", "label", "attack_id", "codec_id"]].copy()
        windows = None
        utt_blended, win_blended = {}, {}
        for name in names:
            alpha = prep["members"][name][1]["mil_alpha"]
            udf = utt_frames[name].set_index("utt_id", verify_integrity=True).loc[merged["utt_id"]]
            if not np.array_equal(udf["label"].to_numpy(dtype=np.int64), merged["label"].to_numpy(dtype=np.int64)):
                raise RuntimeError(f"{name}: label alignment mismatch")
            logit, mil = udf["logit"].to_numpy(dtype=np.float64), udf["mil_logit"].to_numpy(dtype=np.float64)
            utt_blended[name] = blend_model_scores(logit, mil, alpha)
            merged[f"{name}__logit"], merged[f"{name}__mil_logit"], merged[f"{name}__blended"] = logit, mil, utt_blended[name]
            w = win_frames[name].sort_values(["row", "win"]).reset_index(drop=True)
            if windows is None:
                windows = w[["row", "win", "utt_id", "label"]].copy()
            elif not w[["row", "win"]].equals(windows[["row", "win"]]):
                raise RuntimeError(f"{name}: window schedule differs between members")
            win_blended[name] = blend_model_scores(w["logit"], w["mil_logit"], alpha)
            windows[f"{name}__logit"], windows[f"{name}__mil_logit"] = w["logit"].to_numpy(), w["mil_logit"].to_numpy()
            windows[f"{name}__blended"] = win_blended[name]
        llr, info = apply_v15_calibrator(calibrator, utt_blended, quality)
        win_quality = quality.iloc[windows["row"].to_numpy()].reset_index(drop=True) if quality is not None else None
        win_llr, _ = apply_v15_calibrator(calibrator, win_blended, win_quality)
        nonfinite = int((~np.isfinite(llr)).sum() + (~np.isfinite(win_llr)).sum())
        if nonfinite:
            raise FloatingPointError(f"{nonfinite} non-finite calibrated scores")
        merged["ensemble_llr"] = llr
        windows["window_llr"] = win_llr
        first = windows.loc[windows["win"] == 0].set_index("row")["window_llr"]
        if len(first) != len(merged):
            raise RuntimeError("Every utterance needs a first window")
        merged["first_window_llr"] = first.loc[merged["row"]].to_numpy()
        if router_enabled:
            merged["global_llr"] = info["global_llr"]
            for key in ("router_applied", "router_confidence", "router_group"):
                merged[key] = info[key]
            for feature in (*QUALITY_FEATURES, "quality_supported"):
                merged[f"q_{feature}"] = quality[feature].to_numpy()
        merged["panel"] = args.panel

        y = merged["label"].to_numpy(dtype=np.int64)
        attacks = merged["attack_id"].astype(str).to_numpy()
        codecs = merged["codec_id"].astype(str).to_numpy()
        threshold = float(calibrator.get("optimal_threshold", DCF_LLR_THRESHOLD))
        metrics = evaluate_condition_metrics(y, llr, attacks, EVAL_FAMILIES, clean_thr=threshold)
        metrics["act_dcf_frozen_threshold"] = float(act_dcf(y, llr, thr=threshold))
        metrics["frozen_threshold"] = threshold
        if (codecs != "").any():
            metrics["per_codec"] = per_codec(y, llr, codecs)
        first_scores = merged["first_window_llr"].to_numpy()
        metrics["first_window"] = {"min_dcf": float(min_dcf(y, first_scores)[0]), "eer": float(eer(y, first_scores)[0]),
                                   "accuracy_at_frozen_threshold": float(np.mean((first_scores >= threshold) == y))}
        individual = {n: {"eer": float(eer(y, utt_blended[n])[0]), "min_dcf": float(min_dcf(y, utt_blended[n])[0])}
                      for n in names}
        report = {
            "version": 15, "stage": "v15-step6-confirm", "panel": args.panel, "exp_id": exp_id,
            "n_utterances": int(len(merged)), "n_bona_fide": int((y == 0).sum()), "n_spoof": int((y == 1).sum()),
            "n_speakers": int(merged["speaker_id"].nunique()), "n_windows": int(len(windows)),
            "manifest": str(prep["manifest_path"]), "manifest_sha256": prep["manifest_sha256"],
            "pre_scoring_checks": prep["checks"],
            "frozen_default_overrides": {
                "expected_manifest_sha256": args.expected_manifest_sha256,
                "frozen_manifest_sha256": FROZEN_MANIFEST_SHA256.get(args.panel),
                "min_speakers_per_class": int(args.min_speakers_per_class),
                "min_speakers_per_class_relaxed": bool(args.min_speakers_per_class < ITW_MIN_SPEAKERS_PER_CLASS),
                "audio_dir": args.audio_dir, "audio_index": args.audio_index,
                "reference_scores": args.reference_scores,
            },
            "calibrator_path": str(prep["calibrator_path"]),
            "calibrator_sha256": prep["calibrator_sha256"], "calibrator_method": calibrator.get("method"),
            "hypothesis": calibrator.get("hypothesis", "v14_frozen"), "candidate_lock_sha256": prep["lock_sha256"],
            "deploy_variant": prep["variant"], "deploy_variant_override": prep["variant_override"],
            "shared_xlsr_base_sha256": prep.get("shared_base_sha256"), "short_policy": prep["short_policy"],
            "precision": "cuda_autocast_fp16" if device.type == "cuda" else "fp32",
            "members": {n: m for n, (_, m) in prep["members"].items()}, "router_enabled": router_enabled,
            "router": None if not router_enabled else {
                "applied_fraction": float(np.mean(info["router_applied"])),
                "unsupported_fraction": float(1.0 - quality["quality_supported"].mean()),
                "group_counts": {str(k): int(v) for k, v in pd.Series(info["router_group"]).value_counts().items()},
            },
            "io_error_count": 0, "nonfinite_count": nonfinite, "world_size": world_size,
            "metrics": metrics, "individual_members": individual,
            "timing_sec": {"per_member": timing, "wall": time.perf_counter() - started},
        }
        merged.to_parquet(out / f"{args.panel}_utt_scores.parquet", index=False)
        windows.to_parquet(out / f"{args.panel}_win_scores.parquet", index=False)
        write_json(out / "confirm_eval_report.json", _sanitize(report))
        summary = {"run_status": "completed", "panel": args.panel, "eer": metrics["eer"], "min_dcf": metrics["min_dcf"],
                   "act_dcf_frozen_threshold": metrics["act_dcf_frozen_threshold"], "cllr": metrics["cllr"],
                   "n_utterances": int(len(merged))}
        run.log({f"confirm/{k}": v for k, v in summary.items() if isinstance(v, (int, float))})
        run.summary.update(summary)
    except Exception as exc:
        if run is not None:
            run.summary.update({"run_status": "failed", "error": str(exc)[:500]})
        raise
    finally:
        try:
            if run is not None:
                finish_offline_run(run, summary or {"run_status": "failed"})
        finally:
            teardown_distributed(world_size)
    _complete(out, Path(run.dir).parent)
    print(json.dumps({"status": "COMPLETED", "panel": args.panel, **{k: summary[k] for k in ("eer", "min_dcf", "cllr")}},
                     indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
