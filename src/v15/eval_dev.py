"""Batch scorer for checkpoints (and a frozen calibrator) on the verified V15 Step 2 dev bank."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path

os.environ["WANDB_MODE"] = "offline"

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist

from src.v14.calibrate_ensemble import apply_calibrator
from src.v14.metrics import act_dcf, cllr, eer
from src.v14.models import build_detector, load_trainable_state
from src.v14.train import (
    V14EvalDataset, choose_device, score_eval_dataset, setup_distributed, teardown_distributed,
)

from .config import OPERATIONAL_MIL_ALPHA, REPO_ROOT, V14_FROZEN_SPECS
from .train import (
    _canonical_identity, _complete, _discover_named, _memory_peaks, _portable_table, _readout_report,
    _resolve_input_file, _resolve_optional, _validate, finish_offline_run, init_offline_run, sha256_file,
    write_json,
)

_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
OUTPUT_COLUMNS = ["utt_id", "speaker_id", "label", "attack_id", "condition", "codec_id",
                  "dev_partition", "cal_fold", "logit", "mil_logit", "blended"]


def parse_checkpoint_specs(values):
    """Parse ``NAME=PATH`` / ``NAME=PATH:EXPECTED_SHA256`` and enforce frozen V14 digests."""
    specs = {}
    for value in values:
        name, separator, rest = value.partition("=")
        if not separator or not _NAME.fullmatch(name) or not rest:
            raise ValueError(f"--checkpoint expects NAME=PATH[:SHA256], got {value!r}")
        path, _, tail = rest.rpartition(":")
        if path and _SHA256.fullmatch(tail):
            expected = tail.lower()
        else:
            path, expected = rest, None
        frozen = V14_FROZEN_SPECS.get(name, {}).get("ckpt_sha256")
        if frozen is not None:
            if expected is not None and expected != frozen:
                raise ValueError(f"{name}: supplied SHA-256 disagrees with the frozen V14 digest")
            expected = frozen
        if name in specs:
            raise ValueError(f"Duplicate checkpoint name {name!r}")
        specs[name] = (Path(path), expected)
    if not specs:
        raise ValueError("At least one --checkpoint is required")
    return specs


def _load_split(path):
    split = json.loads(Path(path).read_text())
    panel = {str(uid): str(speaker) for uid, speaker in split["dev_2400_panel"].items()}
    folds = {}
    for key, fold in split["dev_cal_folds"].items():
        folds[int(key)] = set(map(str, fold["utterance_ids"]))
    if not panel or not folds:
        raise ValueError("Dev split lacks a checkpoint panel or calibration folds")
    seen = set(panel)
    for key, ids in sorted(folds.items()):
        if seen & ids:
            raise ValueError(f"Dev split partitions overlap at calibration fold {key}")
        seen |= ids
    return panel, folds


def _annotate_partitions(frame, panel, folds, name):
    """Attach ``dev_partition`` / ``cal_fold`` and reject rows outside, or inconsistent with, the split."""
    owner = {uid: ("ckpt", -1) for uid in panel}
    owner.update({uid: (f"cal_{k}", k) for k, ids in folds.items() for uid in ids})
    ids = frame["utt_id"].astype(str)
    unknown = sorted(set(ids) - set(owner))
    if unknown:
        raise ValueError(f"{name}: {len(unknown)} rows are outside the frozen dev split, e.g. {unknown[:5]}")
    frame = frame.copy()
    frame["dev_partition"] = [owner[uid][0] for uid in ids]
    frame["cal_fold"] = pd.Series([owner[uid][1] for uid in ids], index=frame.index, dtype="int64")
    wrong = [uid for uid, speaker in zip(ids, frame["speaker_id"].astype(str)) if uid in panel and panel[uid] != speaker]
    if wrong:
        raise ValueError(f"{name}: speaker_id disagrees with dev_2400_panel for {wrong[:5]}")
    return frame


def _check_existing_partition_columns(original, frame, name):
    if "dev_partition" in original:
        stated = original["dev_partition"].astype(str).to_numpy()
        expected = frame["dev_partition"].to_numpy()
        ok = (stated == expected) | ((stated == "cal") & np.char.startswith(expected.astype(str), "cal_"))
        if not ok.all():
            raise ValueError(f"{name}: dev_partition column disagrees with the frozen dev split")
    if "cal_fold" in original:
        stated = pd.to_numeric(original["cal_fold"], errors="coerce").fillna(-1).astype("int64").to_numpy()
        if (stated != frame["cal_fold"].to_numpy()).any():
            raise ValueError(f"{name}: cal_fold column disagrees with the frozen dev split")


def _resolve_args(args):
    """Resolve file-valued arguments against ``--input-root`` in place (idempotent)."""
    root = args.input_root
    for name in ("dev_table", "dev_split_json", "calibrator_path"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(args, name, _resolve_optional(value, root))
    channels = getattr(args, "dev_channels_table", None)
    if channels is not None and str(channels).lower() != "none":
        args.dev_channels_table = _resolve_optional(channels, root)
    return args


def load_dev_frame(args):
    """Clean plus coded dev rows with ``codec_id = condition`` and verified frozen-split partitions."""
    _resolve_args(args)
    clean_path = args.dev_table or _discover_named(args.input_root, ("dev_clean_index.parquet",), required=True)
    channels_path = None
    if not args.clean_only and (args.dev_channels_table or "").lower() != "none":
        channels_path = args.dev_channels_table or _discover_named(
            args.input_root, ("dev_codec_shards.parquet", "v15_dev_channels.parquet", "dev_channels.parquet"),
        )
    clean = _canonical_identity(_portable_table(clean_path), "Clean dev")
    clean["condition"] = "clean"
    frames = [clean]
    if channels_path:
        channels = _portable_table(channels_path)
        if "condition" not in channels and "codec_family" in channels:
            channels["condition"] = channels["codec_family"]
        if "condition" not in channels or channels["condition"].isna().any() or (channels["condition"] == "clean").any():
            raise ValueError("Dev channel rows require a non-clean condition")
        channels = _canonical_identity(channels, "Dev channels")
        meta = ["utt_id", "speaker_id", "label", "attack_id"]
        roots = channels[meta].fillna("").astype(str).drop_duplicates()
        known = clean[meta].fillna("").astype(str)
        if len(roots.merge(known, on=meta)) != len(roots):
            raise ValueError("Dev channel metadata does not match the clean dev roots")
        frames.append(channels)
    if clean["utt_id"].duplicated().any():
        raise ValueError("Clean dev IDs must be unique")

    split_sha = None
    if args.dev_split_json and str(args.dev_split_json).lower() != "none":
        split_sha = sha256_file(args.dev_split_json)
        panel, folds = _load_split(args.dev_split_json)
        annotated = []
        for frame, label in zip(frames, ("Clean dev", "Dev channels")):
            part = _annotate_partitions(frame, panel, folds, label)
            _check_existing_partition_columns(frame, part, label)
            annotated.append(part)
        frames = annotated
    else:
        if args.partition != "all":
            raise ValueError("--partition other than 'all' requires a --dev-split-json")
        frames = [frame.assign(dev_partition="unverified", cal_fold=-1) for frame in frames]

    dev = pd.concat(frames, ignore_index=True)
    if args.partition == "ckpt":
        dev = dev.loc[dev["dev_partition"] == "ckpt"]
    elif args.partition == "cal":
        dev = dev.loc[dev["dev_partition"].str.startswith("cal_")]
    dev = dev.reset_index(drop=True)
    if dev.empty:
        raise ValueError(f"No dev rows remain for --partition {args.partition}")
    dev["attack_id"] = dev["attack_id"].fillna("")
    dev["codec_id"] = dev["condition"]
    if dev.duplicated(["utt_id", "condition"]).any():
        raise ValueError("Dev rows must be unique per (utt_id, condition)")
    if (dev.loc[dev["label"] == 1, "attack_id"] == "").any():
        raise ValueError("Every spoof dev row needs an attack ID")
    for condition, rows in dev.groupby("condition"):
        if set(rows["label"]) != {0, 1}:
            raise ValueError(f"Dev condition {condition!r} requires both classes")
        ckpt_rows = rows.loc[rows["dev_partition"] == "ckpt"]
        if len(ckpt_rows) and set(ckpt_rows["label"]) != {0, 1}:
            raise ValueError(f"Checkpoint panel condition {condition!r} requires both classes")
    return dev, split_sha


def _load_checkpoint(name, path, expected_sha):
    actual = sha256_file(path)
    if expected_sha is not None and actual != expected_sha:
        raise RuntimeError(f"{name}: checkpoint SHA-256 {actual} != expected {expected_sha}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)  # SHA-256 verified above
    if not isinstance(ckpt, dict):
        raise ValueError(f"{name}: checkpoint must be a dict")
    arch = ckpt.get("arch")
    if arch not in OPERATIONAL_MIL_ALPHA:
        raise ValueError(f"{name}: checkpoint arch {arch!r} is unsupported")
    state = ckpt.get("model_state_dict") or ckpt.get("state_dict")
    if state is None:
        state = ckpt if all(isinstance(value, torch.Tensor) for value in ckpt.values()) else None
    if not state:
        raise ValueError(f"{name}: checkpoint has no model state")
    alpha = ckpt.get("eval_mil_alpha")
    meta = {
        "arch": arch, "backbone": ckpt.get("backbone") or "facebook/wav2vec2-xls-r-300m",
        "mode": ckpt.get("mode") or "lora", "lora_r": int(ckpt.get("lora_r") or 16),
        "eval_mil_alpha": float(OPERATIONAL_MIL_ALPHA[arch] if alpha is None else alpha),
        "sha256": actual, "path": str(path),
    }
    return state, meta


def _finite(value):
    return float(value) if value is not None and math.isfinite(value) else None


def _block(frame, score="blended"):
    """Pooled and macro metrics for one slice; clean-condition attacks and every condition must be scorable."""
    labels, scores = frame["label"].to_numpy(), frame[score].to_numpy()
    return {
        "n_rows": int(len(frame)), "n_utterances": int(frame["utt_id"].nunique()),
        "eer": float(eer(labels, scores)[0]), "act_dcf": float(act_dcf(labels, scores)),
        "cllr": float(cllr(labels, scores)), **_readout_report(frame, score),
    }


def _breakdown(frame, score="blended"):
    result = {"overall": _block(frame, score)}
    slices = {}
    if (frame["dev_partition"] == "ckpt").any():
        slices["ckpt"] = frame["dev_partition"] == "ckpt"
    if frame["dev_partition"].str.startswith("cal_").any():
        slices["cal"] = frame["dev_partition"].str.startswith("cal_")
        for fold in sorted(set(frame.loc[slices["cal"], "cal_fold"])):
            slices[f"cal_{fold}"] = frame["cal_fold"] == fold
    for key, mask in slices.items():
        try:
            result[key] = _block(frame.loc[mask], score)
        except (ValueError, ZeroDivisionError, KeyError) as exc:
            result[key] = {"error": f"{type(exc).__name__}: {exc}"}
    return result


def _output_frame(frame, dev, keep_window=False):
    frame = frame.copy()
    for key in ("dev_partition", "cal_fold", "codec_id", "condition", "speaker_id", "attack_id"):
        if key not in frame or key in ("dev_partition", "cal_fold"):
            frame[key] = frame["row"].map(dev[key])
    columns = OUTPUT_COLUMNS + (["row", "win"] if keep_window else [])
    return frame[columns].reset_index(drop=True)


def _load_calibrator(path, expected_sha, names):
    actual = sha256_file(path)
    if expected_sha is not None and actual != expected_sha.lower():
        raise RuntimeError(f"Calibrator SHA-256 {actual} != expected {expected_sha}")
    calibrator = json.loads(Path(path).read_text())
    members = list(calibrator["model_names"])
    missing = sorted(set(members) - set(names))
    if missing:
        raise ValueError(f"Calibrator members lack a --checkpoint: {missing}")
    if len(calibrator["feature_names"]) > len(members):
        raise ValueError("QMF calibrators are not supported by eval_dev")
    return calibrator, actual


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-id", default="v15-step2-dev-eval")
    parser.add_argument("--input-root", default="/kaggle/input")
    parser.add_argument("--dev-table")
    parser.add_argument("--dev-channels-table")
    parser.add_argument("--clean-only", action="store_true", help="Skip coded dev shards")
    parser.add_argument("--dev-split-json", default=str(REPO_ROOT / "experiments/v15/dev_split.json"))
    parser.add_argument("--partition", choices=("all", "ckpt", "cal"), default="all")
    parser.add_argument("--checkpoint", action="append", required=True,
                        help="NAME=PATH or NAME=PATH:EXPECTED_SHA256 (repeatable)")
    parser.add_argument("--calibrator-path")
    parser.add_argument("--expected-calibrator-sha256")
    parser.add_argument("--short-policy", choices=("xfa", "mask_zero"), default="xfa")
    parser.add_argument("--eval-batch-size", type=int, default=48)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--notes", default="")
    return parser


def main(argv=None):
    started = time.perf_counter()
    parser = _parser()
    args = parser.parse_args(argv)
    if args.eval_batch_size < 1 or args.num_workers < 0:
        parser.error("--eval-batch-size must be positive and --num-workers non-negative")
    if args.expected_calibrator_sha256 and not args.calibrator_path:
        parser.error("--expected-calibrator-sha256 requires --calibrator-path")
    try:
        specs = parse_checkpoint_specs(args.checkpoint)
    except ValueError as exc:
        parser.error(str(exc))
    _resolve_args(args)
    specs = {name: (_resolve_input_file(path, args.input_root), expected) for name, (path, expected) in specs.items()}

    rank, world_size, local_rank = setup_distributed()
    device = torch.device("cuda", local_rank) if world_size > 1 else choose_device(args.device)
    out = Path(args.out_dir).resolve()
    run = None
    summary = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        if rank == 0:
            out.mkdir(parents=True, exist_ok=True)
            if any(out.iterdir()):
                raise FileExistsError(f"Expected an empty output directory, got {out}")
            (out / "scores").mkdir()
        if world_size > 1:
            dist.barrier()
        dev, split_sha = load_dev_frame(args)
        calibrator = calibrator_sha = None
        if args.calibrator_path:
            calibrator, calibrator_sha = _load_calibrator(args.calibrator_path, args.expected_calibrator_sha256, specs)
        if rank == 0:
            run = init_offline_run(
                exp_id=args.exp_id, run_name=f"{args.exp_id}-{args.partition}", group=args.exp_id, job_type="eval",
                config={**vars(args), "world_size": world_size, "dev_split_sha256": split_sha,
                        "dev_rows": len(dev), "dev_conditions": dev["condition"].value_counts().to_dict(),
                        "dev_partitions": dev["dev_partition"].value_counts().to_dict(),
                        "checkpoint_names": sorted(specs)},
                tags=["v15", "dev-eval", device.type], notes=args.notes or "Frozen Step 2 dev-bank scoring",
                wandb_dir=out,
            )
        startup = time.perf_counter() - started

        report = {
            "version": 15, "exp_id": args.exp_id, "partition": args.partition, "dev_split_sha256": split_sha,
            "short_policy": args.short_policy, "dev_rows": int(len(dev)),
            "dev_utterances": int(dev["utt_id"].nunique()),
            "dev_conditions": {key: int(value) for key, value in dev["condition"].value_counts().sort_index().items()},
            "dev_partitions": {key: int(value) for key, value in dev["dev_partition"].value_counts().sort_index().items()},
            "checkpoints": {}, "models": {},
        }
        utterance_frames, timing = {}, {}
        for name, (path, expected) in specs.items():
            began = time.perf_counter()
            state, meta = _load_checkpoint(name, path, expected)
            if world_size > 1 and rank != 0:
                dist.barrier()
            model = build_detector(
                arch=meta["arch"], backbone_name=meta["backbone"], mode=meta["mode"], lora_r=meta["lora_r"],
            )
            load_trainable_state(model, state)
            model = model.to(device).eval()
            if world_size > 1 and rank == 0:
                dist.barrier()
            _, utterances, windows = _validate(model, dev, args, device, rank, world_size, meta["eval_mil_alpha"])
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            utterances = _output_frame(utterances, dev)
            windows = _output_frame(windows, dev, keep_window=True)
            expected_order = dev[["utt_id", "condition"]].astype(str).reset_index(drop=True)
            if not utterances[["utt_id", "condition"]].astype(str).equals(expected_order):
                raise RuntimeError(f"{name}: scored utterances are not aligned with the dev rows")
            utterance_frames[name] = utterances
            timing[name] = time.perf_counter() - began
            report["checkpoints"][name] = meta
            if rank == 0:
                utterances.to_parquet(out / "scores" / f"{name}_utt.parquet", index=False)
                windows.to_parquet(out / "scores" / f"{name}_win.parquet", index=False)
                report["models"][name] = _breakdown(utterances)

        if calibrator is not None:
            members = calibrator["model_names"]
            for member in members:
                alpha = float((calibrator.get("mil_alpha") or {}).get(member, 0.0))
                if not math.isclose(alpha, report["checkpoints"][member]["eval_mil_alpha"], abs_tol=1e-12):
                    raise ValueError(f"{member}: calibrator mil_alpha {alpha} != checkpoint eval_mil_alpha")
            base = utterance_frames[members[0]]
            for member in members[1:]:
                if not utterance_frames[member][["utt_id", "condition"]].equals(base[["utt_id", "condition"]]):
                    raise RuntimeError("Calibrator members were scored on different dev rows")
            fused = base.drop(columns=["logit", "mil_logit", "blended"]).copy()
            fused["blended"] = apply_calibrator(
                calibrator, {member: utterance_frames[member]["blended"].to_numpy() for member in members},
            )
            fused["logit"] = fused["mil_logit"] = fused["blended"]
            if not np.isfinite(fused["blended"]).all():
                raise FloatingPointError("Non-finite fused score")
            fused = fused[OUTPUT_COLUMNS]
            report["calibrator"] = {
                "path": str(args.calibrator_path), "sha256": calibrator_sha, "model_names": members,
                "method": calibrator.get("method"), "optimal_threshold": calibrator.get("optimal_threshold"),
            }
            if rank == 0:
                fused.to_parquet(out / "scores" / "fused_utt.parquet", index=False)
                report["models"]["fused"] = _breakdown(fused)

        memory = _memory_peaks(device)
        rank_memory = [memory]
        if world_size > 1:
            rank_memory = [None] * world_size
            dist.all_gather_object(rank_memory, memory)
            memory = {key: max((record[key] or 0) for record in rank_memory) if memory[key] is not None else None
                      for key in memory}
        report["timing_sec"] = {"startup": startup, "per_checkpoint": timing, "wall": time.perf_counter() - started}
        report["memory"] = {"per_rank": rank_memory, **memory}
        if rank == 0:
            summary = {
                "version": 15, "exp_id": args.exp_id, "run_status": "completed", "partition": args.partition,
                "dev_rows": report["dev_rows"], "wall_sec": report["timing_sec"]["wall"],
                "overall_min_dcf": {name: block["overall"]["min_dcf"] for name, block in report["models"].items()},
                "wandb_run_id": run.id, "wandb_run_dir": str(Path(run.dir).parent), **memory,
            }
            run.log({f"dev/{name}/{key}/{metric}": block[key][metric]
                     for name, block in report["models"].items() for key in block if "error" not in block[key]
                     for metric in ("min_dcf", "eer", "act_dcf", "cllr", "selection_min_dcf")})
            run.summary.update({key: value for key, value in summary.items() if not isinstance(value, dict)})
            report["run_summary"] = summary
            write_json(out / "dev_eval_report.json", report)
    except Exception as exc:
        if rank == 0 and run is not None:
            run.summary.update({"run_status": "failed", "error": str(exc)})
        raise
    finally:
        try:
            if run is not None:
                finish_offline_run(run, summary or {"run_status": "failed"})
        finally:
            teardown_distributed(world_size)
    if rank == 0:
        _complete(out, summary["wandb_run_dir"])
    return report


if __name__ == "__main__":
    main()
