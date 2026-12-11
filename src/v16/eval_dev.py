"""V16 dev-bank (12k clean + coded) scoring supporting all V16 SSL & NonSSL architectures."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from src.v14.models import build_detector, load_trainable_state
from src.v14.train import choose_device, setup_distributed, teardown_distributed
from src.v15 import eval_dev as ed15
from src.v15.eval_dev import (
    OUTPUT_COLUMNS,
    _breakdown,
    _complete,
    _load_calibrator,
    _memory_peaks,
    _output_frame,
    _parser,
    _resolve_args,
    _resolve_input_file,
    _validate,
    apply_calibrator,
    finish_offline_run,
    init_offline_run,
    load_dev_frame,
    parse_checkpoint_specs,
    sha256_file,
    write_json,
)

from .config import BACKBONE_ALIASES, OPERATIONAL_MIL_ALPHA
from .non_ssl_v16 import MaskedNonSSLCQTPhaseDetector


def load_v16_checkpoint(name: str, path: Path, expected_sha: str | None):
    actual = sha256_file(path)
    if expected_sha is not None and actual != expected_sha:
        raise RuntimeError(f"{name}: checkpoint SHA-256 {actual} != expected {expected_sha}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"{name}: checkpoint must be a dict")
    arch = ckpt.get("arch")
    if arch not in OPERATIONAL_MIL_ALPHA:
        raise ValueError(f"{name}: unsupported checkpoint arch {arch!r}")
    state = ckpt.get("model_state_dict") or ckpt.get("state_dict")
    if state is None:
        state = ckpt if all(isinstance(v, torch.Tensor) for v in ckpt.values()) else None
    if not state:
        raise ValueError(f"{name}: checkpoint has no model state")
    alpha = ckpt.get("eval_mil_alpha")
    bb_raw = ckpt.get("backbone") or "facebook/wav2vec2-xls-r-300m"
    bb = BACKBONE_ALIASES.get(str(bb_raw), str(bb_raw))
    meta = {
        "arch": arch,
        "backbone": bb,
        "mode": ckpt.get("mode") or "lora",
        "lora_r": int(ckpt.get("lora_r") or 16),
        "eval_mil_alpha": float(OPERATIONAL_MIL_ALPHA[arch] if alpha is None else alpha),
        "short_policy": str(ckpt.get("short_policy") or "xfa"),
        "sha256": actual,
        "path": str(path),
    }
    return state, meta


def build_v16_detector_from_meta(meta: dict, state: dict):
    if meta["arch"] == "non_ssl_cqt_phase":
        model = MaskedNonSSLCQTPhaseDetector(dropout=0.2, grad_ckpt=False)
    else:
        model = build_detector(
            arch=meta["arch"],
            backbone_name=meta["backbone"],
            mode=meta["mode"],
            lora_r=meta["lora_r"],
            grad_ckpt=False,
        )
    load_trainable_state(model, state)
    return model


def main(argv=None):
    started = time.perf_counter()
    parser = _parser()
    args = parser.parse_args(argv)
    if args.eval_batch_size < 1 or args.num_workers < 0:
        parser.error("--eval-batch-size must be positive and --num-workers non-negative")
    if args.expected_calibrator_sha256 and not args.calibrator_path:
        parser.error("--expected-calibrator-sha256 requires --calibrator-path")
    specs = parse_checkpoint_specs(args.checkpoint)
    _resolve_args(args)
    specs = {name: (_resolve_input_file(path, args.input_root), expected) for name, (path, expected) in specs.items()}

    # Ensure dev_split.json discovery works cleanly under Kaggle or repo
    if not Path(args.dev_split_json).is_file():
        args.dev_split_json = str(_resolve_input_file("dev_split.json", args.input_root))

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
                exp_id=args.exp_id,
                run_name=f"{args.exp_id}-{args.partition}",
                group=args.exp_id,
                job_type="eval",
                config={
                    **vars(args),
                    "world_size": world_size,
                    "dev_split_sha256": split_sha,
                    "dev_rows": len(dev),
                    "dev_conditions": dev["condition"].value_counts().to_dict(),
                    "dev_partitions": dev["dev_partition"].value_counts().to_dict(),
                    "checkpoint_names": sorted(specs),
                },
                tags=["v16", "dev-eval", device.type],
                notes=args.notes or "V16 12k dev-bank scoring",
                wandb_dir=out,
            )
        startup = time.perf_counter() - started
        report = {
            "version": 16,
            "exp_id": args.exp_id,
            "partition": args.partition,
            "dev_split_sha256": split_sha,
            "short_policy": args.short_policy,
            "dev_rows": int(len(dev)),
            "dev_utterances": int(dev["utt_id"].nunique()),
            "dev_conditions": {k: int(v) for k, v in dev["condition"].value_counts().sort_index().items()},
            "dev_partitions": {k: int(v) for k, v in dev["dev_partition"].value_counts().sort_index().items()},
            "checkpoints": {},
            "models": {},
        }
        utterance_frames, timing = {}, {}
        for name, (path, expected) in specs.items():
            began = time.perf_counter()
            state, meta = load_v16_checkpoint(name, path, expected)
            if world_size > 1 and rank != 0:
                dist.barrier()
            model = build_v16_detector_from_meta(meta, state).to(device).eval()
            if world_size > 1 and rank == 0:
                dist.barrier()
            _, utterances, windows = _validate(model, dev, args, device, rank, world_size, meta["eval_mil_alpha"])
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            utterances = _output_frame(utterances, dev)
            windows = _output_frame(windows, dev, keep_window=True)
            utterance_frames[name] = utterances
            timing[name] = time.perf_counter() - began
            report["checkpoints"][name] = meta
            if rank == 0:
                utterances.to_parquet(out / "scores" / f"{name}_utt.parquet", index=False)
                windows.to_parquet(out / "scores" / f"{name}_win.parquet", index=False)
                report["models"][name] = _breakdown(utterances)

        if calibrator is not None:
            members = calibrator["model_names"]
            base = utterance_frames[members[0]]
            fused = base.drop(columns=["logit", "mil_logit", "blended"]).copy()
            fused["blended"] = apply_calibrator(
                calibrator, {m: utterance_frames[m]["blended"].to_numpy() for m in members}
            )
            fused["logit"] = fused["mil_logit"] = fused["blended"]
            fused = fused[OUTPUT_COLUMNS]
            report["calibrator"] = {
                "path": str(args.calibrator_path),
                "sha256": calibrator_sha,
                "model_names": members,
                "method": calibrator.get("method"),
                "optimal_threshold": calibrator.get("optimal_threshold"),
            }
            if rank == 0:
                fused.to_parquet(out / "scores" / "fused_utt.parquet", index=False)
                report["models"]["fused"] = _breakdown(fused)

        memory = _memory_peaks(device)
        report["timing_sec"] = {"startup": startup, "per_checkpoint": timing, "wall": time.perf_counter() - started}
        report["memory"] = memory
        if rank == 0:
            summary = {
                "version": 16,
                "exp_id": args.exp_id,
                "run_status": "completed",
                "partition": args.partition,
                "dev_rows": report["dev_rows"],
                "wall_sec": report["timing_sec"]["wall"],
                "overall_min_dcf": {name: block["overall"]["min_dcf"] for name, block in report["models"].items()},
                "wandb_run_id": run.id,
                "wandb_run_dir": str(Path(run.dir).parent),
                **memory,
            }
            run.log({
                f"dev/{name}/{key}/{metric}": block[key][metric]
                for name, block in report["models"].items()
                for key in block
                if "error" not in block[key]
                for metric in ("min_dcf", "eer", "act_dcf", "cllr", "selection_min_dcf")
            })
            run.summary.update({k: v for k, v in summary.items() if not isinstance(v, dict)})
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
