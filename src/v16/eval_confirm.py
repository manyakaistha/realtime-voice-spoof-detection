"""V16 frozen one-shot confirmation scorer for eval_18k, F1 (24k), and external In-the-Wild (8k)."""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist

from src.v14.calibrate_ensemble import blend_model_scores
from src.v14.eval_stage5 import _discover_eval_manifest
from src.v14.metrics import act_dcf, eer, evaluate_condition_metrics, min_dcf, per_codec
from src.v14.models.backbone_utils import resolve_backbone_name
from src.v14.train import V14EvalDataset, choose_device, score_eval_dataset, seed_all, setup_distributed, teardown_distributed
from src.v15.calibrate_v15 import QUALITY_FEATURES, _sanitize, apply_v15_calibrator
from src.v15.deploy_bench import ARCH_TO_SLOT, WAVLM_BACKBONE, XLSR_BACKBONE, SharedXLSRDualHead
from src.v15.eval_confirm import (
    FROZEN_MANIFEST_SHA256,
    ITW_MIN_SPEAKERS_PER_CLASS,
    PANELS,
    check_reference_alignment,
    load_calibrator,
    normalize_manifest,
    read_manifest,
    resolve_audio,
    resolve_audio_index,
    resolve_checkpoints,
    score_shared,
    validate_panel,
    _quality_features,
)
from src.v15.eval_dev import _complete, _resolve_input_file, finish_offline_run, init_offline_run, sha256_file, write_json

from .config import DCF_LLR_THRESHOLD, EVAL_FAMILIES, EVAL_MAX_WINDOWS, OPERATIONAL_MIL_ALPHA, SUPPORTED_ARCHS, V14_FROZEN_SPECS
from .deploy_bench import (
    SHARED_VARIANTS,
    SHARED_WAVLM_VARIANTS,
    SHARED_XLSR_VARIANTS,
    V16_VARIANTS,
    SharedWavLMDualHead,
    _build_v16_detector,
)

V16_CONFIRM_VARIANTS = ("default_trio_fp16", "duo_fp16", *V16_VARIANTS)


def load_v16_member(name: str, path: Path, digest: str):
    saved = torch.load(path, map_location="cpu", weights_only=False)  # SHA-256 already verified
    if not isinstance(saved, dict) or saved.get("score_direction") != "higher_is_spoof":
        raise ValueError(f"{name}: checkpoint is not a higher_is_spoof dict")
    if saved.get("arch") not in OPERATIONAL_MIL_ALPHA or saved.get("arch") not in SUPPORTED_ARCHS:
        raise ValueError(f"{name}: unsupported arch {saved.get('arch')!r}")
    if saved.get("version") not in (14, 15, 16):
        raise ValueError(f"{name}: unsupported checkpoint version {saved.get('version')!r}")
    if name in V14_FROZEN_SPECS and saved.get("exp_id") != name:
        raise ValueError(f"{name}: frozen V14 checkpoint exp_id mismatch ({saved.get('exp_id')!r})")
    return saved, {
        "path": str(path),
        "sha256": digest,
        "arch": saved["arch"],
        "backbone": saved.get("backbone"),
        "mode": saved.get("mode", "lora"),
        "lora_r": int(saved.get("lora_r", 16)),
        "exp_id": saved.get("exp_id"),
        "version": saved.get("version"),
        "best_epoch": saved.get("best_epoch", saved.get("epoch")),
        "short_policy": str(saved.get("short_policy", "xfa")),
    }


def _build_ranked(saved: dict, rank: int, world_size: int):
    if world_size > 1 and rank != 0:
        dist.barrier()
    model = _build_v16_detector(saved)
    if world_size > 1 and rank == 0:
        dist.barrier()
    return model


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp-id", default=None)
    p.add_argument("--panel", choices=PANELS, required=True)
    p.add_argument("--manifest", help="CSV/parquet; eval_18k defaults to eval_manifest.csv under --input-root")
    p.add_argument("--expected-manifest-sha256", default=None)
    p.add_argument("--reference-scores", help="eval_18k: archived Stage 5 utterance parquet to align against")
    p.add_argument("--audio-dir", default=None)
    p.add_argument("--audio-index", default=None)
    p.add_argument("--candidate-lock", default=None)
    p.add_argument("--checkpoint", action="append", default=[], metavar="NAME=PATH[:SHA256]")
    p.add_argument("--calibrator-path", default=None)
    p.add_argument("--expected-calibrator-sha256", required=True)
    p.add_argument("--shared-xlsr-base-sha256", default=None)
    p.add_argument("--deploy-variant", choices=tuple(dict.fromkeys(V16_CONFIRM_VARIANTS)), default=None)
    p.add_argument("--short-policy", choices=("xfa", "mask_zero"), default=None)
    p.add_argument("--min-speakers-per-class", type=int, default=ITW_MIN_SPEAKERS_PER_CLASS)
    p.add_argument("--eval-batch-size", type=int, default=48)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    p.add_argument("--input-root", default="/kaggle/input")
    p.add_argument("--out-dir", required=True)
    return p


def _prepare(args):
    lock = lock_sha = None
    lock_path = None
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
    variant = args.deploy_variant or lock_variant or ("duo_fp16" if len(names) == 2 else "distinct_3bb_trio_fp16")
    trio = {"default_trio_fp16", "shared_xlsr_trio_fp16", "shared_wavlm_trio_fp16", "distinct_3bb_trio_fp16"}
    quad = {"shared_trio_plus_nonssl_fp16", "distinct_3bb_plus_nonssl_fp16"}
    if lock_variant and variant != lock_variant and not ({variant, lock_variant} <= trio or {variant, lock_variant} <= quad):
        raise ValueError(f"--deploy-variant {variant} conflicts with locked {lock_variant}")
    if len(names) not in (2, 3, 4):
        raise ValueError(f"Unsupported member count {len(names)} for deploy_variant {variant}")
    if variant == "duo_fp16" and len(names) != 2:
        raise ValueError(f"Deploy variant duo_fp16 expects 2 members, got {len(names)}")
    if variant in trio and len(names) != 3:
        raise ValueError(f"Deploy variant {variant} expects 3 members, got {len(names)}")
    if variant in quad and len(names) != 4:
        raise ValueError(f"Deploy variant {variant} expects 4 members, got {len(names)}")

    checkpoints = resolve_checkpoints(names, args, lock)
    members = {}
    for name, (path, digest) in checkpoints.items():
        saved, meta = load_v16_member(name, path, digest)
        alpha = float((calibrator.get("mil_alpha") or {}).get(name, OPERATIONAL_MIL_ALPHA[meta["arch"]]))
        if not math.isclose(alpha, OPERATIONAL_MIL_ALPHA[meta["arch"]]):
            raise ValueError(f"{name}: calibrator mil_alpha {alpha} != operational {OPERATIONAL_MIL_ALPHA[meta['arch']]}")
        meta["mil_alpha"] = alpha
        members[name] = (saved, meta)
    policies = {meta["short_policy"] for _, meta in members.values()}
    short_policy = args.short_policy or (lock or {}).get("short_policy") or (policies.pop() if len(policies) == 1 else None)
    if short_policy is None or any(meta["short_policy"] != short_policy for _, meta in members.values()):
        raise ValueError(f"Members disagree on short_policy {short_policy!r}")
    if lock and lock.get("short_policy") not in (None, short_policy):
        raise ValueError("--short-policy conflicts with candidate lock")

    slots = None
    shared_kind = None
    if variant in SHARED_WAVLM_VARIANTS:
        wav_names = [n for n in names if members[n][1]["arch"] == "mhfa_disp"]
        if len(wav_names) != 2:
            raise ValueError(f"{variant} needs two mhfa_disp members, got {wav_names}")
        slots = {"wavlm_0": wav_names[0], "wavlm_1": wav_names[1]}
        for s_name in slots.values():
            m = members[s_name][1]
            if m["mode"] != "lora" or resolve_backbone_name(m["backbone"]) != WAVLM_BACKBONE:
                raise ValueError(f"{s_name}: shared WavLM requires a LoRA {WAVLM_BACKBONE} member")
        shared_kind = "wavlm"
    elif variant in SHARED_XLSR_VARIANTS:
        slots = {ARCH_TO_SLOT[m["arch"]]: n for n, (_, m) in members.items() if m["arch"] in ARCH_TO_SLOT}
        if set(slots) != {"aasist", "nes2net"}:
            raise ValueError(f"{variant} needs one SLS-AASIST and one Nes2Net-X member")
        for s_name in slots.values():
            m = members[s_name][1]
            if m["mode"] != "lora" or resolve_backbone_name(m["backbone"]) != XLSR_BACKBONE:
                raise ValueError(f"{s_name}: shared XLS-R requires a LoRA {XLSR_BACKBONE} member")
        shared_kind = "xlsr"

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
        checks["stage5_alignment"] = check_reference_alignment(frame, _resolve_input_file(args.reference_scores, args.input_root))
    if args.audio_index:
        frame = resolve_audio_index(frame, _resolve_input_file(args.audio_index, args.input_root))
    else:
        frame = resolve_audio(frame, Path(manifest_path), args.audio_dir, args.input_root)
    frame["row"] = np.arange(len(frame), dtype=np.int64)
    return {
        "lock": lock,
        "lock_sha256": lock_sha,
        "calibrator": calibrator,
        "calibrator_path": cal_path,
        "calibrator_sha256": cal_sha,
        "variant": variant,
        "variant_override": bool(lock_variant and variant != lock_variant),
        "members": members,
        "short_policy": short_policy,
        "slots": slots,
        "shared_kind": shared_kind,
        "manifest_path": manifest_path,
        "manifest_sha256": manifest_sha,
        "frame": frame,
        "checks": checks,
    }


def main(argv=None):
    started = time.perf_counter()
    args = _parser().parse_args(argv)
    if args.eval_batch_size < 1 or args.num_workers < 0:
        parser_err = f"--eval-batch-size must be >=1 and --num-workers >=0"
        raise ValueError(parser_err)
    exp_id = args.exp_id or f"v16-phase4-{args.panel.replace('_', '-')}"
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
        prep = _prepare(args)
        calibrator, frame = prep["calibrator"], prep["frame"]
        names = list(calibrator["model_names"])
        router_enabled = bool(calibrator.get("router"))
        if rank == 0:
            print(
                f"[v16-confirm] {args.panel}: {len(frame):,} utts, variant={prep['variant']}, "
                f"calibrator={prep['calibrator_sha256'][:12]}, router={router_enabled}, world_size={world_size}",
                flush=True,
            )
            run = init_offline_run(
                exp_id=exp_id,
                run_name=f"{exp_id}-{prep['variant']}",
                group="v16-phase4",
                job_type="confirm",
                config={
                    "panel": args.panel,
                    "deploy_variant": prep["variant"],
                    "calibrator_sha256": prep["calibrator_sha256"],
                    "manifest_sha256": prep["manifest_sha256"],
                    "n_utterances": int(len(frame)),
                    "checkpoints": {n: m["sha256"] for n, (_, m) in prep["members"].items()},
                    "router_enabled": router_enabled,
                    "short_policy": prep["short_policy"],
                    "world_size": world_size,
                },
                tags=["v16", "phase4", "confirm", args.panel],
                notes="V16 frozen one-shot confirmation scoring",
                wandb_dir=out,
            )

        ds = V14EvalDataset(frame, max_windows=EVAL_MAX_WINDOWS, short_policy=prep["short_policy"])
        utt_frames, win_frames, timing = {}, {}, {}
        shared_names = set(prep["slots"].values()) if prep["slots"] else set()
        if prep["slots"]:
            began = time.perf_counter()
            pair = {slot: _build_ranked(prep["members"][name][0], rank, world_size) for slot, name in prep["slots"].items()}
            if prep.get("shared_kind") == "wavlm":
                expected_shared_base = (
                    args.shared_xlsr_base_sha256
                    or (prep["lock"] or {}).get("shared_wavlm_base_sha256")
                    or (prep["lock"] or {}).get("shared_xlsr_base_sha256")
                )
                dual = SharedWavLMDualHead(
                    pair["wavlm_0"],
                    pair["wavlm_1"],
                    expected_base_sha256=expected_shared_base,
                )
            else:
                dual = SharedXLSRDualHead(
                    pair["aasist"],
                    pair["nes2net"],
                    expected_base_sha256=args.shared_xlsr_base_sha256 or (prep["lock"] or {}).get("shared_xlsr_base_sha256"),
                )
            del pair
            dual = dual.to(device).eval()
            scored = score_shared(
                dual, ds, device, batch_size=args.eval_batch_size, num_workers=args.num_workers,
                rank=rank, world_size=world_size, slot_names=prep["slots"],
            )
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
                rank=rank, world_size=world_size,
            )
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
        metrics["first_window"] = {
            "min_dcf": float(min_dcf(y, first_scores)[0]),
            "eer": float(eer(y, first_scores)[0]),
            "accuracy_at_frozen_threshold": float(np.mean((first_scores >= threshold) == y)),
        }
        individual = {n: {"eer": float(eer(y, utt_blended[n])[0]), "min_dcf": float(min_dcf(y, utt_blended[n])[0])} for n in names}

        report = {
            "version": 16,
            "stage": "v16-phase4-confirm",
            "panel": args.panel,
            "exp_id": exp_id,
            "n_utterances": int(len(merged)),
            "n_bona_fide": int((y == 0).sum()),
            "n_spoof": int((y == 1).sum()),
            "n_speakers": int(merged["speaker_id"].nunique()),
            "n_windows": int(len(windows)),
            "manifest": str(prep["manifest_path"]),
            "manifest_sha256": prep["manifest_sha256"],
            "pre_scoring_checks": prep["checks"],
            "calibrator_path": str(prep["calibrator_path"]),
            "calibrator_sha256": prep["calibrator_sha256"],
            "calibrator_method": calibrator.get("method"),
            "hypothesis": calibrator.get("hypothesis", "v16"),
            "candidate_lock_sha256": prep["lock_sha256"],
            "deploy_variant": prep["variant"],
            "shared_xlsr_base_sha256": prep.get("shared_base_sha256") if prep.get("shared_kind") != "wavlm" else None,
            "shared_wavlm_base_sha256": prep.get("shared_base_sha256") if prep.get("shared_kind") == "wavlm" else None,
            "short_policy": prep["short_policy"],
            "precision": "cuda_autocast_fp16" if device.type == "cuda" else "fp32",
            "members": {n: m for n, (_, m) in prep["members"].items()},
            "router_enabled": router_enabled,
            "io_error_count": 0,
            "nonfinite_count": nonfinite,
            "world_size": world_size,
            "metrics": metrics,
            "individual_members": individual,
            "timing_sec": {"per_member": timing, "wall": time.perf_counter() - started},
        }
        merged.to_parquet(out / f"{args.panel}_utt_scores.parquet", index=False)
        windows.to_parquet(out / f"{args.panel}_win_scores.parquet", index=False)
        write_json(out / "confirm_eval_report.json", _sanitize(report))
        summary = {
            "run_status": "completed",
            "panel": args.panel,
            "eer": metrics["eer"],
            "min_dcf": metrics["min_dcf"],
            "act_dcf_frozen_threshold": metrics["act_dcf_frozen_threshold"],
            "cllr": metrics["cllr"],
            "n_utterances": int(len(merged)),
        }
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
    print(json.dumps({"status": "COMPLETED", "panel": args.panel, **{k: summary[k] for k in ("eer", "min_dcf", "cllr")}}, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
