"""V16 multi-corpus, multi-backbone training runner with Gate A/B checks & offline W&B."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from src.v14.config import DCF_LLR_THRESHOLD
from src.v14.losses import V14Criterion
from src.v14.metrics import min_dcf
from src.v14.models import build_detector, load_trainable_state, trainable_state
from src.v14.models.backbone_utils import build_llrd_param_groups
from src.v14.train import choose_device, setup_distributed, teardown_distributed
from src.v15.eval_dev import _validate, load_dev_frame
from src.v15.train import WarmupModelEMA

from .config import (
    BACKBONE_ALIASES,
    DEV_SPLIT_PATH,
    OPERATIONAL_MIL_ALPHA,
    REPO_ROOT,
    SUPPORTED_ARCHS,
    V15_SCRATCH_ROOT,
)
from .data_loader import (
    BANK_WEIGHTS,
    CORPUS_WEIGHTS,
    VIEW_CACHED,
    VIEW_CLEAN,
    VIEW_LIVE_AUG,
    V16SingleTransformGpuAug,
    V16StratifiedViewSampler,
    V16TrainDataset,
    V16V14GpuAug,
    _iter_mount_roots,
    discover_dir_with_anchor,
    discover_input_file,
    load_asv19_la_train,
    load_asvspoof5_train_roots,
    load_dfadd_ext_bank,
    load_mlaad_ext_bank,
    load_verified_codec_bank,
    prepare_dfadd_local_cache,
    run_gate_a_leakage_audit,
)
from .non_ssl_v16 import MaskedNonSSLCQTPhaseDetector
from .tracking import (
    collect_provenance_and_hardware,
    count_model_params,
    finish_v16_wandb,
    init_v16_wandb,
    log_epoch_metrics,
    log_exposure_metrics,
    log_gpu_memory_metrics,
    log_step_metrics,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_json(path: Path, data: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n")
    tmp.replace(path)


def _collate_v16(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    return {
        "wave": torch.stack([b["wave"] for b in batch], dim=0),
        "mask": torch.stack([b["mask"] for b in batch], dim=0),
        "pair_wave": torch.stack([b["pair_wave"] for b in batch], dim=0),
        "pair_mask": torch.stack([b["pair_mask"] for b in batch], dim=0),
        "has_pair": torch.tensor([b["has_pair"] for b in batch], dtype=torch.bool),
        "label": torch.tensor([b["label"] for b in batch], dtype=torch.long),
        "view_code": torch.tensor([b["view_code"] for b in batch], dtype=torch.long),
    }


def _resolve_backbone(name: str) -> str:
    return BACKBONE_ALIASES.get(str(name), str(name))


def _parse_bank_weights(spec: str | None) -> dict[str, float] | None:
    if not spec:
        return None
    out: dict[str, float] = {}
    for item in str(spec).split(","):
        tok = item.strip()
        if not tok:
            continue
        k, sep, v = tok.partition("=")
        k = k.strip()
        if not sep or k not in BANK_WEIGHTS:
            raise ValueError(f"Unsupported bank key in --bank-weights: {tok!r} (allowed={sorted(BANK_WEIGHTS)})")
        val = float(v)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Invalid bank weight {tok!r}")
        out[k] = val
    if not out or sum(out.values()) <= 0.0:
        raise ValueError(f"--bank-weights must sum > 0: {spec!r}")
    return out


def _build_v16_model(args, device: torch.device) -> torch.nn.Module:
    if args.arch == "non_ssl_cqt_phase":
        model = MaskedNonSSLCQTPhaseDetector(dropout=args.dropout, grad_ckpt=args.grad_ckpt)
    else:
        bb = _resolve_backbone(args.backbone)
        model = build_detector(
            arch=args.arch,
            backbone_name=bb,
            mode=args.mode,
            lora_r=args.lora_r,
            grad_ckpt=args.grad_ckpt,
            dropout=args.dropout,
        )
    return model.to(device)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _ckpt_metrics_summary(utterances: pd.DataFrame, val_report: dict[str, Any]) -> dict[str, Any]:
    y = utterances["label"].to_numpy(dtype=np.int64)
    s = utterances["blended"].to_numpy(dtype=np.float64)
    cond = utterances["condition"].astype(str).to_numpy()
    atk = utterances["attack_id"].fillna("").astype(str).to_numpy()

    clean_atk_dcfs: dict[str, float] = {}
    clean_mask = cond == "clean"
    for a in sorted(set(atk[(y == 1) & clean_mask])):
        m = clean_mask & ((y == 0) | (atk == a))
        if (y[m] == 0).any() and (y[m] == 1).any():
            clean_atk_dcfs[a] = float(min_dcf(y[m], s[m])[0])

    clean_attack_macro = float(np.mean(list(clean_atk_dcfs.values()))) if clean_atk_dcfs else float(val_report["blended"]["clean_min_dcf"])
    cond_dcfs = dict(val_report["blended"]["per_condition_min_dcf"])
    cond_macro = float(np.mean(list(cond_dcfs.values())))
    sel_composite = 0.5 * clean_attack_macro + 0.5 * cond_macro

    extra_atk = {}
    for target_atk in ("A13", "A15"):
        m = (y == 0) | (atk == target_atk)
        if (y[m] == 1).any():
            extra_atk[target_atk] = float(min_dcf(y[m], s[m])[0])

    coded_bf = (cond != "clean") & (y == 0)
    coded_bf_fa = float(np.mean(s[coded_bf] >= DCF_LLR_THRESHOLD)) if coded_bf.any() else 0.0
    return {
        "selection_composite": sel_composite,
        "clean_attack_macro_min_dcf": clean_attack_macro,
        "condition_macro_min_dcf": cond_macro,
        "clean_min_dcf": float(cond_dcfs.get("clean", val_report["blended"]["min_dcf"])),
        "overall_min_dcf": float(val_report["blended"]["min_dcf"]),
        "a13_min_dcf": extra_atk.get("A13"),
        "a15_min_dcf": extra_atk.get("A15"),
        "coded_bf_fa_bayes": coded_bf_fa,
        "clean_per_attack_min_dcf": clean_atk_dcfs,
        "per_condition_min_dcf": cond_dcfs,
    }


def _collect_corpus_and_banks(
    args,
    rank: int,
    world_size: int,
    started: float | None = None,
) -> tuple[list[pd.DataFrame], dict[str, Any]]:
    t0 = time.perf_counter() if started is None else float(started)
    frames: list[pd.DataFrame] = []
    sources_meta: dict[str, Any] = {}

    # 1. ASVspoof 5 clean roots
    idx_path = discover_input_file(args.train_index, ("full_train_index.parquet",), args.input_root)
    if idx_path is None:
        raise FileNotFoundError(f"Could not find full_train_index.parquet under {args.input_root} or repo")
    flac_dir = discover_dir_with_anchor(args.asv5_flac_dir, "T_0000000000.flac", args.input_root, parent_levels=1)
    if flac_dir is None:
        local_flac = REPO_ROOT / "audio_deepfake_datasets/ASVspoof_5/train/flac_T"
        if local_flac.is_dir():
            flac_dir = local_flac
        else:
            raise FileNotFoundError(f"Could not locate ASVspoof5 train FLAC dir under {args.input_root}")
    asv5_df = load_asvspoof5_train_roots(idx_path, flac_dir)
    frames.append(asv5_df)
    sources_meta["asv5"] = {"rows": len(asv5_df), "path": str(idx_path)}
    if rank == 0:
        print(f"[V16 startup] asv5 t={time.perf_counter() - t0:.1f}s rows={len(asv5_df)}", flush=True)

    # 2. DFADD (prefer fast pre-packed tar-shard bank; fall back to raw Parquets only if bank absent)
    has_dfadd_bf = False
    if not args.skip_dfadd:
        dfadd_bank_dir = discover_dir_with_anchor(args.dfadd_dir, "ext_dfadd_shards.parquet", args.input_root, parent_levels=1)
        if dfadd_bank_dir is not None:
            dfadd_df = load_dfadd_ext_bank(dfadd_bank_dir)
            frames.append(dfadd_df)
            has_dfadd_bf = bool((dfadd_df["label"] == 0).any())
            sources_meta["dfadd"] = {"rows": len(dfadd_df), "dir": str(dfadd_bank_dir), "mode": "prebuilt_bank"}
            if rank == 0:
                print(f"[V16 startup] dfadd t={time.perf_counter() - t0:.1f}s rows={len(dfadd_df)} mode=prebuilt_bank", flush=True)
        else:
            dfadd_dir = discover_dir_with_anchor(args.dfadd_dir, "train-00000-of-00043.parquet", args.input_root, parent_levels=1)
            if dfadd_dir is not None:
                dfadd_df = prepare_dfadd_local_cache(
                    dfadd_dir,
                    cache_dir=Path(args.dfadd_cache_dir),
                    target_per_class=args.dfadd_per_class,
                    rank=rank,
                    world_size=world_size,
                    seed=args.seed,
                )
                frames.append(dfadd_df)
                has_dfadd_bf = bool((dfadd_df["label"] == 0).any())
                sources_meta["dfadd"] = {"rows": len(dfadd_df), "dir": str(dfadd_dir), "mode": "raw_parquet_cache"}
                if rank == 0:
                    print(f"[V16 startup] dfadd t={time.perf_counter() - t0:.1f}s rows={len(dfadd_df)} mode=raw_parquet_cache", flush=True)
            elif args.require_all_corpora:
                raise FileNotFoundError(f"Missing DFADD dataset under {args.input_root}")

    # 3. ASVspoof 2019 LA
    if not args.skip_asv19:
        la_dir = discover_dir_with_anchor(args.asv19_dir, "ASVspoof2019.LA.cm.train.trn.txt", args.input_root, parent_levels=2)
        if la_dir is not None:
            la_df = load_asv19_la_train(la_dir, has_dfadd_bf=has_dfadd_bf)
            frames.append(la_df)
            sources_meta["asv19la"] = {"rows": len(la_df), "dir": str(la_dir), "dedup_bf": has_dfadd_bf}
            if rank == 0:
                print(f"[V16 startup] asv19la t={time.perf_counter() - t0:.1f}s rows={len(la_df)}", flush=True)
        elif args.require_all_corpora:
            raise FileNotFoundError(f"Missing ASV19-LA dataset under {args.input_root}")

    # 4. Curated MLAAD-en
    if not args.skip_mlaad:
        mlaad_dir = discover_dir_with_anchor(args.mlaad_dir, "ext_mlaad_shards.parquet", args.input_root, parent_levels=1)
        if mlaad_dir is not None:
            ml_df = load_mlaad_ext_bank(mlaad_dir)
            frames.append(ml_df)
            sources_meta["mlaad_en"] = {"rows": len(ml_df), "dir": str(mlaad_dir)}
            if rank == 0:
                print(f"[V16 startup] mlaad_en t={time.perf_counter() - t0:.1f}s rows={len(ml_df)}", flush=True)
        elif args.require_all_corpora:
            raise FileNotFoundError(f"Missing v16-ext-mlaad-en-vc under {args.input_root}")

    # 5. Four verified codec banks
    if not args.skip_banks:
        # Differentiate banks reliably via explicit CLI flags first, then train_codec_shards.parquet
        found_banks: dict[str, Path] = {}
        for btag, cand_dir in (
            ("v15_full", args.bank_full_dir),
            ("v15_priority", args.bank_priority_dir),
            ("c11v2", args.bank_c11v2_dir),
            ("neural_codecs", args.bank_neural_dir),
        ):
            if cand_dir:
                p = Path(cand_dir)
                if p.is_dir():
                    found_banks[btag] = p.resolve()
        skip_tokens = (".nc-", "dev", "25pct", "pilot", "smoke")
        seen_dirs: set[Path] = set()
        for base in (Path(args.input_root), V15_SCRATCH_ROOT, Path("<EXTERNAL_VOLUME> volume/v16/banks")):
            if not base.is_dir():
                continue
            for mroot in _iter_mount_roots(base):
                bdir = mroot.resolve()
                if bdir in seen_dirs:
                    continue
                seen_dirs.add(bdir)
                if any(tok in bdir.name.lower() for tok in skip_tokens):
                    continue
                vr = bdir / "verify_report.json"
                pq_p = bdir / "train_codec_shards.parquet"
                if not (vr.is_file() and pq_p.is_file()):
                    continue
                fams = set(pd.read_parquet(pq_p, columns=["codec_family"])["codec_family"].astype(str).unique())
                if "C01" in fams and "C10" in fams:
                    found_banks.setdefault("v15_full", bdir)
                elif fams == {"C04", "C07", "C08", "C10"}:
                    found_banks.setdefault("v15_priority", bdir)
                elif fams == {"C11_v2"}:
                    found_banks.setdefault("c11v2", bdir)
                elif fams & {"encodec_48k", "snac_24k", "speechtokenizer"}:
                    found_banks.setdefault("neural_codecs", bdir)

        expected_tags = ("v15_full", "v15_priority", "c11v2", "neural_codecs")
        if args.require_all_corpora:
            missing_b = [t for t in expected_tags if t not in found_banks]
            if missing_b:
                raise FileNotFoundError(f"Missing required verified codec banks: {missing_b}; found={found_banks}")
        for btag, bdir in sorted(found_banks.items()):
            if btag not in BANK_WEIGHTS:
                continue
            bdf = load_verified_codec_bank(bdir, bank_tag=btag)
            frames.append(bdf)
            sources_meta[f"bank:{btag}"] = {"rows": len(bdf), "dir": str(bdir)}
        if rank == 0:
            loaded_banks = [k for k in sorted(sources_meta) if k.startswith("bank:")]
            print(f"[V16 startup] banks t={time.perf_counter() - t0:.1f}s loaded={loaded_banks}", flush=True)

    return frames, sources_meta


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="V16 Multi-Corpus Deepfake Training")
    p.add_argument("--exp-id", required=True)
    p.add_argument("--arch", choices=SUPPORTED_ARCHS, required=True)
    p.add_argument("--backbone", default="xlsr_300m")
    p.add_argument("--mode", choices=("lora", "llrd"), default="lora")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--draws-per-class", type=int, default=24000)
    p.add_argument("--batch-size", type=int, default=8, help="Per-rank micro batch size")
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr-lora", type=float, default=3e-5)
    p.add_argument("--lr-head", type=float, default=1e-4)
    p.add_argument("--lr-nonssl", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=float, default=0.5)
    p.add_argument("--ema-decay", type=float, default=0.997)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--mil-weight", type=float, default=0.20)
    p.add_argument("--pcl-kl-weight", type=float, default=0.0)
    p.add_argument("--pcl-cos-weight", type=float, default=0.0)
    p.add_argument("--paired-kl-frac", type=float, default=0.0)
    p.add_argument("--view-probs", default="0.40,0.25,0.35")
    p.add_argument("--bank-weights", default=None)
    p.add_argument("--aug-mode", choices=("single", "v14_gpu"), default="single")
    p.add_argument("--p-rawboost", type=float, default=0.45)
    p.add_argument("--p-rir", type=float, default=0.30)
    p.add_argument("--p-musan", type=float, default=0.35)
    p.add_argument("--p-voip-bt", type=float, default=0.15)
    p.add_argument("--p-compound-rir-musan-bt", type=float, default=0.12)
    p.add_argument("--p-gpu-on-cached", type=float, default=0.0)
    p.add_argument("--jitter-silence", action="store_true")
    p.add_argument("--musan-snr-min", type=float, default=10.0)
    p.add_argument("--musan-snr-max", type=float, default=25.0)
    p.add_argument("--init-checkpoint", default=None)
    p.add_argument("--short-policy", choices=("xfa", "mask_zero"), default="xfa")
    p.add_argument("--val-epochs", default="2,4,6")
    p.add_argument("--eval-batch-size", type=int, default=48)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--input-root", default="/kaggle/input")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--dev-split-json", default=str(DEV_SPLIT_PATH))
    p.add_argument("--train-index", default=None)
    p.add_argument("--asv5-flac-dir", default=None)
    p.add_argument("--dfadd-dir", default=None)
    p.add_argument("--dfadd-cache-dir", default="/tmp/v16_dfadd")
    p.add_argument("--dfadd-per-class", type=int, default=12000)
    p.add_argument("--asv19-dir", default=None)
    p.add_argument("--mlaad-dir", default=None)
    p.add_argument("--bank-full-dir", default=None)
    p.add_argument("--bank-priority-dir", default=None)
    p.add_argument("--bank-c11v2-dir", default=None)
    p.add_argument("--bank-neural-dir", default=None)
    p.add_argument("--musan-bank", default=None)
    p.add_argument("--rir-bank", default=None)
    p.add_argument("--skip-dfadd", action="store_true")
    p.add_argument("--skip-asv19", action="store_true")
    p.add_argument("--skip-mlaad", action="store_true")
    p.add_argument("--skip-banks", action="store_true")
    p.add_argument("--skip-val", action="store_true")
    p.add_argument("--require-all-corpora", action="store_true")
    p.add_argument("--disable-wandb", action="store_true")
    return p


def main(argv=None) -> dict:
    started = time.perf_counter()
    args = _parser().parse_args(argv)
    _seed_everything(args.seed)

    rank, world_size, local_rank = setup_distributed()
    device = torch.device("cuda", local_rank) if world_size > 1 else choose_device(args.device)
    out = Path(args.out_dir).resolve()
    val_epochs = {int(x) for x in str(args.val_epochs).split(",") if x.strip()}
    view_probs = tuple(float(x) for x in str(args.view_probs).split(","))
    run = None
    summary: dict[str, Any] | None = None

    try:
        if rank == 0:
            out.mkdir(parents=True, exist_ok=True)
        if world_size > 1:
            dist.barrier()

        frames, sources_meta = _collect_corpus_and_banks(args, rank, world_size, started=started)

        # Locate dev ckpt partition for validation + Gate A
        dev_split_p = discover_input_file(args.dev_split_json, ("dev_split.json",), args.input_root) or DEV_SPLIT_PATH
        dev_clean_p = discover_input_file(None, ("dev_clean_index.parquet",), args.input_root)
        used_v15_dev_fallback = False
        if dev_clean_p is None and (V15_SCRATCH_ROOT / "codec_bank_dev_12k/dev_clean_index.parquet").is_file():
            dev_clean_p = V15_SCRATCH_ROOT / "codec_bank_dev_12k/dev_clean_index.parquet"
            used_v15_dev_fallback = True
        dev_chan_p = None
        if dev_clean_p is not None and (dev_clean_p.parent / "dev_codec_shards.parquet").is_file():
            dev_chan_p = dev_clean_p.parent / "dev_codec_shards.parquet"
        elif not used_v15_dev_fallback:
            dev_chan_p = discover_input_file(None, ("dev_codec_shards.parquet",), args.input_root)
        elif (V15_SCRATCH_ROOT / "codec_bank_dev_12k/dev_codec_shards.parquet").is_file():
            dev_chan_p = V15_SCRATCH_ROOT / "codec_bank_dev_12k/dev_codec_shards.parquet"

        gate_a = run_gate_a_leakage_audit(frames, dev_split_path=dev_split_p, dev_clean_index_path=dev_clean_p)
        train_df = pd.concat(frames, ignore_index=True)
        if rank == 0:
            print(f"[V16 startup] gate_a t={time.perf_counter() - started:.1f}s status={gate_a['gate_a']} rows={len(train_df)}", flush=True)

        dev_ckpt = None
        if not args.skip_val:
            if dev_clean_p is None:
                if args.require_all_corpora:
                    raise FileNotFoundError("Missing dev_clean_index.parquet for ckpt validation")
            else:
                dev_ns = SimpleNamespace(
                    input_root=args.input_root,
                    dev_table=str(dev_clean_p),
                    dev_channels_table=str(dev_chan_p) if dev_chan_p else "none",
                    dev_split_json=str(dev_split_p),
                    clean_only=False,
                    partition="ckpt",
                )
                dev_ckpt, _ = load_dev_frame(dev_ns)
                assert set(dev_ckpt["dev_partition"]) == {"ckpt"}, "Validation MUST only touch ckpt partition!"
                if rank == 0:
                    print(f"[V16 startup] dev_ckpt t={time.perf_counter() - started:.1f}s rows={len(dev_ckpt)}", flush=True)

        # Load MUSAN + RIR banks onto device
        musan_p = discover_input_file(args.musan_bank, ("musan_bank.pt",), args.input_root)
        if musan_p is None and (V15_SCRATCH_ROOT / "v14_banks/musan_bank.pt").is_file():
            musan_p = V15_SCRATCH_ROOT / "v14_banks/musan_bank.pt"
        rir_p = discover_input_file(args.rir_bank, ("rir_bank.pt",), args.input_root)
        if rir_p is None and (V15_SCRATCH_ROOT / "v14_banks/rir_bank.pt").is_file():
            rir_p = V15_SCRATCH_ROOT / "v14_banks/rir_bank.pt"
        musan_bank = torch.load(musan_p, map_location="cpu", weights_only=True) if musan_p else torch.empty(0, 16000)
        rir_bank = torch.load(rir_p, map_location="cpu", weights_only=True).float() if rir_p else torch.empty(0, 16000)

        bank_weights = _parse_bank_weights(args.bank_weights) or BANK_WEIGHTS
        rir_dev = rir_bank.to(device) if rir_bank.numel() else None
        musan_dev = musan_bank.to(device) if musan_bank.numel() else None
        if args.aug_mode == "v14_gpu":
            gpu_aug: torch.nn.Module = V16V14GpuAug(
                rir_bank=rir_dev,
                musan_bank=musan_dev,
                p_rawboost=args.p_rawboost,
                p_rir=args.p_rir,
                p_musan=args.p_musan,
                p_voip_bt=args.p_voip_bt,
                p_compound_rir_musan_bt=args.p_compound_rir_musan_bt,
                musan_snr_min=args.musan_snr_min,
                musan_snr_max=args.musan_snr_max,
                p_gpu_on_cached=args.p_gpu_on_cached,
            ).to(device)
        else:
            gpu_aug = V16SingleTransformGpuAug(
                rir_bank=rir_dev,
                musan_bank=musan_dev,
                musan_snr_min=args.musan_snr_min,
                musan_snr_max=args.musan_snr_max,
            ).to(device)

        sampler = V16StratifiedViewSampler(
            train_df,
            draws_per_class=args.draws_per_class,
            view_probs=view_probs,
            bank_weights=bank_weights,
            seed=args.seed,
            rank=rank,
            world_size=world_size,
        )
        ds = V16TrainDataset(
            train_df,
            short_policy=args.short_policy,
            paired_kl_frac=args.paired_kl_frac,
            jitter_silence=args.jitter_silence,
            seed=args.seed,
        )

        # Rank 0 builds model first so HuggingFace backbone weights download once safely before DDP barrier
        if world_size > 1 and rank != 0:
            dist.barrier()
        raw_model = _build_v16_model(args, device)
        if world_size > 1 and rank == 0:
            dist.barrier()
        if args.init_checkpoint:
            init_name = Path(args.init_checkpoint).name
            init_p = discover_input_file(args.init_checkpoint, (init_name,), args.input_root)
            if init_p is None:
                raise FileNotFoundError(f"Could not find --init-checkpoint {args.init_checkpoint!r} under {args.input_root}")
            init_ckpt = torch.load(init_p, map_location="cpu", weights_only=False)
            if not isinstance(init_ckpt, dict) or init_ckpt.get("arch") != args.arch:
                raise ValueError(f"--init-checkpoint arch={init_ckpt.get('arch') if isinstance(init_ckpt, dict) else type(init_ckpt)} != {args.arch}")
            if args.arch != "non_ssl_cqt_phase" and init_ckpt.get("backbone"):
                exp_bb = _resolve_backbone(args.backbone)
                got_bb = _resolve_backbone(str(init_ckpt["backbone"]))
                if got_bb != exp_bb:
                    raise ValueError(f"--init-checkpoint backbone={got_bb!r} != {exp_bb!r}")
            init_state = init_ckpt.get("model_state_dict") or init_ckpt.get("state_dict")
            if not init_state:
                raise ValueError(f"--init-checkpoint {init_p} lacks model_state_dict/state_dict")
            load_trainable_state(raw_model, init_state)
            if rank == 0:
                print(f"[V16 startup] init_checkpoint loaded={init_p.name} arch={args.arch} epoch={init_ckpt.get('epoch')}", flush=True)
        if rank == 0:
            print(f"[V16 startup] model_built t={time.perf_counter() - started:.1f}s arch={args.arch}", flush=True)

        ddp_model = DDP(raw_model, device_ids=[local_rank], find_unused_parameters=False) if world_size > 1 else raw_model
        ema = WarmupModelEMA(raw_model, decay=args.ema_decay)

        if args.arch == "non_ssl_cqt_phase":
            opt = torch.optim.AdamW(
                [p for p in raw_model.parameters() if p.requires_grad],
                lr=args.lr_nonssl,
                weight_decay=args.weight_decay,
            )
        else:
            groups = build_llrd_param_groups(
                raw_model,
                lr_head=args.lr_head,
                lr_top=args.lr_lora,
                lr_lora=args.lr_lora,
                weight_decay=args.weight_decay,
            )
            opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)

        steps_per_epoch = max(1, math.ceil(len(sampler) / (args.batch_size * max(1, args.grad_accum))))
        total_steps = max(1, steps_per_epoch * args.epochs)
        warmup_steps = max(1, int(round(args.warmup_epochs * steps_per_epoch)))

        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
        criterion = V14Criterion(
            label_smoothing=args.label_smoothing,
            mil_weight=args.mil_weight,
            pcl_kl_weight=args.pcl_kl_weight,
            pcl_cos_weight=args.pcl_cos_weight,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        if rank == 0 and not args.disable_wandb:
            wandb_root = out.parent if out.name == "production" else out
            run = init_v16_wandb(
                exp_id=args.exp_id,
                run_name=args.exp_id,
                group="v16-train",
                job_type="train",
                config={
                    **vars(args),
                    "backbone_resolved": _resolve_backbone(args.backbone) if args.arch != "non_ssl_cqt_phase" else "none",
                    "world_size": world_size,
                    "gate_a": gate_a,
                    "sources": sources_meta,
                    **count_model_params(raw_model),
                    **collect_provenance_and_hardware(),
                },
                tags=["v16", args.arch, str(args.backbone), device.type],
                notes="V16 multi-corpus stratified single-transform training",
                wandb_dir=str(wandb_root),
            )

        best_sel = float("inf")
        best_val_report: dict[str, Any] | None = None
        history: list[dict[str, Any]] = []
        global_step = 0
        eval_mil_alpha = float(OPERATIONAL_MIL_ALPHA[args.arch])
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        for epoch in range(1, args.epochs + 1):
            t_ep = time.perf_counter()
            sampler.set_epoch(epoch - 1)
            epoch_audit = sampler.describe_epoch(epoch - 1)
            loader = DataLoader(
                ds,
                batch_size=args.batch_size,
                sampler=sampler,
                num_workers=args.num_workers,
                collate_fn=_collate_v16,
                pin_memory=(device.type == "cuda"),
                persistent_workers=False,
                drop_last=False,
            )

            ddp_model.train()
            opt.zero_grad(set_to_none=True)
            ep_losses: list[float] = []
            ep_aug_totals: dict[str, int] = {}

            for step_i, batch in enumerate(loader):
                wave = batch["wave"].to(device, non_blocking=True)
                mask = batch["mask"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)
                view_code = batch["view_code"].to(device, non_blocking=True)
                has_pair_cpu = batch["has_pair"]

                aug_wave, batch_aug = gpu_aug(wave, view_code, mask=mask)
                for k, v in batch_aug.items():
                    ep_aug_totals[k] = ep_aug_totals.get(k, 0) + int(v)

                is_accum_boundary = ((step_i + 1) % args.grad_accum == 0) or (step_i + 1 == len(loader))
                ctx = ddp_model.no_sync() if (world_size > 1 and not is_accum_boundary) else torch.enable_grad()
                with ctx:
                    bsz_local = aug_wave.shape[0]
                    if has_pair_cpu.any():
                        paired_idx_cpu = torch.nonzero(has_pair_cpu, as_tuple=False).flatten()
                        single_idx_cpu = torch.nonzero(~has_pair_cpu, as_tuple=False).flatten()
                        paired_idx = paired_idx_cpu.to(device, non_blocking=True)
                        single_idx = single_idx_cpu.to(device, non_blocking=True)
                        pw = batch["pair_wave"][paired_idx_cpu].to(device, non_blocking=True)
                        pm = batch["pair_mask"][paired_idx_cpu].to(device, non_blocking=True)
                        cat_wave = torch.cat((aug_wave, pw), dim=0)
                        cat_mask = torch.cat((mask, pm), dim=0)
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                            cat_out = ddp_model(cat_wave, cat_mask)
                        primary_out = {k: v[:bsz_local] for k, v in cat_out.items()}
                        clean_pair_out = {k: v[bsz_local:] for k, v in cat_out.items()}
                        clean_fp32 = {k: v.float() for k, v in clean_pair_out.items()}
                        aug_fp32 = {k: v[paired_idx].float() for k, v in primary_out.items()}
                        loss_p, det_p = criterion(clean_fp32, labels[paired_idx], aug_out=aug_fp32)
                        bsz_f = float(bsz_local)
                        if single_idx.numel() > 0:
                            single_fp32 = {k: v[single_idx].float() for k, v in primary_out.items()}
                            loss_s, _ = criterion(single_fp32, labels[single_idx])
                            loss = (paired_idx.numel() / bsz_f) * loss_p + (single_idx.numel() / bsz_f) * loss_s
                        else:
                            loss = loss_p
                        details = det_p
                    else:
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                            primary_out = ddp_model(aug_wave, mask)
                        prim_fp32 = {k: v.float() for k, v in primary_out.items()}
                        loss, details = criterion(prim_fp32, labels)

                    scaled = loss / float(max(1, args.grad_accum))
                    scaler.scale(scaled).backward()

                ep_losses.append(float(loss.detach().item()))
                if is_accum_boundary:
                    scaler.unscale_(opt)
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), args.grad_clip).item())
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    scheduler.step()
                    ema.update(raw_model)
                    global_step += 1
                    if rank == 0 and run is not None and (global_step % 50 == 0 or global_step == 1):
                        log_step_metrics(
                            run,
                            global_step,
                            {
                                "train/loss": float(details["loss_total"].item()),
                                "train/loss_bce": float(details["loss_bce"].item()),
                                "train/loss_frame_mil": float(details["loss_frame_mil"].item()),
                                "train/loss_pcl_kl": float(details["loss_pcl_kl"].item()),
                                "train/loss_pcl_cos": float(details["loss_pcl_cos"].item()),
                                "train/lr": float(opt.param_groups[0]["lr"]),
                                "train/grad_norm": grad_norm,
                            },
                        )

            ep_record: dict[str, Any] = {
                "epoch": epoch,
                "train_loss": float(np.mean(ep_losses)) if ep_losses else 0.0,
                "wall_sec": time.perf_counter() - t_ep,
                "sampler_audit": epoch_audit,
                "live_aug_counts": ep_aug_totals,
            }
            if rank == 0 and run is not None:
                log_exposure_metrics(
                    run,
                    epoch,
                    {
                        "clean_count": epoch_audit["by_class_view"].get("0:clean", 0) + epoch_audit["by_class_view"].get("1:clean", 0),
                        "live_aug_count": epoch_audit["by_class_view"].get("0:live_aug", 0) + epoch_audit["by_class_view"].get("1:live_aug", 0),
                        "cached_count": epoch_audit["by_class_view"].get("0:cached", 0) + epoch_audit["by_class_view"].get("1:cached", 0),
                        "by_class_view": epoch_audit["by_class_view"],
                        "by_class_corpus": epoch_audit["by_class_corpus"],
                        "by_class_bank": epoch_audit["by_class_bank"],
                        "live_aug_counts": ep_aug_totals,
                    },
                )
                gpu_mem = log_gpu_memory_metrics()
                if gpu_mem:
                    run.log({"epoch": epoch, **gpu_mem})

            if dev_ckpt is not None and epoch in val_epochs:
                # Validate EMA weights strictly in FP32/FP16 eval on ckpt partition
                ema.apply_to(raw_model)
                try:
                    raw_model.eval()
                    val_report, utt_df, _ = _validate(raw_model, dev_ckpt, args, device, rank, world_size, eval_mil_alpha)
                finally:
                    ema.restore(raw_model)

                if rank == 0:
                    ck_metrics = _ckpt_metrics_summary(utt_df, val_report)
                    ep_record["val_ckpt"] = ck_metrics
                    if run is not None:
                        val_log: dict[str, Any] = {
                            "epoch": epoch,
                            "train/loss": ep_record["train_loss"],
                            "val/selection_composite": ck_metrics["selection_composite"],
                            "val/clean_attack_macro_min_dcf": ck_metrics["clean_attack_macro_min_dcf"],
                            "val/condition_macro_min_dcf": ck_metrics["condition_macro_min_dcf"],
                            "val/clean_min_dcf": ck_metrics["clean_min_dcf"],
                            "val/overall_min_dcf": ck_metrics["overall_min_dcf"],
                            "val/coded_bf_fa_bayes": ck_metrics["coded_bf_fa_bayes"],
                        }
                        if ck_metrics["a13_min_dcf"] is not None:
                            val_log["val/a13_min_dcf"] = float(ck_metrics["a13_min_dcf"])
                        if ck_metrics["a15_min_dcf"] is not None:
                            val_log["val/a15_min_dcf"] = float(ck_metrics["a15_min_dcf"])
                        val_log.update({f"val_cond/{k}_min_dcf": float(v) for k, v in ck_metrics["per_condition_min_dcf"].items()})
                        val_log.update({f"val_clean_atk/{k}_min_dcf": float(v) for k, v in ck_metrics["clean_per_attack_min_dcf"].items()})
                        val_log.update(log_gpu_memory_metrics())
                        run.log(val_log)
                    ep_payload = {
                        "version": 16,
                        "exp_id": args.exp_id,
                        "arch": args.arch,
                        "backbone": _resolve_backbone(args.backbone) if args.arch != "non_ssl_cqt_phase" else "non_ssl_cqt_phase",
                        "mode": args.mode,
                        "lora_r": int(args.lora_r),
                        "short_policy": args.short_policy,
                        "score_direction": "higher_is_spoof",
                        "eval_mil_alpha": eval_mil_alpha,
                        "epoch": epoch,
                        "val_metrics": ck_metrics,
                        "model_state_dict": {k: v.cpu() for k, v in ema.shadow.items()},
                    }
                    torch.save(ep_payload, out / f"epoch_{epoch:02d}.pt")
                    if ck_metrics["selection_composite"] < best_sel:
                        best_sel = ck_metrics["selection_composite"]
                        best_val_report = ck_metrics
                        torch.save(ep_payload, out / "best_model.pt")
                    print(
                        f"[V16 train ep={epoch}] loss={ep_record['train_loss']:.4f} "
                        f"sel={ck_metrics['selection_composite']:.5f} clean={ck_metrics['clean_min_dcf']:.5f} "
                        f"a13={ck_metrics['a13_min_dcf']}",
                        flush=True,
                    )

            history.append(ep_record)

        if rank == 0:
            # Always emit last_model.pt + fallback best_model.pt if validation skipped in fast smoke
            last_payload = {
                "version": 16,
                "exp_id": args.exp_id,
                "arch": args.arch,
                "backbone": _resolve_backbone(args.backbone) if args.arch != "non_ssl_cqt_phase" else "non_ssl_cqt_phase",
                "mode": args.mode,
                "lora_r": int(args.lora_r),
                "short_policy": args.short_policy,
                "score_direction": "higher_is_spoof",
                "eval_mil_alpha": eval_mil_alpha,
                "epoch": args.epochs,
                "val_metrics": best_val_report,
                "model_state_dict": {k: v.cpu() for k, v in ema.shadow.items()},
            }
            torch.save(last_payload, out / "last_model.pt")
            if not (out / "best_model.pt").is_file():
                torch.save(last_payload, out / "best_model.pt")

            report = {
                "version": 16,
                "exp_id": args.exp_id,
                "arch": args.arch,
                "backbone": _resolve_backbone(args.backbone) if args.arch != "non_ssl_cqt_phase" else "non_ssl_cqt_phase",
                "eval_mil_alpha": eval_mil_alpha,
                "gate_a": gate_a,
                "sources": sources_meta,
                "best_selection_composite": best_sel if math.isfinite(best_sel) else None,
                "best_val": best_val_report,
                "history": history,
                "wall_sec": time.perf_counter() - started,
            }
            _atomic_json(out / "train_report.json", report)

            hashes: dict[str, str] = {}
            prefix = f"{out.name}/" if out.name == "production" else ""
            ckpt_names = ["best_model.pt", "last_model.pt", "train_report.json", *(p.name for p in sorted(out.glob("epoch_*.pt")))]
            for fn in ckpt_names:
                fp = out / fn
                if fp.is_file():
                    hashes[f"{prefix}{fn}"] = _sha256(fp)
            _atomic_json(out / "complete.json", {"status": "completed", "exp_id": args.exp_id, "hashes": hashes})
            summary = {"run_status": "completed", "exp_id": args.exp_id, "best_selection_composite": report["best_selection_composite"], "wall_sec": report["wall_sec"]}
            if run is not None:
                finish_v16_wandb(run, summary)
            return report
        return {}
    except Exception as exc:
        if rank == 0 and run is not None:
            try:
                finish_v16_wandb(run, {"run_status": "failed", "error": str(exc)})
            except Exception:
                pass
        raise
    finally:
        teardown_distributed(world_size)


if __name__ == "__main__":
    main()
