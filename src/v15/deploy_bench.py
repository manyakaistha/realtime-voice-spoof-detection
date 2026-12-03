"""Replay the complete one-window V15 detector path with Stage 5 parity checks."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import statistics
import threading
import time
from dataclasses import dataclass
from pathlib import Path

os.environ["WANDB_MODE"] = "offline"

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch import nn

from src.v14.audio_ops import crop_or_pad_wave, normalize_wave_fp32
from src.v14.calibrate_ensemble import apply_calibrator
from src.v14.config import CLIP_SAMPLES, SAMPLE_RATE, load_table
from src.v14.eval_stage5 import _discover_checkpoint
from src.v14.lora_fix import AttnLoraLinear
from src.v14.metrics import eer, min_dcf
from src.v14.models import build_detector, load_trainable_state
from src.v14.models.backbone_utils import resolve_backbone_name
from src.v14.train import choose_device

from .train import (
    SCRATCH_ROOT, _complete, _memory_peaks, _resolve_input_file, finish_offline_run, init_offline_run, sha256_file,
    write_json,
)

try:
    from . import config
except ImportError:
    config = None

VARIANTS = ("default_trio_fp16", "shared_xlsr_trio_fp16", "duo_fp16")
XLSR_BACKBONE = "facebook/wav2vec2-xls-r-300m"
WAVLM_BACKBONE = "microsoft/wavlm-large"
ARCH_TO_SLOT = {"sls_aasist": "aasist", "nes2net_x": "nes2net"}
LATENCY_LIMIT_MS = 250.0
VRAM_LIMIT_GB = 2.0
FP32_TOLERANCE = 1e-4


@dataclass
class _ActiveSlot:
    name: str = "aasist"


class _LoRASlot(nn.Module):
    def __init__(self, source: AttnLoraLinear):
        super().__init__()
        self.lora_A = source.lora_A
        self.lora_B = source.lora_B
        self.dropout = source.lora_dropout
        self.scaling = source.scaling

    def forward(self, value):
        return self.lora_B(self.lora_A(self.dropout(value))) * self.scaling


class DualSlotAttnLoraLinear(nn.Module):
    """One frozen projection and two LoRA slots, with V14 forward and weight semantics."""

    def __init__(self, aasist: AttnLoraLinear, nes2net: AttnLoraLinear, selector=None):
        super().__init__()
        self.base_layer = aasist.base_layer
        self.base_layer.requires_grad_(False)
        self.slots = nn.ModuleDict({"aasist": _LoRASlot(aasist), "nes2net": _LoRASlot(nes2net)})
        self._selector = selector if selector is not None else _ActiveSlot()
        self.in_features = self.base_layer.in_features
        self.out_features = self.base_layer.out_features

    @property
    def active_slot(self):
        return self._selector.name

    @active_slot.setter
    def active_slot(self, value):
        if value not in self.slots:
            raise ValueError(f"Unknown XLS-R adapter slot {value!r}")
        self._selector.name = value

    @property
    def weight(self):
        adapter = self.slots[self.active_slot]
        delta = (adapter.lora_B.weight @ adapter.lora_A.weight) * adapter.scaling
        return self.base_layer.weight + delta.to(dtype=self.base_layer.weight.dtype)

    @property
    def bias(self):
        return self.base_layer.bias

    def forward(self, x):
        base = self.base_layer(x)
        delta = self.slots[self.active_slot](x)
        return base + delta.to(dtype=base.dtype)


def frozen_backbone_sha256(backbone):
    """Hash original tensor identities, dtypes, shapes and bytes, excluding only LoRA slots."""
    digest = hashlib.sha256()
    for key, tensor in sorted(backbone.state_dict().items()):
        if any(part in {"lora_A", "lora_B", "slots"} for part in key.split(".")):
            continue
        header = json.dumps((key, str(tensor.dtype), list(tensor.shape)), separators=(",", ":")).encode()
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        digest.update(memoryview(data))
    return digest.hexdigest()


class SharedXLSRDualHead(nn.Module):
    """Take ownership of two detectors and retain only one base and both adapted heads."""

    def __init__(self, aasist, nes2net, *, expected_base_sha256=None):
        super().__init__()
        if (aasist.arch, nes2net.arch) != ("sls_aasist", "nes2net_x"):
            raise ValueError("Expected an SLS-AASIST detector and a Nes2Net-X detector")
        if aasist.mode != "lora" or nes2net.mode != "lora":
            raise ValueError("Shared XLS-R requires two LoRA checkpoints")
        if resolve_backbone_name(aasist.backbone_name) != resolve_backbone_name(nes2net.backbone_name):
            raise ValueError("Shared XLS-R requires identical pretrained model identifiers")
        left, right = aasist.ssl.backbone, nes2net.ssl.backbone
        if type(left) is not type(right) or left.config.to_dict() != right.config.to_dict():
            raise ValueError("Shared XLS-R requires identical backbone configurations")
        left_hash, right_hash = frozen_backbone_sha256(left), frozen_backbone_sha256(right)
        if left_hash != right_hash or (expected_base_sha256 is not None and left_hash != expected_base_sha256):
            raise ValueError(f"Frozen XLS-R SHA-256 mismatch: {left_hash}, {right_hash}, expected={expected_base_sha256}")
        self.base_sha256 = left_hash
        left_lora = {name: layer for name, layer in left.named_modules() if isinstance(layer, AttnLoraLinear)}
        right_lora = {name: layer for name, layer in right.named_modules() if isinstance(layer, AttnLoraLinear)}
        if not left_lora or left_lora.keys() != right_lora.keys():
            raise ValueError("XLS-R checkpoints have different adapted projections")
        self._selector = _ActiveSlot()
        self._forward_lock = threading.Lock()
        for name, layer in left_lora.items():
            parent, _, attr = name.rpartition(".")
            setattr(left.get_submodule(parent), attr, DualSlotAttnLoraLinear(layer, right_lora[name], self._selector))
        self.ssl = aasist.ssl
        self.nes2net_norm = nes2net.ssl.per_layer_ln
        self.heads = nn.ModuleDict({"aasist": aasist.head, "nes2net": nes2net.head})
        self.eval()

    def forward(self, wave, wave_mask=None):
        normalized = normalize_wave_fp32(wave, wave_mask)
        kwargs = {"output_hidden_states": True}
        if wave_mask is not None:
            kwargs["attention_mask"] = wave_mask.long()
        outputs = {}
        with self._forward_lock:
            try:
                for slot, norm in (("aasist", self.ssl.per_layer_ln), ("nes2net", self.nes2net_norm)):
                    self._selector.name = slot
                    hidden = self.ssl.backbone(normalized, **kwargs).hidden_states
                    states = norm(hidden)
                    mask = self.ssl.downsample_mask(wave_mask, states.shape[2])
                    outputs[slot] = self.heads[slot](states, mask)
            finally:
                self._selector.name = "aasist"
        return outputs


def _move_detector(model, device, half):
    """Cast resident backbone weights while preserving numerically sensitive V14 heads and norms."""
    if half and device.type == "cuda":
        model.ssl.backbone.to(device=device, dtype=torch.float16)
    return model.to(device).eval()


def _read_checkpoint(path, expected_sha256, name):
    digest = sha256_file(path)
    if expected_sha256 is None or digest != expected_sha256:
        raise ValueError(f"Checkpoint SHA-256 mismatch for {name}: {digest}, expected={expected_sha256}")
    # Archived checkpoints include NumPy values in their metrics metadata. SHA is checked first.
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved["version"] not in (14, 15) or saved["score_direction"] != "higher_is_spoof" or saved["exp_id"] != name:
        raise ValueError(f"Checkpoint identity mismatch for {name}")
    if saved["arch"] not in ("mhfa_disp", *ARCH_TO_SLOT):
        raise ValueError(f"Unsupported deployment member {saved['arch']}")
    expected = WAVLM_BACKBONE if saved["arch"] == "mhfa_disp" else XLSR_BACKBONE
    if resolve_backbone_name(saved["backbone"]) != expected:
        raise ValueError(f"{name} uses {saved['backbone']} but deployment requires {expected}")
    return saved, digest


def _build(saved):
    detector = build_detector(
        arch=saved["arch"], backbone_name=saved["backbone"], mode=saved["mode"],
        lora_r=int(saved.get("lora_r", 16)), grad_ckpt=False,
    )
    load_trainable_state(detector, saved["model_state_dict"])
    return detector.eval()


def _load_fusion(path, expected_sha256):
    digest = sha256_file(path)
    if not expected_sha256 or digest != expected_sha256:
        raise ValueError(f"Calibrator SHA-256 mismatch: {digest}, expected={expected_sha256}")
    cal = json.loads(Path(path).read_text())
    names = cal["model_names"]
    if (cal["score_direction"] != "higher_is_spoof" or len(names) != len(set(names))
            or cal["feature_names"] != names):
        raise ValueError("Deployment requires a frozen score-only calibrator and unique members")
    for key in ("means", "stds", "weights"):
        if len(cal[key]) != len(names) or not np.isfinite(cal[key]).all():
            raise ValueError(f"Invalid calibrator {key}")
    if min(cal["stds"]) <= 0 or not math.isfinite(cal["bias"]):
        raise ValueError("Invalid calibrator scale or bias")
    return cal, digest


def _check_readouts(cal, checkpoints):
    operational_alpha = getattr(config, "OPERATIONAL_MIL_ALPHA",
                                {"mhfa_disp": 0.0, "sls_aasist": 0.15, "nes2net_x": 0.15})
    for name in cal["model_names"]:
        alpha = (cal.get("mil_alpha") or {}).get(name, 0.0)
        if alpha != operational_alpha[checkpoints[name]["arch"]]:
            raise ValueError(f"Frozen MIL alpha for {name} disagrees with the operational readout")


def _duo_fusion(calibrator, names):
    indices = [calibrator["model_names"].index(name) for name in names]
    return {
        **calibrator, "model_names": names, "feature_names": names,
        **{key: [calibrator[key][index] for index in indices] for key in ("means", "stds", "weights")},
        "mil_alpha": {name: calibrator["mil_alpha"][name] for name in names},
    }


class _Deployment:
    def __init__(self, *, members, shared, fusion, device, short_policy):
        self.members = members
        self.shared = shared
        self.fusion = fusion
        self.device = device
        self.short_policy = short_policy

    @torch.inference_mode()
    def score(self, host_pcm):
        wave, mask = crop_or_pad_wave(host_pcm, CLIP_SAMPLES, train=False, short_policy=self.short_policy)
        wave = wave.unsqueeze(0).to(self.device)
        mask = mask.unsqueeze(0).to(self.device)
        with torch.autocast("cuda", enabled=self.device.type == "cuda"):
            outputs = {name: model(wave, mask) for name, model in self.members.items()}
            if self.shared:
                dual, names = self.shared
                outputs.update({names[slot]: value for slot, value in dual(wave, mask).items()})
        scores = torch.stack([
            torch.stack([outputs[name][key].float().reshape(()) for key in ("logit", "mil_logit")])
            for name in self.fusion["model_names"]
        ]).cpu().numpy()
        return _fuse(self.fusion, scores[None, ...]).item(), scores


def _fuse(cal, scores):
    raw = {name: scores[:, i, 0] for i, name in enumerate(cal["model_names"])}
    mil = {name: scores[:, i, 1] for i, name in enumerate(cal["model_names"])}
    return apply_calibrator(cal, raw, model_mil_scores_dict=mil)


def _build_deployment(variant, records, cal, device, short_policy, expected_base):
    names = cal["model_names"]
    members = {}
    shared = None
    if variant == "shared_xlsr_trio_fp16":
        slots = {ARCH_TO_SLOT[records[name]["arch"]]: name for name in names if records[name]["arch"] in ARCH_TO_SLOT}
        aasist = _build(records[slots["aasist"]])
        nes2net = _build(records[slots["nes2net"]])
        dual = SharedXLSRDualHead(aasist, nes2net, expected_base_sha256=expected_base)
        del aasist, nes2net
        shared = (_move_detector(dual, device, half=True), slots)
        names = [name for name in names if name not in slots.values()]
    for name in names:
        members[name] = _move_detector(_build(records[name]), device, half=True)
    return _Deployment(members=members, shared=shared, fusion=cal, device=device, short_policy=short_policy)


def _decode(path, offset):
    with sf.SoundFile(path) as audio:
        if audio.samplerate != SAMPLE_RATE or audio.format != "FLAC":
            raise ValueError(f"Expected a 16 kHz FLAC at {path}")
        audio.seek(offset)
        pcm = audio.read(CLIP_SAMPLES, dtype="float32", always_2d=True).mean(axis=1)
    if len(pcm) != CLIP_SAMPLES or not np.isfinite(pcm).all():
        raise ValueError(f"Expected exactly {CLIP_SAMPLES} finite decoded samples at {path}:{offset}")
    return torch.from_numpy(pcm.copy())


def _manifest_samples(manifest, count):
    df = load_table(manifest)
    if df["utt_id"].isna().any() or df["utt_id"].duplicated().any() or len(df) < count:
        raise ValueError(f"Manifest needs at least {count} unique, non-null clip IDs")
    if not df["label"].isin((0, 1)).all() or df["label"].nunique() != 2:
        raise ValueError("Manifest requires both classes and binary labels")
    catalog = []
    for row in df.itertuples(index=False):
        offset = getattr(row, "start_sample", 0)
        if pd.isna(offset) or int(offset) != offset or offset < 0:
            raise ValueError(f"Invalid start_sample for {row.utt_id}")
        path = Path(manifest).parent / Path(row.path)
        catalog.append((str(row.utt_id), int(row.label), path, int(offset)))
    return catalog


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _device_cleanup(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


@torch.inference_mode()
def _member_scores(model, samples, device, short_policy, amp):
    rows = []
    for pcm in samples:
        wave, mask = crop_or_pad_wave(pcm, CLIP_SAMPLES, train=False, short_policy=short_policy)
        with torch.autocast("cuda", enabled=amp):
            out = model(wave[None, :].to(device), mask[None, :].to(device))
        rows.append(torch.stack((out["logit"], out["mil_logit"]), dim=-1).float().cpu().numpy()[0])
    return np.stack(rows)


def _verify_shared_fp32(records, samples, device, short_policy, expected_base):
    pair = {record["arch"]: _build(record) for record in records.values() if record["arch"] in ARCH_TO_SLOT}
    baseline = {
        ARCH_TO_SLOT[arch]: _member_scores(model.to(device), samples, device, short_policy, amp=False)
        for arch, model in pair.items()
    }
    for model in pair.values():
        model.cpu()
    dual = SharedXLSRDualHead(pair["sls_aasist"], pair["nes2net_x"], expected_base_sha256=expected_base).to(device)
    actual = {slot: [] for slot in baseline}
    with torch.inference_mode():
        for pcm in samples:
            wave, mask = crop_or_pad_wave(pcm, CLIP_SAMPLES, train=False, short_policy=short_policy)
            for slot, out in dual(wave[None, :].to(device), mask[None, :].to(device)).items():
                actual[slot].append([out["logit"].item(), out["mil_logit"].item()])
    diff = {slot: float(np.max(np.abs(np.asarray(actual[slot]) - reference))) for slot, reference in baseline.items()}
    if not all(math.isfinite(val) and val < FP32_TOLERANCE for val in diff.values()):
        raise ValueError(f"FP32 shared-base parity exceeded {FP32_TOLERANCE}: {diff}")
    return {"base_sha256": dual.base_sha256, "fp32_max_abs_score_diff_per_head": diff}


def _score_parity(actual, baseline, fused, labels, cal, tolerance):
    expected = _fuse(cal, baseline)
    delta = np.abs(actual - baseline)
    fused_delta = np.abs(fused - expected)
    def score_metrics(scores):
        metrics = {"eer": eer(labels, scores)[0], "min_dcf": min_dcf(labels, scores)[0]}
        if "optimal_threshold" in cal:
            metrics["accuracy_at_frozen_threshold"] = float(np.mean((scores >= cal["optimal_threshold"]) == labels))
        return metrics
    max_abs = max(float(delta.max()), float(fused_delta.max()))
    return {
        "max_abs_member_diff": {
            name: {"logit": float(delta[:, i, 0].max()), "mil_logit": float(delta[:, i, 1].max())}
            for i, name in enumerate(cal["model_names"])
        },
        "fused_max_abs_diff": float(fused_delta.max()), "max_abs_tolerance": tolerance,
        "stage5": score_metrics(expected), "deployed": score_metrics(fused),
        "passes": bool(max_abs < tolerance),
    }


def run_deploy_benchmark(
    *, manifest, out_dir, variants=VARIANTS, calibrator_path=None, calibrator_sha256=None,
    checkpoint_paths=None, checkpoint_sha256s=None, expected_base_sha256=None, duo_calibrator_path=None,
    duo_calibrator_sha256=None, input_root="/kaggle/input", device_name="auto",
    warmup=10, clips_per_run=50, runs=5, fp16_tolerance=0.10,
):
    """Measure full host PCM to scalar latency and peak resident-plus-activation CUDA memory."""
    variants = tuple(variants)
    if not variants or len(variants) != len(set(variants)) or not set(variants) <= set(VARIANTS):
        raise ValueError(f"Choose unique variants from {VARIANTS}")
    if min(warmup, clips_per_run, runs) < 1 or not math.isfinite(fp16_tolerance) or fp16_tolerance <= 0:
        raise ValueError("Expected positive run counts and FP16 parity tolerance")
    device = choose_device(device_name)
    if not Path("/kaggle/working").is_dir():
        os.environ.setdefault("HF_HOME", str(SCRATCH_ROOT / "hf_cache"))
        os.environ.setdefault("TORCH_HOME", str(SCRATCH_ROOT / "torch_cache"))
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Expected an empty output directory, got {out}")
    if calibrator_path:
        calibrator_path = _resolve_input_file(calibrator_path, input_root)
    if duo_calibrator_path:
        duo_calibrator_path = _resolve_input_file(duo_calibrator_path, input_root)
    cal_path = calibrator_path or getattr(config, "V14_CALIBRATOR_PATH", None)
    cal, cal_hash = _load_fusion(cal_path, calibrator_sha256 or getattr(config, "V14_CALIBRATOR_SHA256", None))
    manifest = _resolve_input_file(manifest, input_root)
    catalog = _manifest_samples(manifest, clips_per_run)
    selected = catalog[:clips_per_run]
    labels = np.asarray([row[1] for row in selected])
    if len(np.unique(labels)) != 2:
        raise ValueError("The first timed manifest clips must include both classes for score parity")
    specs = getattr(config, "V14_FROZEN_SPECS", {})
    cache = getattr(config, "V15_CKPT_CACHE_DIR", SCRATCH_ROOT / "v14_frozen_ckpts")
    paths = dict(checkpoint_paths or {})
    pinned = dict(checkpoint_sha256s or {})
    checkpoint_hashes = {}
    resolved_paths = {}
    short_policies = set()
    duo_cal = None
    duo_hash = None
    if duo_calibrator_path:
        duo_cal, duo_hash = _load_fusion(duo_calibrator_path, duo_calibrator_sha256)
    records = {}
    run = init_offline_run(
        exp_id="v15-deploy-bench", run_name="v15-deploy-bench", group="v15-deployment",
        job_type="bench", config={
            "manifest": str(manifest), "manifest_sha256": sha256_file(manifest), "variants": list(variants),
            "warmup": warmup, "clips_per_run": clips_per_run, "runs": runs, "device": str(device),
            "calibrator_sha256": cal_hash, "duo_calibrator_sha256": duo_hash,
            "fp16_tolerance": fp16_tolerance, "base_sha256_pin": expected_base_sha256,
        },
        tags=["v15", "deployment", device.type], notes="Measure decoded host PCM to calibrated returned score.",
        wandb_dir=out,
    )
    failures = []
    run_summary = {"run_status": "failed"}
    try:
        all_names = list(cal["model_names"])
        if len(all_names) != 3:
            raise ValueError("The primary calibrator must contain the three deployment members")
        for name in all_names:
            spec = specs.get(name, {})
            if name in paths:
                path = _resolve_input_file(paths[name], input_root)
            else:
                path = Path(cache) / name / "best_model.pt"
                if not path.is_file():
                    path = _discover_checkpoint(Path(input_root), spec.get("kernel_slug", name))
            resolved_paths[name] = path
            records[name], checkpoint_hashes[name] = _read_checkpoint(
                path, pinned.get(name, spec.get("ckpt_sha256")), name,
            )
            short_policies.add(str(records[name].get("short_policy", "xfa")))
        if len(short_policies) != 1:
            raise ValueError("The deployed members must share a Stage 5 short-audio policy")
        short_policy = short_policies.pop()
        if {record["arch"] for record in records.values()} != {"mhfa_disp", *ARCH_TO_SLOT}:
            raise ValueError("Expected exactly WavLM-Large/MHFA and the two distinct XLS-R heads")
        _check_readouts(cal, records)
        duo_names = [name for name in all_names if records[name]["arch"] != "sls_aasist"]
        if duo_cal:
            if set(duo_cal["model_names"]) != set(duo_names):
                raise ValueError("Duo calibrator members disagree with the deployment duo")
            _check_readouts(duo_cal, records)
        calibrators = {variant: cal for variant in variants}
        calibrators["duo_fp16"] = duo_cal or _duo_fusion(cal, duo_names)

        decode_ms = []
        samples = []
        for uid, _, path, offset in selected:
            try:
                start = time.perf_counter()
                samples.append(_decode(path, offset))
                decode_ms.append((time.perf_counter() - start) * 1000)
            except Exception as exc:
                failures.append({"stage": "flac_decode", "utt_id": uid, "error": str(exc)})
                raise
        if warmup > len(samples):
            raise ValueError("Warmup count exceeds decoded clip count")
        if "shared_xlsr_trio_fp16" in variants:
            shared_check = _verify_shared_fp32(
                records, samples[:min(4, len(samples))], device, short_policy, expected_base_sha256,
            )
            expected_base_sha256 = shared_check["base_sha256"]
            _device_cleanup(device)
        else:
            shared_check = None
        baseline = {}
        for name, record in records.items():
            model = _move_detector(_build(record), device, half=False)
            baseline[name] = _member_scores(model, samples, device, short_policy, amp=device.type == "cuda")
            del model
            _device_cleanup(device)
        batches = {name: [] for name in variants}
        references = {}
        for run_idx in range(runs):
            for variant in variants:
                _device_cleanup(device)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                _sync(device)
                begin = time.perf_counter()
                resident_records = {
                    name: _read_checkpoint(resolved_paths[name], checkpoint_hashes[name], name)[0]
                    for name in calibrators[variant]["model_names"]
                }
                deployment = _build_deployment(
                    variant, resident_records, calibrators[variant], device, short_policy, expected_base_sha256,
                )
                del resident_records
                _sync(device)
                cold_load_sec = time.perf_counter() - begin
                try:
                    for clip_idx in range(warmup):
                        deployment.score(samples[clip_idx])
                    _sync(device)
                    durations, fused, member_scores = [], [], []
                    for clip_idx, pcm in enumerate(samples):
                        try:
                            start = time.perf_counter()
                            score, members = deployment.score(pcm)
                            _sync(device)
                            durations.append((time.perf_counter() - start) * 1000)
                            if not np.isfinite(score) or not np.isfinite(members).all():
                                raise FloatingPointError("Non-finite deployed score")
                            fused.append(score)
                            member_scores.append(members)
                        except Exception as exc:
                            failures.append({"stage": "inference", "variant": variant, "run": run_idx + 1,
                                             "utt_id": selected[clip_idx][0], "error": str(exc)})
                            raise
                    cal_variant = calibrators[variant]
                    reference = np.stack([baseline[name] for name in cal_variant["model_names"]], axis=1)
                    actual = np.stack(member_scores)
                    parity = _score_parity(
                        actual, reference, np.asarray(fused), labels, cal_variant,
                        fp16_tolerance if device.type == "cuda" else FP32_TOLERANCE,
                    )
                    references.setdefault(variant, actual)
                    report = {
                        "run": run_idx + 1, "n_clips": len(durations), "cold_start_load_sec": cold_load_sec,
                        "p95_ms": float(np.percentile(durations, 95)), "mean_ms": statistics.mean(durations),
                        "latency_ms": durations, **_memory_peaks(device), "parity": parity, "error_count": 0,
                    }
                    batches[variant].append(report)
                    run.log({f"{variant}/{key}": value for key, value in report.items() if value is not None and
                             isinstance(value, (int, float))})
                finally:
                    del deployment

        summaries = {}
        for variant, results in batches.items():
            p95s = [result["p95_ms"] for result in results]
            load_times = [result["cold_start_load_sec"] for result in results]
            peaks = {key: max(result[key] for result in results) if device.type == "cuda" else None
                     for key in _memory_peaks(device)}
            passes_parity = all(result["parity"]["passes"] for result in results)
            summaries[variant] = {
                "p95_ms": max(p95s), "median_run_p95_ms": statistics.median(p95s),
                "run_p95_range_ms": [min(p95s), max(p95s)],
                "mean_ms": statistics.mean(result["mean_ms"] for result in results), **peaks,
                "median_cold_start_load_sec": statistics.median(load_times),
                "cold_start_load_range_sec": [min(load_times), max(load_times)],
                "error_count": 0, "passes_score_parity": passes_parity,
                "passes_release_gate": bool(device.type == "cuda" and max(p95s) <= LATENCY_LIMIT_MS and
                                            peaks["peak_allocated_gb_dec"] <= VRAM_LIMIT_GB and passes_parity),
                "runs": results,
                "fusion": "trio_weight_projection" if variant == "duo_fp16" and duo_cal is None else "frozen_calibrator",
            }
        if shared_check and "default_trio_fp16" in references:
            shared_check["deployed_max_abs_diff_vs_separate"] = float(np.max(np.abs(
                references["default_trio_fp16"] - references["shared_xlsr_trio_fp16"],
            )))
        report = {
            "status": "completed" if all(record["passes_score_parity"] for record in summaries.values()) else "parity_failed",
            "device": str(device), "resident_backbone_dtype": "float16" if device.type == "cuda" else "float32",
            "heads_and_per_layer_norm_dtype": "float32",
            "manifest": str(manifest), "manifest_sha256": sha256_file(manifest), "clips": [row[0] for row in selected],
            "warmups_per_run": warmup, "timed_clips_per_run": clips_per_run, "runs_per_variant": runs,
            "variant_order": list(variants),
            "checkpoint_sha256s": checkpoint_hashes, "calibrator_sha256": cal_hash, "duo_calibrator_sha256": duo_hash,
            "flac_decode": {"n_clips": len(decode_ms), "mean_ms": statistics.mean(decode_ms),
                            "p95_ms": float(np.percentile(decode_ms, 95)), "error_count": 0},
            "shared_xlsr_parity": shared_check, "variants": summaries,
            "release_gate_limits": {"p95_ms": LATENCY_LIMIT_MS, "peak_allocated_gb_dec": VRAM_LIMIT_GB},
        }
        write_json(out / "deploy_bench.json", report)
        run_summary = {"run_status": report["status"], "error_count": 0,
                       "release_gates": {k: v["passes_release_gate"] for k, v in summaries.items()}}
        run.summary.update(run_summary)
        if report["status"] != "completed":
            raise ValueError("Deployment score parity failed. See deploy_bench.json for per-head discrepancies.")
    except Exception as exc:
        if not failures:
            failures.append({"stage": "setup_or_parity", "error": str(exc)})
        run_summary = {"run_status": "failed", "error_count": len(failures)}
        run.summary.update(run_summary)
        write_json(out / "deploy_bench_failure.json", {"error_count": len(failures), "errors": failures})
        raise
    finally:
        finish_offline_run(run, run_summary)
    _complete(out, Path(run.dir).parent)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    default_out = Path("/kaggle/working/production") if Path("/kaggle/working").is_dir() else SCRATCH_ROOT / "deploy_bench"
    parser.add_argument("--out-dir", default=str(default_out))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--input-root", default="/kaggle/input")
    parser.add_argument("--calibrator-path")
    parser.add_argument("--calibrator-sha256")
    parser.add_argument("--duo-calibrator-path")
    parser.add_argument("--duo-calibrator-sha256")
    parser.add_argument("--expected-base-sha256")
    parser.add_argument("--checkpoint", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--checkpoint-sha256", action="append", default=[], metavar="NAME=SHA256")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--clips-per-run", type=int, default=50)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--fp16-tolerance", type=float, default=0.10)
    args = parser.parse_args(argv)
    return run_deploy_benchmark(
        manifest=args.manifest, out_dir=args.out_dir, variants=args.variants, device_name=args.device,
        input_root=args.input_root, calibrator_path=args.calibrator_path, calibrator_sha256=args.calibrator_sha256,
        duo_calibrator_path=args.duo_calibrator_path, duo_calibrator_sha256=args.duo_calibrator_sha256,
        expected_base_sha256=args.expected_base_sha256, checkpoint_paths=dict(value.split("=", 1) for value in args.checkpoint),
        checkpoint_sha256s=dict(value.split("=", 1) for value in args.checkpoint_sha256),
        warmup=args.warmup, clips_per_run=args.clips_per_run, runs=args.runs, fp16_tolerance=args.fp16_tolerance,
    )


if __name__ == "__main__":
    main()
