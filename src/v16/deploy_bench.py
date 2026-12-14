"""V16 single-T4 FP16 deployment parity, latency (<=250ms p95), and VRAM (<=2.0GB) benchmark."""
from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch import nn

from src.v14.audio_ops import crop_or_pad_wave, normalize_wave_fp32
from src.v14.lora_fix import AttnLoraLinear
from src.v14.metrics import eer, min_dcf
from src.v14.models import build_detector, load_trainable_state
from src.v14.models.backbone_utils import resolve_backbone_name
from src.v14.train import choose_device
from src.v15.calibrate_v15 import apply_v15_calibrator, extract_quality_features, quality_supported
from src.v15.deploy_bench import (
    ARCH_TO_SLOT,
    CLIP_SAMPLES,
    FP32_TOLERANCE,
    LATENCY_LIMIT_MS,
    SAMPLE_RATE,
    VRAM_LIMIT_GB,
    WAVLM_BACKBONE,
    XLSR_BACKBONE,
    SharedXLSRDualHead,
    _ActiveSlot,
    _LoRASlot,
    _complete,
    _decode,
    _device_cleanup,
    _discover_checkpoint,
    _manifest_samples,
    _memory_peaks,
    _resolve_input_file,
    _sync,
    frozen_backbone_sha256,
)
from src.v15.eval_dev import finish_offline_run, init_offline_run, sha256_file, write_json

from .config import BACKBONE_ALIASES, OPERATIONAL_MIL_ALPHA, SUPPORTED_ARCHS, V16_SCRATCH_ROOT
from .non_ssl_v16 import MaskedNonSSLCQTPhaseDetector

V16_VARIANTS = (
    "duo_fp16",
    "shared_xlsr_trio_fp16",
    "shared_wavlm_trio_fp16",
    "distinct_3bb_trio_fp16",
    "shared_trio_plus_nonssl_fp16",
    "distinct_3bb_plus_nonssl_fp16",
)
SHARED_XLSR_VARIANTS = {"shared_xlsr_trio_fp16", "shared_trio_plus_nonssl_fp16"}
SHARED_WAVLM_VARIANTS = {"shared_wavlm_trio_fp16"}
SHARED_VARIANTS = SHARED_XLSR_VARIANTS | SHARED_WAVLM_VARIANTS


class NamedDualSlotAttnLoraLinear(nn.Module):
    """One frozen linear projection and two named LoRA adapter slots sharing a selector."""

    def __init__(self, slot_a: str, left: AttnLoraLinear, slot_b: str, right: AttnLoraLinear, selector=None):
        super().__init__()
        self.base_layer = left.base_layer
        self.base_layer.requires_grad_(False)
        self.slots = nn.ModuleDict({slot_a: _LoRASlot(left), slot_b: _LoRASlot(right)})
        self._selector = selector if selector is not None else _ActiveSlot(slot_a)
        self.in_features = self.base_layer.in_features
        self.out_features = self.base_layer.out_features

    @property
    def active_slot(self) -> str:
        return self._selector.name

    @active_slot.setter
    def active_slot(self, value: str) -> None:
        if value not in self.slots:
            raise ValueError(f"Unknown adapter slot {value!r}")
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


class SharedWavLMDualHead(nn.Module):
    """Share one frozen WavLM-Large backbone across two LoRA MHFA-Disp detectors."""

    def __init__(self, left, right, *, slot_names: tuple[str, str] = ("wavlm_0", "wavlm_1"), expected_base_sha256: str | None = None):
        super().__init__()
        slot_0, slot_1 = slot_names
        if (left.arch, right.arch) != ("mhfa_disp", "mhfa_disp"):
            raise ValueError(f"Shared WavLM requires two mhfa_disp detectors, got {(left.arch, right.arch)}")
        if left.mode != "lora" or right.mode != "lora":
            raise ValueError("Shared WavLM requires two LoRA checkpoints")
        if resolve_backbone_name(left.backbone_name) != WAVLM_BACKBONE or resolve_backbone_name(right.backbone_name) != WAVLM_BACKBONE:
            raise ValueError(f"Shared WavLM requires {WAVLM_BACKBONE} backbones")
        left_bb, right_bb = left.ssl.backbone, right.ssl.backbone
        if type(left_bb) is not type(right_bb) or left_bb.config.to_dict() != right_bb.config.to_dict():
            raise ValueError("Shared WavLM requires identical backbone configurations")
        left_hash, right_hash = frozen_backbone_sha256(left_bb), frozen_backbone_sha256(right_bb)
        if left_hash != right_hash or (expected_base_sha256 is not None and left_hash != expected_base_sha256):
            raise ValueError(f"Frozen WavLM SHA-256 mismatch: {left_hash}, {right_hash}, expected={expected_base_sha256}")
        self.base_sha256 = left_hash
        left_lora = {name: layer for name, layer in left_bb.named_modules() if isinstance(layer, AttnLoraLinear)}
        right_lora = {name: layer for name, layer in right_bb.named_modules() if isinstance(layer, AttnLoraLinear)}
        if not left_lora or left_lora.keys() != right_lora.keys():
            raise ValueError("WavLM checkpoints have different adapted projections")
        self._selector = _ActiveSlot(slot_0)
        self._forward_lock = threading.Lock()
        for name, layer in left_lora.items():
            parent, _, attr = name.rpartition(".")
            setattr(left_bb.get_submodule(parent), attr, NamedDualSlotAttnLoraLinear(slot_0, layer, slot_1, right_lora[name], self._selector))
        self.ssl = left.ssl
        self.norms = nn.ModuleDict({slot_0: left.ssl.per_layer_ln, slot_1: right.ssl.per_layer_ln})
        self.heads = nn.ModuleDict({slot_0: left.head, slot_1: right.head})
        self.slot_names = (slot_0, slot_1)
        self.eval()

    def forward(self, wave, wave_mask=None):
        normalized = normalize_wave_fp32(wave, wave_mask)
        kwargs = {"output_hidden_states": True}
        if wave_mask is not None:
            kwargs["attention_mask"] = wave_mask.long()
        outputs = {}
        with self._forward_lock:
            try:
                for slot in self.slot_names:
                    self._selector.name = slot
                    try:
                        hidden = self.ssl.backbone(normalized, **kwargs).hidden_states
                    except TypeError:
                        no_mask_kwargs = {k: v for k, v in kwargs.items() if k != "attention_mask"}
                        hidden = self.ssl.backbone(normalized, **no_mask_kwargs).hidden_states
                    states = self.norms[slot](hidden)
                    mask = self.ssl.downsample_mask(wave_mask, states.shape[2])
                    outputs[slot] = self.heads[slot](states, mask)
            finally:
                self._selector.name = self.slot_names[0]
        return outputs


def resolve_wavlm_slots(records: dict, names: list[str]) -> dict[str, str]:
    """Pair the two MHFA-Disp WavLM-Large members in calibrator order for backbone sharing."""
    wav_names = [n for n in names if records[n].get("arch") == "mhfa_disp"]
    if len(wav_names) != 2:
        raise ValueError(f"shared_wavlm_trio_fp16 requires 2 mhfa_disp members, got {wav_names}")
    return {"wavlm_0": wav_names[0], "wavlm_1": wav_names[1]}


def _read_v16_checkpoint(path: Path, expected_sha256: str | None, name: str):
    digest = sha256_file(path)
    if expected_sha256 is None or digest != expected_sha256:
        raise ValueError(f"Checkpoint SHA-256 mismatch for {name}: {digest}, expected={expected_sha256}")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(saved, dict) or saved.get("version") not in (14, 15, 16):
        raise ValueError(f"Checkpoint version mismatch for {name}: {saved.get('version') if isinstance(saved, dict) else type(saved)}")
    if saved.get("score_direction") != "higher_is_spoof":
        raise ValueError(f"Checkpoint score_direction mismatch for {name}")
    exp_id = saved.get("exp_id")
    if exp_id and name != exp_id and not name.startswith(f"{exp_id}-"):
        raise ValueError(f"Checkpoint identity mismatch for {name}: exp_id={exp_id!r}")
    if saved.get("arch") not in SUPPORTED_ARCHS:
        raise ValueError(f"Unsupported deployment member arch {saved.get('arch')!r}")
    return saved, digest


def _build_v16_detector(saved: dict):
    arch = saved["arch"]
    if arch == "non_ssl_cqt_phase":
        model = MaskedNonSSLCQTPhaseDetector(dropout=0.2, grad_ckpt=False)
    else:
        bb_raw = saved.get("backbone") or XLSR_BACKBONE
        bb = BACKBONE_ALIASES.get(str(bb_raw), str(bb_raw))
        model = build_detector(
            arch=arch,
            backbone_name=bb,
            mode=saved.get("mode", "lora"),
            lora_r=int(saved.get("lora_r", 16)),
            grad_ckpt=False,
        )
    load_trainable_state(model, saved["model_state_dict"])
    return model.eval()


def _move_v16_detector(model: torch.nn.Module, device: torch.device, half: bool) -> torch.nn.Module:
    if half and device.type == "cuda" and hasattr(model, "ssl") and hasattr(model.ssl, "backbone"):
        model.ssl.backbone.to(device=device, dtype=torch.float16)
    return model.to(device).eval()


def _load_v16_fusion(path: Path, expected_sha256: str):
    digest = sha256_file(path)
    if not expected_sha256 or digest != expected_sha256:
        raise ValueError(f"Calibrator SHA-256 mismatch: {digest}, expected={expected_sha256}")
    cal = json.loads(Path(path).read_text())
    names = cal["model_names"]
    if cal["score_direction"] != "higher_is_spoof" or len(names) != len(set(names)) or cal["feature_names"] != names:
        raise ValueError("Deployment requires a frozen score-only calibrator with unique members")
    for key in ("means", "stds", "weights"):
        if len(cal[key]) != len(names) or not np.isfinite(cal[key]).all():
            raise ValueError(f"Invalid calibrator {key}")
    if min(cal["stds"]) <= 0 or not math.isfinite(cal["bias"]):
        raise ValueError("Invalid calibrator scale or bias")
    return cal, digest


def _quality_df_from_pcms(pcms: list[torch.Tensor]) -> pd.DataFrame:
    rows = []
    for pcm in pcms:
        feats = extract_quality_features(pcm, sr=SAMPLE_RATE)
        feats["quality_supported"] = bool(quality_supported(feats))
        rows.append(feats)
    return pd.DataFrame(rows)


def _fuse_v16(cal: dict, scores: np.ndarray, quality: pd.DataFrame | None = None) -> np.ndarray:
    mil_alpha = cal.get("mil_alpha") or {}
    blended = {}
    for i, name in enumerate(cal["model_names"]):
        a = float(mil_alpha.get(name, 0.0))
        blended[name] = (1.0 - a) * scores[:, i, 0] + a * scores[:, i, 1]
    llr, _ = apply_v15_calibrator(cal, blended, quality)
    return llr


def _member_scores(model: torch.nn.Module, samples: list[torch.Tensor], device: torch.device, short_policy: str, amp: bool) -> np.ndarray:
    rows = []
    with torch.inference_mode():
        for pcm in samples:
            wave, mask = crop_or_pad_wave(pcm, CLIP_SAMPLES, train=False, short_policy=short_policy)
            with torch.autocast("cuda", enabled=(amp and device.type == "cuda")):
                out = model(wave[None, :].to(device), mask[None, :].to(device))
            rows.append(torch.stack((out["logit"], out["mil_logit"]), dim=-1).float().cpu().numpy()[0])
    return np.stack(rows)


def _verify_shared_fp32(
    records: dict,
    names: list[str],
    samples: list[torch.Tensor],
    device: torch.device,
    short_policy: str,
    expected_base: str | None,
    variants: tuple[str, ...] = (),
):
    use_wavlm = any(v in SHARED_WAVLM_VARIANTS for v in variants)
    use_xlsr = any(v in SHARED_XLSR_VARIANTS for v in variants)
    if use_wavlm and use_xlsr:
        raise ValueError("Cannot mix shared_wavlm and shared_xlsr variants in a single parity check")
    if use_wavlm:
        slots = resolve_wavlm_slots(records, names)
        pair = {slot: _build_v16_detector(records[mname]) for slot, mname in slots.items()}
        kind = "wavlm"
    else:
        slots = {
            ARCH_TO_SLOT[records[n]["arch"]]: n
            for n in names
            if records[n]["arch"] in ARCH_TO_SLOT
        }
        if set(slots) != {"aasist", "nes2net"}:
            raise ValueError(f"Shared XLS-R variant requires both sls_aasist and nes2net_x slots, got {sorted(slots)}")
        pair = {slot: _build_v16_detector(records[mname]) for slot, mname in slots.items()}
        kind = "xlsr"
    baseline = {
        slot: _member_scores(model.to(device), samples, device, short_policy, amp=False)
        for slot, model in pair.items()
    }
    for m in pair.values():
        m.cpu()
    if kind == "wavlm":
        dual = SharedWavLMDualHead(pair["wavlm_0"], pair["wavlm_1"], expected_base_sha256=expected_base).to(device)
    else:
        dual = SharedXLSRDualHead(pair["aasist"], pair["nes2net"], expected_base_sha256=expected_base).to(device)
    actual = {slot: [] for slot in baseline}
    with torch.inference_mode():
        for pcm in samples:
            wave, mask = crop_or_pad_wave(pcm, CLIP_SAMPLES, train=False, short_policy=short_policy)
            for slot, out in dual(wave[None, :].to(device), mask[None, :].to(device)).items():
                actual[slot].append([out["logit"].item(), out["mil_logit"].item()])
    diff = {slot: float(np.max(np.abs(np.asarray(actual[slot]) - ref))) for slot, ref in baseline.items()}
    if not all(math.isfinite(val) and val < FP32_TOLERANCE for val in diff.values()):
        raise ValueError(f"FP32 shared-base parity exceeded {FP32_TOLERANCE}: {diff}")
    return {"kind": kind, "slots": slots, "base_sha256": dual.base_sha256, "fp32_max_abs_score_diff_per_head": diff}


class _V16Deployment:
    def __init__(self, *, members: dict, shared, fusion: dict, device: torch.device, short_policy: str):
        self.members = members
        self.shared = shared
        self.fusion = fusion
        self.device = device
        self.short_policy = short_policy

    @torch.inference_mode()
    def score(self, host_pcm: torch.Tensor):
        wave, mask = crop_or_pad_wave(host_pcm, CLIP_SAMPLES, train=False, short_policy=self.short_policy)
        wave = wave.unsqueeze(0).to(self.device)
        mask = mask.unsqueeze(0).to(self.device)
        with torch.autocast("cuda", enabled=(self.device.type == "cuda")):
            outputs = {name: model(wave, mask) for name, model in self.members.items()}
            if self.shared:
                dual, slot_names = self.shared
                outputs.update({slot_names[slot]: value for slot, value in dual(wave, mask).items()})
        scores = torch.stack([
            torch.stack([outputs[name][key].float().reshape(()) for key in ("logit", "mil_logit")])
            for name in self.fusion["model_names"]
        ]).cpu().numpy()
        quality = _quality_df_from_pcms([host_pcm]) if self.fusion.get("router") else None
        return _fuse_v16(self.fusion, scores[None, ...], quality=quality).item(), scores


def _build_deployment(variant: str, records: dict, cal: dict, device: torch.device, short_policy: str, expected_base: str | None) -> _V16Deployment:
    names = list(cal["model_names"])
    members = {}
    shared = None
    if variant in SHARED_WAVLM_VARIANTS:
        slots = resolve_wavlm_slots(records, names)
        left = _build_v16_detector(records[slots["wavlm_0"]])
        right = _build_v16_detector(records[slots["wavlm_1"]])
        dual = SharedWavLMDualHead(left, right, expected_base_sha256=expected_base)
        del left, right
        shared = (_move_v16_detector(dual, device, half=True), slots)
        names = [n for n in names if n not in slots.values()]
    elif variant in SHARED_XLSR_VARIANTS:
        slots = {ARCH_TO_SLOT[records[n]["arch"]]: n for n in names if records[n]["arch"] in ARCH_TO_SLOT}
        aasist = _build_v16_detector(records[slots["aasist"]])
        nes2net = _build_v16_detector(records[slots["nes2net"]])
        dual = SharedXLSRDualHead(aasist, nes2net, expected_base_sha256=expected_base)
        del aasist, nes2net
        shared = (_move_v16_detector(dual, device, half=True), slots)
        names = [n for n in names if n not in slots.values()]
    for name in names:
        members[name] = _move_v16_detector(_build_v16_detector(records[name]), device, half=True)
    return _V16Deployment(members=members, shared=shared, fusion=cal, device=device, short_policy=short_policy)


def run_v16_deploy_benchmark(
    *,
    manifest: str | Path,
    out_dir: str | Path,
    variants: tuple[str, ...] = V16_VARIANTS,
    device_name: str = "auto",
    input_root: str | Path = "/kaggle/input",
    calibrator_path: str | Path,
    calibrator_sha256: str,
    expected_base_sha256: str | None = None,
    checkpoint_paths: dict[str, str] | None = None,
    checkpoint_sha256s: dict[str, str] | None = None,
    warmup: int = 10,
    clips_per_run: int = 50,
    runs: int = 5,
    fp16_tolerance: float = 0.10,
    disable_wandb: bool = False,
) -> dict:
    device = choose_device(device_name)
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Expected empty output dir, got {out}")

    input_root_p = Path(input_root)
    manifest_p = _resolve_input_file(manifest, input_root_p)
    cal_p = _resolve_input_file(calibrator_path, input_root_p)
    cal, cal_sha = _load_v16_fusion(cal_p, calibrator_sha256)
    names = list(cal["model_names"])

    ck_paths = dict(checkpoint_paths or {})
    ck_shas = dict(checkpoint_sha256s or {})
    records = {}
    ck_hashes = {}
    for name in names:
        cp = _resolve_input_file(ck_paths[name], input_root_p) if name in ck_paths else _discover_checkpoint(input_root_p, name)
        saved, digest = _read_v16_checkpoint(cp, ck_shas.get(name), name)
        records[name] = saved
        ck_hashes[name] = digest

    policies = {str(rec.get("short_policy", "xfa")) for rec in records.values()}
    if len(policies) != 1:
        raise ValueError(f"Checkpoint short_policy disagreement: {policies}")
    short_policy = policies.pop()

    catalog = _manifest_samples(manifest_p, clips_per_run)
    selected = catalog[:clips_per_run]
    labels = np.array([row[1] for row in selected], dtype=np.int64)
    pcms = []
    decode_ms = []
    for _, _, path, offset in selected:
        t_dec = time.perf_counter()
        pcm = _decode(path, offset)
        decode_ms.append((time.perf_counter() - t_dec) * 1000.0)
        pcms.append(pcm)

    run = None if disable_wandb else init_offline_run(
        exp_id="v16-deploy-bench",
        run_name=f"v16-deploy-bench-{device.type}",
        group="v16-phase4",
        job_type="deploy_bench",
        config={
            "variants": list(variants),
            "model_names": names,
            "calibrator_sha256": cal_sha,
            "checkpoint_sha256s": ck_hashes,
            "device": str(device),
            "warmup": warmup,
            "clips_per_run": clips_per_run,
            "runs": runs,
        },
        tags=["v16", "deploy-bench", device.type],
        notes="V16 T4 FP16 deployment latency, VRAM, and parity verification",
        wandb_dir=out,
    )

    run_summary = {"run_status": "failed"}
    try:
        baseline = {}
        for name in names:
            m = _move_v16_detector(_build_v16_detector(records[name]), device, half=False)
            baseline[name] = _member_scores(m, pcms, device, short_policy, amp=False)
            del m
            _device_cleanup(device)

        ref_quality = _quality_df_from_pcms(pcms) if cal.get("router") else None

        shared_check = None
        if any(v in SHARED_VARIANTS for v in variants):
            shared_check = _verify_shared_fp32(records, names, pcms, device, short_policy, expected_base_sha256, variants=variants)
            _device_cleanup(device)

        batches = {}
        for variant in variants:
            batches[variant] = []
            for run_idx in range(runs):
                _device_cleanup(device)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                t0 = time.perf_counter()
                deployment = _build_deployment(variant, records, cal, device, short_policy, expected_base_sha256)
                _sync(device)
                cold_load_sec = time.perf_counter() - t0
                try:
                    for w_i in range(warmup):
                        deployment.score(pcms[w_i % len(pcms)])
                    _sync(device)
                    durations = []
                    fused = []
                    member_scores = []
                    for pcm in pcms:
                        _sync(device)
                        t_s = time.perf_counter()
                        score_val, m_scores = deployment.score(pcm)
                        _sync(device)
                        durations.append((time.perf_counter() - t_s) * 1000.0)
                        fused.append(score_val)
                        member_scores.append(m_scores)
                    reference = np.stack([baseline[name] for name in names], axis=1)
                    actual = np.stack(member_scores)
                    expected = _fuse_v16(cal, reference, quality=ref_quality)
                    delta = np.abs(actual - reference)
                    fused_delta = np.abs(np.asarray(fused) - expected)
                    tol = fp16_tolerance if device.type == "cuda" else FP32_TOLERANCE
                    parity = {
                        "max_abs_member_diff": {
                            name: {"logit": float(delta[:, i, 0].max()), "mil_logit": float(delta[:, i, 1].max())}
                            for i, name in enumerate(names)
                        },
                        "fused_max_abs_diff": float(fused_delta.max()),
                        "max_abs_tolerance": tol,
                        "deployed_min_dcf": float(min_dcf(labels, np.asarray(fused))[0]),
                        "deployed_eer": float(eer(labels, np.asarray(fused))[0]),
                        "passes": bool(max(float(delta.max()), float(fused_delta.max())) < tol),
                    }
                    batches[variant].append({
                        "run": run_idx + 1,
                        "n_clips": len(durations),
                        "cold_start_load_sec": cold_load_sec,
                        "p95_ms": float(np.percentile(durations, 95)),
                        "mean_ms": statistics.mean(durations),
                        **_memory_peaks(device),
                        "parity": parity,
                        "error_count": 0,
                    })
                finally:
                    del deployment

        summaries = {}
        for variant, results in batches.items():
            p95s = [r["p95_ms"] for r in results]
            peaks = {
                k: max(r[k] for r in results) if device.type == "cuda" else None
                for k in _memory_peaks(device)
            }
            passes_parity = all(r["parity"]["passes"] for r in results)
            summaries[variant] = {
                "p95_ms": max(p95s),
                "median_run_p95_ms": statistics.median(p95s),
                "mean_ms": statistics.mean(r["mean_ms"] for r in results),
                **peaks,
                "error_count": 0,
                "passes_score_parity": passes_parity,
                "passes_release_gate": bool(
                    device.type == "cuda"
                    and max(p95s) <= LATENCY_LIMIT_MS
                    and peaks["peak_allocated_gb_dec"] <= VRAM_LIMIT_GB
                    and passes_parity
                ),
                "runs": results,
            }

        report = {
            "version": 16,
            "status": "completed" if all(s["passes_score_parity"] for s in summaries.values()) else "parity_failed",
            "device": str(device),
            "manifest": str(manifest_p),
            "manifest_sha256": sha256_file(manifest_p),
            "calibrator_sha256": cal_sha,
            "checkpoint_sha256s": ck_hashes,
            "shared_parity": shared_check,
            "shared_xlsr_parity": shared_check if (shared_check and shared_check.get("kind") != "wavlm") else None,
            "shared_wavlm_parity": shared_check if (shared_check and shared_check.get("kind") == "wavlm") else None,
            "flac_decode_p95_ms": float(np.percentile(decode_ms, 95)),
            "variants": summaries,
            "release_gate_limits": {"p95_ms": LATENCY_LIMIT_MS, "peak_allocated_gb_dec": VRAM_LIMIT_GB},
        }
        write_json(out / "deploy_bench.json", report)
        run_summary = {
            "run_status": report["status"],
            "error_count": 0,
            "release_gates": {k: v["passes_release_gate"] for k, v in summaries.items()},
        }
        if run is not None:
            run.summary.update(run_summary)
        if report["status"] != "completed":
            raise ValueError("V16 deployment score parity failed")
    finally:
        if run is not None:
            finish_offline_run(run, run_summary)

    if run is not None:
        _complete(out, Path(run.dir).parent)
    else:
        write_json(out / "complete.json", {"status": "completed", "hashes": {"deploy_bench.json": sha256_file(out / "deploy_bench.json")}})
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    default_out = Path("/kaggle/working/production") if Path("/kaggle/working").is_dir() else V16_SCRATCH_ROOT / "deploy_bench"
    p.add_argument("--out-dir", default=str(default_out))
    p.add_argument("--variants", nargs="+", choices=V16_VARIANTS, default=[V16_VARIANTS[1]])
    p.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    p.add_argument("--input-root", default="/kaggle/input")
    p.add_argument("--calibrator-path", required=True)
    p.add_argument("--calibrator-sha256", required=True)
    p.add_argument("--expected-base-sha256", default=None)
    p.add_argument("--checkpoint", action="append", default=[], metavar="NAME=PATH")
    p.add_argument("--checkpoint-sha256", action="append", default=[], metavar="NAME=SHA256")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--clips-per-run", type=int, default=50)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--fp16-tolerance", type=float, default=0.10)
    p.add_argument("--disable-wandb", action="store_true")
    args = p.parse_args(argv)
    return run_v16_deploy_benchmark(
        manifest=args.manifest,
        out_dir=args.out_dir,
        variants=tuple(args.variants),
        device_name=args.device,
        input_root=args.input_root,
        calibrator_path=args.calibrator_path,
        calibrator_sha256=args.calibrator_sha256,
        expected_base_sha256=args.expected_base_sha256,
        checkpoint_paths=dict(v.split("=", 1) for v in args.checkpoint),
        checkpoint_sha256s=dict(v.split("=", 1) for v in args.checkpoint_sha256),
        warmup=args.warmup,
        clips_per_run=args.clips_per_run,
        runs=args.runs,
        fp16_tolerance=args.fp16_tolerance,
        disable_wandb=args.disable_wandb,
    )


if __name__ == "__main__":
    main()
