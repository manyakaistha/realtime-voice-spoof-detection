"""Load a frozen ensemble bundle and score audio files end to end.

A bundle directory holds the checkpoints (LoRA + head weights only) and, optionally, the calibrator JSON
and a candidate-lock JSON. Which members make up a system, their backbones, readout weights and expected
SHA-256 digests come from ``rvsd/configs/<system>_ensemble.yaml``. Every checkpoint, the calibrator and (when
present) the lock file are hash-checked before any weight is used.
"""
from __future__ import annotations

import json
from collections import deque
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml

from ..audio.io import load_audio
from ..audio.windowing import plan_windows, windows_from_samples
from ..calibration.quality_features import extract_quality_features, feature_matrix, host_pcm
from ..calibration.ridge import apply_ridge_calibrator, blend_model_scores
from ..calibration.softmin_moe import apply_softmin_moe
from ..constants import DCF_LLR_THRESHOLD, EVAL_MAX_WINDOWS
from ..models.backbones import SSLDetector, resolve_backbone_name
from ..models.checkpoint import build_from_checkpoint, read_checkpoint, sha256_file
from ..models.shared_wavlm import SharedBackboneDualHead, SharedWavLMDualHead

SYSTEMS = ("v14", "v16")


def default_config_path(system: str) -> Path:
    """The ensemble YAML shipped inside the package (``rvsd/configs``)."""
    return Path(__file__).resolve().parents[1] / "configs" / f"{system}_ensemble.yaml"


def pick_device(name: str = "auto") -> torch.device:
    """``auto`` is CUDA when available, else CPU.

    MPS is opt-in only: the SLS-AASIST head uses ``adaptive_avg_pool2d`` with input sizes that are not
    divisible by the output size, which the MPS backend does not implement.
    """
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def configure_torch_backends(device: torch.device) -> None:
    """Enable TF32 and cuDNN autotuning for fixed-window inference on CUDA."""
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")


@dataclass
class FileScore:
    path: str
    llr: float
    decision: str
    threshold: float
    n_windows: int
    members: dict[str, dict[str, float]] = field(default_factory=dict)
    router_group: str | None = None

    def to_dict(self) -> dict:
        return {
            "path": self.path, "llr": self.llr, "decision": self.decision, "threshold": self.threshold,
            "n_windows": self.n_windows, "members": self.members, "router_group": self.router_group,
        }


def _find(bundle: Path, rel: str) -> Path:
    for cand in (bundle / rel, bundle / Path(rel).name):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"{rel} not found in bundle {bundle}")


def _resolve_calibrator(bundle: Path, config_path: Path, rel: str, system: str) -> Path:
    shipped = default_config_path(system).parent
    for cand in (bundle / rel, config_path.parent / "calibrators" / rel, config_path.parent / rel,
                 shipped / "calibrators" / rel):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Calibrator {rel} found neither in {bundle} nor next to {config_path}")


class Ensemble:
    """A frozen multi-member detector plus its calibrator.

    Build with :meth:`from_bundle`. ``score_files`` decodes, windows, runs every member on every window,
    averages ``logit`` and ``mil_logit`` over windows, blends them with the member's ``mil_alpha`` and
    applies the calibrator once to the per-file member scores.
    """

    def __init__(
        self,
        *,
        system: str,
        runners: list[tuple[torch.nn.Module, dict[str, str | None]]],
        calibrator: dict,
        mil_alpha: dict[str, float],
        threshold: float,
        short_policy: str = "xfa",
        max_windows: int = EVAL_MAX_WINDOWS,
        device: torch.device | None = None,
    ) -> None:
        self.system = system
        self.runners = runners
        self.calibrator = calibrator
        self.mil_alpha = mil_alpha
        self.threshold = float(threshold)
        self.short_policy = short_policy
        self.max_windows = int(max_windows)
        self.device = device or torch.device("cpu")
        self.member_names = list(calibrator["model_names"])
        self.use_router = bool((calibrator.get("router") or {}).get("router_type") == "softmin_moe")

    @classmethod
    def from_bundle(
        cls,
        bundle: str | Path,
        system: str,
        *,
        device: str = "auto",
        config: str | Path | None = None,
        verify: bool = True,
        optimize: bool = True,
        share_backbones: bool = False,
    ) -> Ensemble:
        if system not in SYSTEMS:
            raise ValueError(f"system must be one of {SYSTEMS}")
        bundle = Path(bundle)
        cfg_path = Path(config) if config else (
            bundle / f"{system}_ensemble.yaml" if (bundle / f"{system}_ensemble.yaml").is_file() else default_config_path(system)
        )
        cfg = yaml.safe_load(cfg_path.read_text())
        if cfg["system"] != system:
            raise ValueError(f"{cfg_path} describes system {cfg['system']!r}, not {system!r}")

        cal_path = _resolve_calibrator(bundle, cfg_path, cfg["calibrator"]["file"], system)
        if verify and sha256_file(cal_path) != cfg["calibrator"]["sha256"]:
            raise RuntimeError(f"Calibrator SHA-256 mismatch for {cal_path}")
        calibrator = json.loads(cal_path.read_text())

        lock = None
        lock_rel = cfg.get("lock_file")
        if lock_rel and (bundle / lock_rel).is_file():
            lock = json.loads((bundle / lock_rel).read_text())
            if verify and lock["calibrator"]["sha256"] != sha256_file(cal_path):
                raise RuntimeError("Calibrator SHA-256 disagrees with the candidate lock")

        members = {m["exp_id"]: m for m in cfg["members"]}
        if set(members) != set(calibrator["model_names"]):
            raise ValueError("Config members differ from the calibrator's model_names")
        mil_alpha = {n: float(m["mil_alpha"]) for n, m in members.items()}
        if any(abs(mil_alpha[n] - float((calibrator.get("mil_alpha") or {}).get(n, 0.0))) > 1e-12 for n in members):
            raise ValueError("Config mil_alpha disagrees with the calibrator")

        saved = {}
        for name, m in members.items():
            path = _find(bundle, m["file"])
            if verify:
                digest = sha256_file(path)
                expected = [m["sha256"]] + ([lock["members"][name]["sha256"]] if lock and name in lock["members"] else [])
                if any(digest != e for e in expected):
                    raise RuntimeError(f"Checkpoint SHA-256 mismatch for {name}: {digest}")
            rec = read_checkpoint(path)
            if rec.get("exp_id") not in (None, name):
                raise ValueError(f"{path}: exp_id {rec.get('exp_id')!r} != {name!r}")
            if rec["arch"] != m["arch"] or rec["backbone"] != m["backbone"]:
                raise ValueError(f"{name}: checkpoint arch/backbone differ from the config")
            saved[name] = rec

        dev = pick_device(device)
        if optimize:
            configure_torch_backends(dev)
        runners: list[tuple[torch.nn.Module, dict[str, str | None]]] = []
        pair = (cfg.get("shared_wavlm") or {}).get("members")
        if pair:
            order = [n for n in calibrator["model_names"] if n in pair]
            left, right = (build_from_checkpoint(saved[n]) for n in order)
            base = (cfg["shared_wavlm"].get("base_sha256") if verify else None)
            dual = SharedWavLMDualHead(left, right, expected_base_sha256=base).to(dev).eval()
            runners.append((dual, dict(zip(dual.slot_names, order))))
        shared = set(pair or [])
        remaining = [name for name in calibrator["model_names"] if name not in shared]
        if share_backbones and len(remaining) > 1:
            by_backbone: dict[str, list[str]] = {}
            for name in remaining:
                bb = resolve_backbone_name(members[name]["backbone"])
                by_backbone.setdefault(bb, []).append(name)
            for group in by_backbone.values():
                while len(group) >= 2:
                    n0, n1 = group.pop(0), group.pop(0)
                    left, right = build_from_checkpoint(saved[n0]), build_from_checkpoint(saved[n1])
                    dual = SharedBackboneDualHead(left, right, slot_names=(n0, n1)).to(dev).eval()
                    runners.append((dual, {n0: n0, n1: n1}))
                for name in group:
                    det = build_from_checkpoint(saved[name]).to(dev).eval()
                    if optimize and isinstance(det, SSLDetector):
                        det.merge_lora()
                    runners.append((det, {None: name}))
        else:
            for name in remaining:
                det = build_from_checkpoint(saved[name]).to(dev).eval()
                if optimize and isinstance(det, SSLDetector):
                    det.merge_lora()
                runners.append((det, {None: name}))
        threshold = float(cfg.get("threshold", calibrator.get("optimal_threshold", DCF_LLR_THRESHOLD)))
        return cls(
            system=system, runners=runners, calibrator=calibrator, mil_alpha=mil_alpha, threshold=threshold,
            short_policy=cfg.get("short_policy", "xfa"), max_windows=int(cfg.get("max_windows", EVAL_MAX_WINDOWS)),
            device=dev,
        )

    @torch.inference_mode()
    def window_scores(self, waves: torch.Tensor, masks: torch.Tensor | None = None) -> dict[str, np.ndarray]:
        """Per-member ``[W, 2]`` array of (logit, mil_logit) for a stack of windows."""
        if masks is not None and masks.device.type == "cpu" and bool(masks.all()):
            masks = None
        non_blocking = self.device.type == "cuda"
        if waves.device != self.device:
            if non_blocking and waves.device.type == "cpu" and not waves.is_pinned():
                waves = waves.pin_memory()
            waves = waves.to(self.device, non_blocking=non_blocking)
        if masks is not None and masks.device != self.device:
            if non_blocking and masks.device.type == "cpu" and not masks.is_pinned():
                masks = masks.pin_memory()
            masks = masks.to(self.device, non_blocking=non_blocking)
        out: dict[str, np.ndarray] = {}
        with torch.autocast("cuda", enabled=self.device.type == "cuda"):
            for module, slots in self.runners:
                res = module(waves, masks)
                for slot, name in slots.items():
                    r = res if slot is None else res[slot]
                    out[name] = torch.stack((r["logit"], r["mil_logit"]), dim=-1).float().cpu().numpy().astype(np.float64)
        return out

    def score_samples(self, samples: np.ndarray, sample_rate: int) -> dict:
        """Member scores, calibrator inputs and diagnostics for one decoded mono file at its native rate."""
        waves, masks = windows_from_samples(
            samples, sample_rate, max_windows=self.max_windows, short_policy=self.short_policy
        )
        per_window = self.window_scores(waves, masks)
        blended, members = {}, {}
        for name in self.member_names:
            logit, mil = per_window[name][:, 0].mean(), per_window[name][:, 1].mean()
            blended[name] = float(blend_model_scores(logit, mil, self.mil_alpha[name]))
            members[name] = {"logit": float(logit), "mil_logit": float(mil), "blended": blended[name]}
        return {"blended": blended, "members": members, "n_windows": int(waves.shape[0]),
                "pcm_features": extract_quality_features(host_pcm(samples, sample_rate)) if self.use_router else None}

    def calibrate(self, scored: Sequence[dict]) -> tuple[np.ndarray, list[str | None]]:
        member_scores = {n: np.array([s["blended"][n] for s in scored]) for n in self.member_names}
        if self.use_router:
            feats, supported = feature_matrix([s["pcm_features"] for s in scored])
            llr, info = apply_softmin_moe(self.calibrator, member_scores, feats, supported)
            return llr, [g or None for g in info["router_group"].tolist()]
        return apply_ridge_calibrator(self.calibrator, member_scores), [None] * len(scored)

    def _prepare_file(self, path: str | Path) -> tuple[torch.Tensor, torch.Tensor, dict[str, float] | None]:
        samples, sr = load_audio(str(path))
        if samples.size == 0:
            raise ValueError(f"{path}: empty audio")
        waves, masks = windows_from_samples(
            samples, sr, max_windows=self.max_windows, short_policy=self.short_policy
        )
        pcm_features = extract_quality_features(host_pcm(samples, sr)) if self.use_router else None
        return waves, masks, pcm_features

    def score_files(
        self,
        paths: Sequence[str | Path],
        *,
        batch_size: int = 16,
        num_workers: int | None = None,
    ) -> list[FileScore]:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        n_files = len(paths)
        if n_files == 0:
            return []
        workers = (min(4, n_files) if n_files > 1 else 0) if num_workers is None else int(num_workers)
        if workers < 0:
            raise ValueError("num_workers must be >= 0")

        file_n_windows = [0] * n_files
        file_qfeats: list[dict[str, float] | None] = [None] * n_files
        logit_sums = [{n: 0.0 for n in self.member_names} for _ in range(n_files)]
        mil_sums = [{n: 0.0 for n in self.member_names} for _ in range(n_files)]

        pending_waves: list[torch.Tensor] = []
        pending_masks: list[torch.Tensor] = []
        pending_slices: list[tuple[int, int, int]] = []
        pending_count = 0

        def _flush() -> None:
            nonlocal pending_waves, pending_masks, pending_slices, pending_count
            if pending_count == 0:
                return
            batch_waves = pending_waves[0] if len(pending_waves) == 1 else torch.cat(pending_waves, dim=0)
            if all(bool(m.all()) for m in pending_masks):
                batch_masks = None
            else:
                batch_masks = pending_masks[0] if len(pending_masks) == 1 else torch.cat(pending_masks, dim=0)
            scores = self.window_scores(batch_waves, batch_masks)
            for f_idx, r_start, r_end in pending_slices:
                for name in self.member_names:
                    arr = scores[name][r_start:r_end]
                    logit_sums[f_idx][name] += float(arr[:, 0].sum())
                    mil_sums[f_idx][name] += float(arr[:, 1].sum())
            pending_waves = []
            pending_masks = []
            pending_slices = []
            pending_count = 0

        def _enqueue(f_idx: int, waves: torch.Tensor, masks: torch.Tensor, qfeat: dict[str, float] | None) -> None:
            nonlocal pending_count
            w_total = int(waves.shape[0])
            file_n_windows[f_idx] = w_total
            file_qfeats[f_idx] = qfeat
            offset = 0
            while offset < w_total:
                space = batch_size - pending_count
                take = min(space, w_total - offset)
                pending_waves.append(waves[offset : offset + take])
                pending_masks.append(masks[offset : offset + take])
                pending_slices.append((f_idx, pending_count, pending_count + take))
                pending_count += take
                offset += take
                if pending_count >= batch_size:
                    _flush()

        def _iter_prepared():
            if workers == 0:
                for p in paths:
                    yield self._prepare_file(p)
                return
            prefetch = max(workers * 2, 8)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures: deque[Future] = deque()
                path_iter = iter(paths)
                for _ in range(min(prefetch, n_files)):
                    futures.append(pool.submit(self._prepare_file, next(path_iter)))
                while futures:
                    fut = futures.popleft()
                    for p in path_iter:
                        futures.append(pool.submit(self._prepare_file, p))
                        break
                    yield fut.result()

        with torch.inference_mode():
            for f_idx, (waves, masks, qfeat) in enumerate(_iter_prepared()):
                _enqueue(f_idx, waves, masks, qfeat)
            _flush()

        scored: list[dict] = []
        for f_idx in range(n_files):
            nw = file_n_windows[f_idx]
            blended, members = {}, {}
            for name in self.member_names:
                logit = logit_sums[f_idx][name] / nw
                mil = mil_sums[f_idx][name] / nw
                blended[name] = float(blend_model_scores(logit, mil, self.mil_alpha[name]))
                members[name] = {"logit": float(logit), "mil_logit": float(mil), "blended": blended[name]}
            scored.append({"blended": blended, "members": members, "n_windows": nw, "pcm_features": file_qfeats[f_idx]})

        llr, groups = self.calibrate(scored)
        return [
            FileScore(
                path=str(p), llr=float(v), decision="spoof" if v >= self.threshold else "bona fide",
                threshold=self.threshold, n_windows=s["n_windows"], members=s["members"], router_group=g,
            )
            for p, s, v, g in zip(paths, scored, llr, groups)
        ]

    def plan(self, path: str | Path) -> list[int]:
        import soundfile as sf

        info = sf.info(str(path))
        return plan_windows(info.frames, info.samplerate, self.max_windows)
