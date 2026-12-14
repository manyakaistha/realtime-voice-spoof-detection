"""Unit tests for V16 deploy_bench router support, duo_fp16 variant, and suffixed checkpoint names."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.v15.calibrate_v15 import QUALITY_FEATURES, apply_v15_calibrator, extract_quality_features, quality_supported
from src.v16.deploy_bench import (
    V16_VARIANTS,
    _V16Deployment,
    _fuse_v16,
    _quality_df_from_pcms,
    _read_v16_checkpoint,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _DummyMember(torch.nn.Module):
    def __init__(self, logit: float, mil_logit: float):
        super().__init__()
        self._l = float(logit)
        self._m = float(mil_logit)

    def forward(self, wave, mask):
        return {
            "logit": torch.tensor([self._l], device=wave.device, dtype=torch.float32),
            "mil_logit": torch.tensor([self._m], device=wave.device, dtype=torch.float32),
        }


def test_duo_variant_and_checkpoint_identity(tmp_path: Path):
    assert "duo_fp16" in V16_VARIANTS

    ckpt_path = tmp_path / "m.pt"
    torch.save(
        {
            "version": 16,
            "exp_id": "v16-w3-xlsr-nes2net-ft",
            "arch": "nes2net_x",
            "score_direction": "higher_is_spoof",
            "model_state_dict": {},
        },
        ckpt_path,
    )
    digest = _sha256_bytes(ckpt_path.read_bytes())

    # Exact match and suffixed epoch name pass
    _, d1 = _read_v16_checkpoint(ckpt_path, digest, "v16-w3-xlsr-nes2net-ft")
    _, d2 = _read_v16_checkpoint(ckpt_path, digest, "v16-w3-xlsr-nes2net-ft-ep1")
    assert d1 == digest and d2 == digest

    # Prefix collision without dash or unrelated exp_id must fail
    for bad_name in ("v16-w3-xlsr-nes2net-ft2", "other-model"):
        try:
            _read_v16_checkpoint(ckpt_path, digest, bad_name)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for mismatched checkpoint name {bad_name!r}")


def test_router_fusion_parity_with_v15_calibrator():
    cal_path = Path("<EXTERNAL_VOLUME> volume/v16/w3_calibration_r2/stage6_v16_calibrator_frozen.json")
    if cal_path.is_file():
        cal = json.loads(cal_path.read_text())
    else:
        # Synthetic router calibrator fallback if external volume unmounted
        cal = {
            "model_names": ["m1", "m2"],
            "feature_names": ["m1", "m2"],
            "score_direction": "higher_is_spoof",
            "means": [0.0, 0.0],
            "stds": [1.0, 1.0],
            "weights": [0.7, 0.5],
            "bias": -0.2,
            "mil_alpha": {"m1": 0.0, "m2": 0.15},
            "router": {
                "extractor_version": "v15-quality-1",
                "feature_names": list(QUALITY_FEATURES),
                "feature_means": [0.0] * len(QUALITY_FEATURES),
                "feature_stds": [1.0] * len(QUALITY_FEATURES),
                "classes": ["clean", "coded"],
                "coef": [[0.1] * len(QUALITY_FEATURES), [-0.1] * len(QUALITY_FEATURES)],
                "intercept": [0.2, -0.2],
                "groups": ["clean", "coded"],
                "confidence_threshold": 0.6,
                "shrinkage": 0.1,
                "min_samples": 20,
                "score_mean": 0.0,
                "score_std": 1.0,
                "fallback": {"scale": 1.0, "shift": 0.0},
                "maps": {
                    "clean": {"scale": 1.05, "shift": 0.02, "n": 100},
                    "coded": {"scale": 0.95, "shift": -0.05, "n": 100},
                },
            },
        }

    names = cal["model_names"]
    mil_alpha = cal.get("mil_alpha") or {}
    rng = np.random.default_rng(1337)
    pcm = torch.from_numpy(rng.normal(0.0, 0.1, size=32000).astype(np.float32))
    scores_np = rng.normal(0.0, 1.5, size=(1, len(names), 2)).astype(np.float64)

    q_df = _quality_df_from_pcms([pcm])
    fused = _fuse_v16(cal, scores_np, quality=q_df)

    blended = {}
    for i, n in enumerate(names):
        a = float(mil_alpha.get(n, 0.0))
        blended[n] = np.array([(1.0 - a) * scores_np[0, i, 0] + a * scores_np[0, i, 1]], dtype=np.float64)
    q_feats = extract_quality_features(pcm, sr=16000)
    q_feats["quality_supported"] = bool(quality_supported(q_feats))
    expected, _ = apply_v15_calibrator(cal, blended, pd.DataFrame([q_feats]))
    assert abs(float(fused[0]) - float(expected[0])) < 1e-12

    members = {n: _DummyMember(scores_np[0, i, 0], scores_np[0, i, 1]) for i, n in enumerate(names)}
    dep = _V16Deployment(members=members, shared=None, fusion=cal, device=torch.device("cpu"), short_policy="xfa")
    dep_score, _ = dep.score(pcm)
    diff = abs(float(dep_score) - float(expected[0]))
    assert diff < 1e-5, f"Expected float32-quantized parity < 1e-5, got diff={diff}"
