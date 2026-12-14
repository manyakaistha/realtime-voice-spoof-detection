"""Unit tests for V16 deploy_bench router support, duo_fp16 variant, and suffixed checkpoint names."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scipy.special import logsumexp

from src.v14.audio_ops import normalize_wave_fp32
from src.v14.lora_fix import AttnLoraLinear
from src.v15.calibrate_v15 import (
    QUALITY_FEATURES,
    apply_v15_calibrator,
    extract_quality_features,
    quality_supported,
)
from src.v15.deploy_bench import WAVLM_BACKBONE
from src.v15.eval_confirm import load_calibrator, resolve_audio_index
from src.v16.calibrate_v16 import fit_softmin_moe_calibrator
from src.v16.deploy_bench import (
    SHARED_VARIANTS,
    V16_VARIANTS,
    SharedWavLMDualHead,
    _V16Deployment,
    _fuse_v16,
    _load_v16_fusion,
    _quality_df_from_pcms,
    _read_v16_checkpoint,
    resolve_wavlm_slots,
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


def test_softmin_moe_calibrator_roundtrip_monotonicity_and_fallback(tmp_path: Path):
    rng = np.random.default_rng(42)
    n = 240
    members = ["m_wav0", "m_wav1", "m_aas"]
    y = (np.arange(n) >= n // 2).astype(np.int64)
    x = rng.normal(0.0, 1.0, size=(n, 3)) + (2.5 * y[:, None] - 1.2)
    feats = rng.normal(0.0, 1.0, size=(n, len(QUALITY_FEATURES)))
    supp = np.ones(n, dtype=bool)
    groups = np.where(np.arange(n) % 2 == 0, "clean", "neural")
    feats[groups == "neural", 0] += 1.5

    art = fit_softmin_moe_calibrator(
        x, y, feats, supp, groups,
        members=members,
        mil_alpha_map={"m_wav0": 0.0, "m_wav1": 0.0, "m_aas": 0.15},
        dev_split_sha="deadbeef" * 8,
        deploy_variant="shared_wavlm_trio_fp16",
        moe_lam=0.02,
        beta=1.5,
    )
    cal_path = tmp_path / "cal.json"
    cal_path.write_text(json.dumps(art))
    cal_sha = _sha256_bytes(cal_path.read_bytes())

    loaded_a, dig_a = _load_v16_fusion(cal_path, cal_sha)
    lock_mock = {"members": {m: {"sha256": "a" * 64} for m in members}, "calibrator": {"sha256": cal_sha}, "router": True}
    loaded_b, dig_b = load_calibrator(cal_path, cal_sha, lock=lock_mock)
    assert dig_a == dig_b == cal_sha

    q_df = pd.DataFrame(feats[:8], columns=list(QUALITY_FEATURES))
    q_df["quality_supported"] = [True, True, False, True, True, True, True, True]
    blended = {m: x[:8, i] for i, m in enumerate(members)}
    out, info = apply_v15_calibrator(loaded_b, blended, q_df)
    assert out.shape == (8,) and np.isfinite(out).all()
    # Unsupported row must fall back to global_llr
    assert not bool(info["router_applied"][2])
    assert abs(float(out[2]) - float(info["global_llr"][2])) < 1e-12

    # Verify exact direct mathematical formula & strict monotonicity
    z = (x[:8] - np.asarray(loaded_a["means"])) / np.asarray(loaded_a["stds"])
    beta = float(loaded_a["router"]["softmin_beta"])
    smin = -logsumexp(-beta * z, axis=1, keepdims=True) / beta
    phi = np.hstack([z, smin])
    expected_global = phi @ np.asarray(loaded_a["router"]["global_weights"]) + float(loaded_a["router"]["global_bias"])
    assert np.allclose(info["global_llr"], expected_global, atol=1e-12)

    eps = 0.25
    blended_up = {m: x[:8, i] + eps for i, m in enumerate(members)}
    out_up, _ = apply_v15_calibrator(loaded_b, blended_up, q_df)
    assert (out_up > out).all(), "softmin_moe output must be strictly monotone wrt member scores"

    # End-to-end _V16Deployment.score parity check with real PCM quality extraction
    pcm = torch.from_numpy(rng.normal(0.0, 0.1, size=32000).astype(np.float32))
    raw_scores = np.stack([np.column_stack([x[0], x[0]])])
    dep = _V16Deployment(
        members={m: _DummyMember(x[0, i], x[0, i]) for i, m in enumerate(members)},
        shared=None,
        fusion=loaded_a,
        device=torch.device("cpu"),
        short_policy="xfa",
    )
    dep_score, _ = dep.score(pcm)
    direct = _fuse_v16(loaded_a, raw_scores, quality=_quality_df_from_pcms([pcm]))[0]
    assert abs(float(dep_score) - float(direct)) < 1e-5


class _TinyConfig:
    def __init__(self, d=16):
        self.d = d

    def to_dict(self):
        return {"d": self.d}


class _TinyBackbone(torch.nn.Module):
    def __init__(self, proj_weight: torch.Tensor, a1: torch.Tensor, b1: torch.Tensor):
        super().__init__()
        self.config = _TinyConfig(proj_weight.shape[0])
        base = torch.nn.Linear(proj_weight.shape[1], proj_weight.shape[0], bias=False)
        with torch.no_grad():
            base.weight.copy_(proj_weight)
        lora = AttnLoraLinear(base, r=a1.shape[0], alpha=4.0, dropout=0.0)
        with torch.no_grad():
            lora.lora_A.weight.copy_(a1)
            lora.lora_B.weight.copy_(b1)
        self.encoder = torch.nn.ModuleDict({"layer0": lora})

    def forward(self, wave, **kwargs):
        frames = wave.reshape(wave.shape[0], -1, 16)
        h_fwd = self.encoder["layer0"](frames)
        # Also exercise WavLMAttention's direct .weight property read
        h_w = torch.nn.functional.linear(frames, self.encoder["layer0"].weight)
        h = 0.5 * (h_fwd + h_w)
        return type("Out", (), {"hidden_states": (frames, h)})()


class _TinySSL(torch.nn.Module):
    def __init__(self, backbone, norm_scale: float):
        super().__init__()
        self.backbone = backbone
        self.per_layer_ln = torch.nn.Linear(16, 16, bias=True)
        with torch.no_grad():
            self.per_layer_ln.weight.copy_(torch.eye(16) * norm_scale)
            self.per_layer_ln.bias.zero_()

    def downsample_mask(self, wave_mask, target_frames):
        return None if wave_mask is None else torch.ones((wave_mask.shape[0], target_frames), dtype=torch.bool, device=wave_mask.device)


class _TinyWavLMDetector(torch.nn.Module):
    def __init__(self, proj_weight, a_w, b_w, norm_scale: float, head_scale: float):
        super().__init__()
        self.arch = "mhfa_disp"
        self.mode = "lora"
        self.backbone_name = WAVLM_BACKBONE
        self.ssl = _TinySSL(_TinyBackbone(proj_weight, a_w, b_w), norm_scale)
        self.head_proj = torch.nn.Linear(16, 2)
        with torch.no_grad():
            self.head_proj.weight.fill_(head_scale)
            self.head_proj.bias.zero_()

        class _Head(torch.nn.Module):
            def __init__(self, proj):
                super().__init__()
                self.proj = proj

            def forward(self, states, mask=None):
                pooled = states.mean(dim=1) if states.ndim == 3 else states[-1].mean(dim=1)
                logits = self.proj(pooled)
                return {"logit": logits[:, 0], "mil_logit": logits[:, 1]}

        # Match PerLayerLayerNorm returning tuple/stacked tensor: make per_layer_ln handle tuple
        class _Norm(torch.nn.Module):
            def __init__(self, lin):
                super().__init__()
                self.lin = lin

            def forward(self, hidden_states):
                return self.lin(hidden_states[-1])

        self.ssl.per_layer_ln = _Norm(self.ssl.per_layer_ln)
        self.head = _Head(self.head_proj)

    def forward(self, wave, wave_mask=None):
        normed = normalize_wave_fp32(wave, wave_mask)
        h = self.ssl.backbone(normed, output_hidden_states=True).hidden_states
        st = self.ssl.per_layer_ln(h)
        return self.head(st, None)


def test_shared_wavlm_dual_head_exact_fp32_parity():
    assert "shared_wavlm_trio_fp16" in V16_VARIANTS
    assert "shared_wavlm_trio_fp16" in SHARED_VARIANTS

    records = {
        "w0": {"arch": "mhfa_disp"},
        "w1": {"arch": "mhfa_disp"},
        "a0": {"arch": "sls_aasist"},
    }
    assert resolve_wavlm_slots(records, ["w0", "w1", "a0"]) == {"wavlm_0": "w0", "wavlm_1": "w1"}

    torch.manual_seed(7)
    base_w = torch.randn(16, 16)
    d0 = _TinyWavLMDetector(base_w, torch.randn(2, 16), torch.randn(16, 2), norm_scale=1.1, head_scale=0.3).eval()
    d1 = _TinyWavLMDetector(base_w, torch.randn(2, 16), torch.randn(16, 2), norm_scale=0.8, head_scale=-0.2).eval()

    waves = torch.randn(4, 160)
    mask = torch.ones(4, 160, dtype=torch.bool)
    with torch.inference_mode():
        ref0 = d0(waves, mask)
        ref1 = d1(waves, mask)

    dual = SharedWavLMDualHead(d0, d1).eval()
    with torch.inference_mode():
        out = dual(waves, mask)
    diff0 = float((out["wavlm_0"]["logit"] - ref0["logit"]).abs().max())
    diff1 = float((out["wavlm_1"]["logit"] - ref1["logit"]).abs().max())
    assert diff0 < 1e-6 and diff1 < 1e-6, f"FP32 parity diff exceeded: {diff0}, {diff1}"


def test_resolve_audio_index_relative_shard_path(tmp_path: Path):
    shard = tmp_path / "panel_shard_000.tar.bin"
    shard.write_bytes(b"\x00" * 1024)
    digest = _sha256_bytes(shard.read_bytes())
    (tmp_path / "complete.json").write_text(json.dumps({"hashes": {shard.name: digest}}))
    idx_path = tmp_path / "idx.parquet"
    pd.DataFrame({
        "utt_id": ["u1"],
        "shard_path": [shard.name],
        "byte_offset": [0],
        "byte_length": [512],
        "num_frames": [16000],
        "sample_rate": [16000],
    }).to_parquet(idx_path, index=False)
    frame = pd.DataFrame({"utt_id": ["u1"]})
    out = resolve_audio_index(frame, idx_path)
    resolved_out = Path(out["shard_path"].iloc[0])
    assert resolved_out.is_absolute() and resolved_out.is_file()
    assert resolved_out.resolve() == shard.resolve()
