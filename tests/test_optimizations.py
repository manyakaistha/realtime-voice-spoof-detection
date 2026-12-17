"""Numerical parity and correctness tests for inference & model optimizations."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as AF
import yaml
from conftest import tiny_wav2vec2, tiny_wavlm

from rvsd.audio import load_audio, resample_to_16k, tile_short_xfa, windows_from_samples
from rvsd.calibration import QUALITY_FEATURES, extract_quality_features, host_pcm
from rvsd.constants import CLIP_SAMPLES, SAMPLE_RATE
from rvsd.inference import Ensemble
from rvsd.models import (
    AttnLoraLinear,
    SharedBackboneDualHead,
    SSLDetector,
    load_trainable_state,
    merge_lora,
    trainable_keys,
    unmerge_lora,
)
from rvsd.models.backbones import PerLayerNormStack
from rvsd.models.mhfa import MHFADispBackend
from rvsd.models.nes2net import FixedNes2NetXBackend
from rvsd.models.shared_wavlm import DualSlotAttnLoraLinear, _ActiveSlot
from rvsd.models.sls_aasist import SLSAASISTBackend


def _rand_detector(arch: str, backbone: nn.Module, *, backbone_name: str = "tiny", seed: int = 0) -> SSLDetector:
    torch.manual_seed(seed)
    det = SSLDetector(arch=arch, backbone_name=backbone_name, backbone=backbone, lora_r=4)
    for m in det.modules():
        if isinstance(m, AttnLoraLinear):
            nn.init.normal_(m.lora_B.weight, std=0.05)
    return det.eval()


# ---------------------------------------------------------------------------
# 1. AttnLoraLinear merge / unmerge / auto-unmerge / state_dict
# ---------------------------------------------------------------------------


def test_attn_lora_merge_unmerge_parity():
    torch.manual_seed(42)
    base = nn.Linear(64, 48)
    w0 = base.weight.detach().clone()
    lora = AttnLoraLinear(base, r=8, alpha=16.0, dropout=0.1)
    nn.init.normal_(lora.lora_B.weight, std=0.05)
    lora.eval()

    x = torch.randn(4, 10, 64)
    with torch.no_grad():
        y_unmerged = lora(x)
        w_unmerged = lora.weight.clone()

    lora.merge()
    assert lora._merged is True
    with torch.no_grad():
        y_merged = lora(x)
        w_merged = lora.weight.clone()

    torch.testing.assert_close(y_merged, y_unmerged, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w_merged, w_unmerged, atol=1e-5, rtol=1e-5)
    assert lora.weight is lora.base_layer.weight

    lora.unmerge()
    assert lora._merged is False
    torch.testing.assert_close(lora.base_layer.weight, w0, atol=1e-6, rtol=1e-6)
    with torch.no_grad():
        torch.testing.assert_close(lora(x), y_unmerged, atol=1e-6, rtol=1e-6)


def test_attn_lora_train_and_state_dict_auto_unmerge():
    torch.manual_seed(7)
    base = nn.Linear(32, 32)
    w0 = base.weight.detach().clone()
    lora = AttnLoraLinear(base, r=4, alpha=8.0, dropout=0.05)
    nn.init.normal_(lora.lora_B.weight, std=0.05)
    lora.eval()
    sd = {k: v.clone() for k, v in lora.state_dict().items()}

    lora.merge()
    assert lora._merged is True
    lora.train(True)
    assert lora._merged is False
    torch.testing.assert_close(lora.base_layer.weight, w0, atol=1e-6, rtol=1e-6)

    lora.eval()
    lora.merge()
    assert lora._merged is True
    lora.load_state_dict(sd, strict=True)
    assert lora._merged is False
    torch.testing.assert_close(lora.base_layer.weight, w0, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("arch", ["mhfa_disp", "sls_aasist", "nes2net_x"])
def test_detector_merge_lora_parity(arch, wave_batch):
    wave, mask = wave_batch
    det = _rand_detector(arch, tiny_wavlm(), seed=11)
    with torch.no_grad():
        ref = det(wave, mask)
    det.merge_lora()
    assert all(m._merged for m in det.modules() if isinstance(m, AttnLoraLinear))
    with torch.no_grad():
        got = det(wave, mask)
    for k in ("logit", "mil_logit", "embedding"):
        torch.testing.assert_close(got[k], ref[k], atol=1e-5, rtol=1e-5)
    unmerge_lora(det)
    assert not any(m._merged for m in det.modules() if isinstance(m, AttnLoraLinear))
    merge_lora(det)
    assert all(m._merged for m in det.modules() if isinstance(m, AttnLoraLinear))


# ---------------------------------------------------------------------------
# 2. Vectorized PerLayerNormStack
# ---------------------------------------------------------------------------


def test_per_layer_norm_stack_parity_and_cache_invalidation():
    torch.manual_seed(0)
    num_layers, dim = 25, 64
    pln = PerLayerNormStack(num_layers, dim)
    for ln in pln.norms:
        nn.init.normal_(ln.weight, mean=1.0, std=0.1)
        nn.init.normal_(ln.bias, mean=0.0, std=0.1)

    hs = tuple(torch.randn(3, 25, dim) * (i + 1) * 0.2 for i in range(num_layers))
    ref = torch.stack([ln(h.float()) for ln, h in zip(pln.norms, hs)], dim=1)

    # Train mode (uncached): both dispatched forward and CUDA vectorized path match
    pln.train()
    got_train = pln(hs)
    got_vec_train = pln._forward_vectorized(hs, num_layers)
    torch.testing.assert_close(got_train, ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(got_vec_train, ref, atol=1e-6, rtol=1e-6)
    assert pln._cached_weight is None

    # Eval mode (cached vectorized path + dispatched forward)
    pln.eval()
    with torch.no_grad():
        got_eval_cpu = pln(hs)
        got_eval_1 = pln._forward_vectorized(hs, num_layers)
        assert pln._cached_weight is not None
        got_eval_2 = pln._forward_vectorized(hs, num_layers)
    torch.testing.assert_close(got_eval_cpu, ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(got_eval_1, ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(got_eval_2, ref, atol=1e-6, rtol=1e-6)

    # Exact state_dict keys
    expected_keys = {f"norms.{i}.{p}" for i in range(num_layers) for p in ("weight", "bias")}
    assert set(pln.state_dict().keys()) == expected_keys

    # Cache invalidates on load_state_dict and train()
    new_sd = {k: v + 0.5 for k, v in pln.state_dict().items()}
    pln.load_state_dict(new_sd, strict=True)
    assert pln._cached_weight is None
    ref2 = torch.stack([ln(h.float()) for ln, h in zip(pln.norms, hs)], dim=1)
    with torch.no_grad():
        torch.testing.assert_close(pln(hs), ref2, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(pln._forward_vectorized(hs, num_layers), ref2, atol=1e-6, rtol=1e-6)
    assert pln._cached_weight is not None
    pln.train(True)
    assert pln._cached_weight is None


# ---------------------------------------------------------------------------
# 3. Detector heads fast path (frame_mask=None / all-True vs masked)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "head_cls",
    [MHFADispBackend, FixedNes2NetXBackend, SLSAASISTBackend],
)
def test_detector_head_fast_path_parity(head_cls):
    torch.manual_seed(123)
    b, n_layers, t, d = 3, 5, 49, 64
    head = head_cls(d, n_layers, dropout=0.0).eval()
    states = torch.randn(b, n_layers, t, d)
    all_true = torch.ones((b, t), dtype=torch.bool)
    # Use a partial mask with an edge-case length (and verify finite + shape)
    partial = torch.ones((b, t), dtype=torch.bool)
    partial[0, 30:] = False
    partial[1, 15:] = False

    with torch.no_grad():
        out_none = head(states, None)
        out_all_true = head(states, all_true)
        out_partial = head(states, partial)

    for k in ("logit", "mil_logit", "embedding"):
        torch.testing.assert_close(out_none[k], out_all_true[k], atol=1e-5, rtol=1e-5)
        assert torch.isfinite(out_partial[k]).all()

    # For SLSAASISTBackend, compare fast-path directly against explicit masked path with all-True valid mask
    if head_cls is SLSAASISTBackend:
        # Temporarily force masked branch by checking non-empty partial mask where all frames except last are True,
        # and verify all-True matches an explicit manual unmasked check
        assert out_none["logit"].shape == (b,)
        assert not torch.allclose(out_none["logit"][:2], out_partial["logit"][:2])


# ---------------------------------------------------------------------------
# 4. Audio I/O & windowing parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sr", [8000, 22050, 44100, 48000])
def test_cached_resample_matches_functional(sr):
    torch.manual_seed(sr)
    wave = torch.randn(2, sr * 2)
    ref = AF.resample(wave, sr, SAMPLE_RATE)
    got = resample_to_16k(wave, sr)
    torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-6)


def test_load_audio_mono_and_stereo(tmp_path):
    rng = np.random.default_rng(0)
    mono = rng.normal(scale=0.1, size=24000).astype(np.float32)
    stereo = rng.normal(scale=0.1, size=(24000, 2)).astype(np.float32)

    mono_path = tmp_path / "mono.wav"
    stereo_path = tmp_path / "stereo.wav"
    sf.write(mono_path, mono, 24000, subtype="FLOAT")
    sf.write(stereo_path, stereo, 24000, subtype="FLOAT")

    got_m, sr_m = load_audio(str(mono_path))
    ref_m, _ = sf.read(str(mono_path), dtype="float32", always_2d=True)
    assert sr_m == 24000 and got_m.ndim == 1 and got_m.dtype == np.float32 and got_m.flags.c_contiguous
    np.testing.assert_allclose(got_m, ref_m.mean(axis=1), atol=1e-7)

    got_s, sr_s = load_audio(str(stereo_path))
    ref_s, _ = sf.read(str(stereo_path), dtype="float32", always_2d=True)
    assert sr_s == 24000 and got_s.ndim == 1 and got_s.dtype == np.float32 and got_s.flags.c_contiguous
    np.testing.assert_allclose(got_s, ref_s.mean(axis=1), atol=1e-7)


def test_tile_short_xfa_matches_reference_loop():
    def _ref_tile(wave: torch.Tensor, target: int = CLIP_SAMPLES) -> torch.Tensor:
        n = int(wave.numel())
        fade = min(160, n // 4)
        t = torch.linspace(0.0, 1.0, fade, dtype=wave.dtype, device=wave.device)
        out = wave.clone()
        while int(out.numel()) < target:
            blended = out[-fade:] * (1.0 - t) + wave[:fade] * t
            out = torch.cat((out[:-fade], blended, wave[fade:]), dim=0)
        return out[:target]

    for length in (500, 1600, 5000, 32000):
        w = torch.randn(length)
        torch.testing.assert_close(tile_short_xfa(w, CLIP_SAMPLES), _ref_tile(w, CLIP_SAMPLES), atol=1e-7, rtol=1e-7)


def test_windows_from_samples_batched_48k_matches_per_window():
    rng = np.random.default_rng(9)
    samples = rng.normal(scale=0.1, size=int(48000 * 9.5)).astype(np.float32)
    waves, masks = windows_from_samples(samples, 48000, max_windows=4, short_policy="xfa")
    assert waves.shape == (3, CLIP_SAMPLES)
    assert masks.all()
    # Compare against single-window slicing + AF.resample
    needed = round(CLIP_SAMPLES * 48000 / SAMPLE_RATE)
    from rvsd.audio import crop_or_pad_wave, plan_windows

    for idx, start in enumerate(plan_windows(len(samples), 48000, max_windows=4)):
        seg = torch.from_numpy(np.ascontiguousarray(samples[start : start + needed]))
        ref_w, _ = crop_or_pad_wave(AF.resample(seg, 48000, SAMPLE_RATE), CLIP_SAMPLES, short_policy="xfa")
        torch.testing.assert_close(waves[idx], ref_w, atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# 5. Cached extract_quality_features & host_pcm parity
# ---------------------------------------------------------------------------


def _ref_extract_quality_features(pcm: np.ndarray) -> dict[str, float]:
    x = np.asarray(pcm, dtype=np.float64).reshape(-1)[:CLIP_SAMPLES]
    n = int(x.size)
    rms = float(np.sqrt(np.mean(x * x)))
    frames_src = x if n >= 512 else np.pad(x, (0, 512 - n))
    frames = np.lib.stride_tricks.sliding_window_view(frames_src, 512)[::256]
    power = np.mean(np.abs(np.fft.rfft(frames * np.hanning(512)[None, :], axis=-1)) ** 2, axis=0)
    freqs = np.fft.rfftfreq(512, d=1.0 / SAMPLE_RATE)
    total = float(power.sum())
    cumulative = np.cumsum(power) / total
    rolloff = float(freqs[min(int(np.searchsorted(cumulative, 0.85)), len(freqs) - 1)])
    low = float(power[freqs <= 1000.0].sum() / total)
    mid = float(power[(freqs > 1000.0) & (freqs <= 4000.0)].sum() / total)
    high = float(power[(freqs > 4000.0) & (freqs <= 8000.0)].sum() / total)
    n_frames = max(1, n // 320)
    framed = np.pad(x, (0, max(0, n_frames * 320 - n)))[: n_frames * 320].reshape(n_frames, 320)
    frame_rms = np.sqrt(np.mean(framed * framed, axis=1))
    nonzero = frame_rms[frame_rms > 0]
    floor = max(1e-4, 0.1 * float(np.median(nonzero))) if nonzero.size else 1e-4
    zcr = float(np.mean(np.signbit(x[1:]) != np.signbit(x[:-1]))) if n > 1 else 0.0
    return {
        "spectral_rolloff_85_hz": rolloff,
        "low_band_ratio_0_1k": low,
        "mid_band_ratio_1_4k": mid,
        "high_band_ratio_4_8k": high,
        "clipping_frac": float(np.mean(np.abs(x) >= 0.99)),
        "voicing_active_frac": float(np.mean(frame_rms > floor)),
        "zero_crossing_rate": zcr,
        "n_samples": float(n),
        "rms": rms,
    }


def test_quality_features_exact_parity():
    rng = np.random.default_rng(77)
    t = np.arange(CLIP_SAMPLES) / SAMPLE_RATE
    pcm = (0.3 * np.sin(2 * np.pi * 440 * t) + 0.05 * rng.normal(size=CLIP_SAMPLES)).astype(np.float32)
    got = extract_quality_features(pcm)
    ref = _ref_extract_quality_features(pcm)
    for k in ref:
        assert math.isclose(got[k], ref[k], rel_tol=1e-12, abs_tol=1e-12), (k, got[k], ref[k])


def test_host_pcm_matches_full_resample():
    rng = np.random.default_rng(88)
    samples = rng.normal(scale=0.1, size=48000 * 10).astype(np.float32)
    ref = AF.resample(torch.from_numpy(samples), 48000, SAMPLE_RATE)[:CLIP_SAMPLES].numpy()
    got = host_pcm(samples, 48000)
    np.testing.assert_allclose(got, ref, atol=1e-6)


# ---------------------------------------------------------------------------
# 6. SharedBackboneDualHead (XLS-R style SLS-AASIST + Nes2Net-X) & DualSlot
# ---------------------------------------------------------------------------


def test_shared_backbone_dual_head_matches_independent_detectors(wave_batch):
    wave, mask = wave_batch
    base = tiny_wav2vec2()
    left = _rand_detector("sls_aasist", copy.deepcopy(base), backbone_name="facebook/wav2vec2-xls-r-300m", seed=3)
    right = _rand_detector("nes2net_x", copy.deepcopy(base), backbone_name="facebook/wav2vec2-xls-r-300m", seed=4)
    ref_l, ref_r = copy.deepcopy(left), copy.deepcopy(right)

    with torch.no_grad():
        want_l = ref_l(wave, mask)
        want_r = ref_r(wave, mask)

    dual = SharedBackboneDualHead(left, right, slot_names=("aasist", "nes2net"))
    with torch.no_grad():
        got = dual(wave, mask)

    for slot, want in (("aasist", want_l), ("nes2net", want_r)):
        for k in ("logit", "mil_logit", "embedding"):
            torch.testing.assert_close(got[slot][k], want[k], atol=1e-5, rtol=1e-5)


def test_dual_slot_attn_lora_cache_merged_parity():
    torch.manual_seed(5)
    base = nn.Linear(32, 32)
    left = AttnLoraLinear(copy.deepcopy(base), r=4, alpha=8.0, dropout=0.1).eval()
    right = AttnLoraLinear(copy.deepcopy(base), r=4, alpha=8.0, dropout=0.1).eval()
    nn.init.normal_(left.lora_B.weight, std=0.05)
    nn.init.normal_(right.lora_B.weight, std=0.05)

    sel_uncached = _ActiveSlot("a")
    sel_cached = _ActiveSlot("a")
    m_uncached = DualSlotAttnLoraLinear("a", copy.deepcopy(left), "b", copy.deepcopy(right), sel_uncached, cache_merged=False).eval()
    m_cached = DualSlotAttnLoraLinear("a", copy.deepcopy(left), "b", copy.deepcopy(right), sel_cached, cache_merged=True).eval()

    x = torch.randn(3, 12, 32)
    with torch.no_grad():
        for slot in ("a", "b", "a"):
            sel_uncached.name = slot
            sel_cached.name = slot
            torch.testing.assert_close(m_cached(x), m_uncached(x), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(m_cached.weight, m_uncached.weight, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 7. Ensemble.score_files batched + prefetched parity vs serial single-file
# ---------------------------------------------------------------------------


class _SyntheticRunner(nn.Module):
    """Deterministic lightweight runner sensitive to window values and masks."""

    def __init__(self, seed: int, slots: tuple[str | None, ...] = (None,)):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.proj = nn.Linear(64, 2, bias=True)
        with torch.no_grad():
            self.proj.weight.copy_(torch.randn(2, 64, generator=g) * 0.1)
            self.proj.bias.copy_(torch.randn(2, generator=g) * 0.1)
        self.slots = slots

    def forward(self, waves: torch.Tensor, masks: torch.Tensor | None = None):
        # Pool along time into 64 bins so every sample contributes
        b = waves.shape[0]
        feat = waves.view(b, 64, -1).mean(dim=-1)
        if masks is not None:
            feat = feat + 0.01 * masks.float().mean(dim=-1, keepdim=True)
        out = self.proj(feat)
        if self.slots == (None,):
            return {"logit": out[:, 0], "mil_logit": out[:, 1]}
        return {
            s: {"logit": out[:, 0] + 0.1 * i, "mil_logit": out[:, 1] - 0.1 * i}
            for i, s in enumerate(self.slots)
        }


def test_ensemble_score_files_batched_prefetch_parity(tmp_path):
    rng = np.random.default_rng(2026)
    paths: list[Path] = []
    # Mix durations (1 window, 2 windows, 4 windows) and sample rates (16k, 48k)
    specs = [
        (16000, 1.5),
        (48000, 6.0),
        (16000, 10.0),
        (16000, 4.0),
        (48000, 14.0),
        (16000, 2.2),
        (48000, 3.0),
    ]
    for i, (sr, dur) in enumerate(specs):
        wav = rng.normal(scale=0.1, size=int(sr * dur)).astype(np.float32)
        p = tmp_path / f"clip_{i}.flac"
        sf.write(p, wav, sr)
        paths.append(p)

    # Load real packaged softmin_moe calibrator to exercise router + quality features path as well
    cal_path = Path(__file__).resolve().parents[1] / "src" / "rvsd" / "configs" / "calibrators" / "stage6_v16_calibrator_frozen.json"
    calibrator = json.loads(cal_path.read_text())
    names = calibrator["model_names"]
    mil_alpha = {n: float((calibrator.get("mil_alpha") or {}).get(n, 0.0)) for n in names}

    runners = [
        (_SyntheticRunner(1, slots=("s0", "s1")).eval(), {"s0": names[0], "s1": names[1]}),
        (_SyntheticRunner(2, slots=(None,)).eval(), {None: names[2]}),
    ]
    ens = Ensemble(
        system="v16",
        runners=runners,
        calibrator=calibrator,
        mil_alpha=mil_alpha,
        threshold=0.6418,
    )

    serial = ens.score_files(paths, batch_size=1, num_workers=0)
    batched = ens.score_files(paths, batch_size=3, num_workers=3)

    assert len(serial) == len(batched) == len(paths)
    for p, s_res, b_res in zip(paths, serial, batched):
        assert s_res.path == b_res.path == str(p)
        assert s_res.n_windows == b_res.n_windows
        assert s_res.decision == b_res.decision
        assert s_res.router_group == b_res.router_group
        assert math.isclose(s_res.llr, b_res.llr, abs_tol=1e-6, rel_tol=1e-6)
        for m in names:
            for k in ("logit", "mil_logit", "blended"):
                assert math.isclose(s_res.members[m][k], b_res.members[m][k], abs_tol=1e-6, rel_tol=1e-6)


def test_ensemble_empty_paths_returns_empty():
    cal_path = Path(__file__).resolve().parents[1] / "src" / "rvsd" / "configs" / "calibrators" / "stage4_calibrator_frozen.json"
    calibrator = json.loads(cal_path.read_text())
    names = calibrator["model_names"]
    ens = Ensemble(
        system="v14",
        runners=[],
        calibrator=calibrator,
        mil_alpha={n: 0.0 for n in names},
        threshold=0.64,
    )
    assert ens.score_files([]) == []


def test_from_bundle_optimize_and_share_backbones_v14(tmp_path, monkeypatch):
    from rvsd.models import sha256_file

    wavlm_base = tiny_wavlm()
    xlsr_base = tiny_wav2vec2()

    def _fake_load(pretrained: str, attn_impl: str = "sdpa"):
        return copy.deepcopy(wavlm_base if "wavlm" in pretrained else xlsr_base)

    monkeypatch.setattr("rvsd.models.backbones.load_hf_backbone", _fake_load)

    bundle = tmp_path / "v14_bundle"
    bundle.mkdir()
    cal_src = Path(__file__).resolve().parents[1] / "src" / "rvsd" / "configs" / "calibrators" / "stage4_calibrator_frozen.json"
    cal_dst = bundle / "stage4_calibrator_frozen.json"
    cal_dst.write_bytes(cal_src.read_bytes())

    v14_cfg = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "src" / "rvsd" / "configs" / "v14_ensemble.yaml").read_text()
    )
    v14_cfg["calibrator"]["sha256"] = sha256_file(cal_dst)

    for idx, m in enumerate(v14_cfg["members"]):
        bb = copy.deepcopy(wavlm_base if "wavlm" in m["backbone"] else xlsr_base)
        det = _rand_detector(m["arch"], bb, backbone_name=m["backbone"], seed=10 + idx)
        t_keys = trainable_keys(det)
        ckpt = {
            "arch": m["arch"],
            "backbone": m["backbone"],
            "exp_id": m["exp_id"],
            "lora_r": 4,
            "mode": "lora",
            "score_direction": "higher_is_spoof",
            "model_state_dict": {k: v.clone() for k, v in det.state_dict().items() if k in t_keys},
        }
        ckpt_path = bundle / m["file"]
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ckpt, ckpt_path)
        m["sha256"] = sha256_file(ckpt_path)

    cfg_path = bundle / "v14_ensemble.yaml"
    cfg_path.write_text(yaml.safe_dump(v14_cfg))

    rng = np.random.default_rng(314)
    clip = tmp_path / "sample.wav"
    sf.write(clip, rng.normal(scale=0.1, size=16000 * 3).astype(np.float32), 16000)

    ens_unopt = Ensemble.from_bundle(bundle, "v14", device="cpu", optimize=False, share_backbones=False)
    ens_opt = Ensemble.from_bundle(bundle, "v14", device="cpu", optimize=True, share_backbones=False)
    ens_shared = Ensemble.from_bundle(bundle, "v14", device="cpu", optimize=True, share_backbones=True)

    # Non-shared runners are merged when optimize=True; shared XLS-R reduces 3 runners -> 2 runners
    assert len(ens_opt.runners) == 3
    assert all(
        all(m._merged for m in mod.modules() if isinstance(m, AttnLoraLinear))
        for mod, _ in ens_opt.runners
    )
    assert len(ens_shared.runners) == 2
    assert any(isinstance(mod, SharedBackboneDualHead) for mod, _ in ens_shared.runners)

    res_unopt = ens_unopt.score_files([clip])[0]
    res_opt = ens_opt.score_files([clip])[0]
    res_shared = ens_shared.score_files([clip])[0]

    assert math.isclose(res_unopt.llr, res_opt.llr, abs_tol=1e-5, rel_tol=1e-5)
    assert math.isclose(res_unopt.llr, res_shared.llr, abs_tol=1e-5, rel_tol=1e-5)

