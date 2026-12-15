"""Seven label-free signal-quality features ("v15-quality-1") used to route the mixture-of-experts calibrator.

They are computed from the first 4 s of the decoded 16 kHz mono file, before any tiling or padding, so the
router sees the real spectral envelope of the input rather than the repeated extension used for short clips.
"""
from __future__ import annotations

import math

import numpy as np

from ..audio.io import resample_to_16k
from ..constants import CLIP_SAMPLES, SAMPLE_RATE

EXTRACTOR_VERSION = "v15-quality-1"
QUALITY_FEATURES = (
    "spectral_rolloff_85_hz",
    "low_band_ratio_0_1k",
    "mid_band_ratio_1_4k",
    "high_band_ratio_4_8k",
    "clipping_frac",
    "voicing_active_frac",
    "zero_crossing_rate",
)
MIN_SAMPLES = SAMPLE_RATE // 2  # shorter host audio is "unsupported" and falls back to the global map
_FFT_SIZE, _FFT_HOP, _RMS_FRAME = 512, 256, 320


def host_pcm(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """First 64000 samples of the file at 16 kHz (resampled from the native rate), without padding."""
    import torch

    wave = resample_to_16k(torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32)), sample_rate)
    return wave[:CLIP_SAMPLES].numpy().astype(np.float32, copy=False)


def extract_quality_features(pcm: np.ndarray, sr: int = SAMPLE_RATE) -> dict[str, float]:
    """Features of ``pcm[:64000]`` plus the bookkeeping keys ``n_samples`` and ``rms``."""
    if int(sr) != SAMPLE_RATE:
        raise ValueError(f"Quality features expect {SAMPLE_RATE} Hz PCM, got {sr}")
    x = np.asarray(pcm, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=0 if x.shape[0] < x.shape[1] else 1)
    x = x.reshape(-1)[:CLIP_SAMPLES]
    n = int(x.size)
    if n == 0 or not np.isfinite(x).all():
        return {**{k: float("nan") for k in QUALITY_FEATURES}, "n_samples": float(n), "rms": float("nan")}
    rms = float(np.sqrt(np.mean(x * x)))
    frames_src = x if n >= _FFT_SIZE else np.pad(x, (0, _FFT_SIZE - n))
    frames = np.lib.stride_tricks.sliding_window_view(frames_src, _FFT_SIZE)[::_FFT_HOP]
    power = np.mean(np.abs(np.fft.rfft(frames * np.hanning(_FFT_SIZE)[None, :], axis=-1)) ** 2, axis=0)
    freqs = np.fft.rfftfreq(_FFT_SIZE, d=1.0 / SAMPLE_RATE)
    total = float(power.sum())
    if total > 1e-20:
        cumulative = np.cumsum(power) / total
        rolloff = float(freqs[min(int(np.searchsorted(cumulative, 0.85)), len(freqs) - 1)])
        low = float(power[freqs <= 1000.0].sum() / total)
        mid = float(power[(freqs > 1000.0) & (freqs <= 4000.0)].sum() / total)
        high = float(power[(freqs > 4000.0) & (freqs <= 8000.0)].sum() / total)
    else:
        rolloff = low = mid = high = 0.0
    n_frames = max(1, n // _RMS_FRAME)
    framed = np.pad(x, (0, max(0, n_frames * _RMS_FRAME - n)))[: n_frames * _RMS_FRAME].reshape(n_frames, _RMS_FRAME)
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


def quality_supported(features: dict[str, float]) -> bool:
    values = [features.get(name) for name in QUALITY_FEATURES]
    return (
        all(v is not None and math.isfinite(v) for v in values)
        and float(features.get("n_samples", 0)) >= MIN_SAMPLES
        and math.isfinite(float(features.get("rms", float("nan"))))
        and float(features["rms"]) > 1e-6
    )


def feature_matrix(rows: list[dict[str, float]]) -> tuple[np.ndarray, np.ndarray]:
    """``(features[N, 7], supported[N])`` from a list of :func:`extract_quality_features` dicts."""
    feats = np.array([[r[k] for k in QUALITY_FEATURES] for r in rows], dtype=np.float64).reshape(len(rows), len(QUALITY_FEATURES))
    supported = np.array([quality_supported(r) for r in rows], dtype=bool)
    return feats, supported
