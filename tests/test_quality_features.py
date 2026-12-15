import numpy as np

from rvsd.calibration import (
    QUALITY_FEATURES,
    extract_quality_features,
    feature_matrix,
    host_pcm,
    quality_supported,
)
from rvsd.constants import CLIP_SAMPLES, SAMPLE_RATE


def _speechlike(seconds=3.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (0.2 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 3 * t) > 0) + 0.01 * rng.normal(size=t.size)).astype(np.float32)


def test_features_are_finite_and_in_range():
    f = extract_quality_features(_speechlike())
    assert all(np.isfinite(f[k]) for k in QUALITY_FEATURES)
    assert 0 <= f["low_band_ratio_0_1k"] <= 1 and 0 <= f["voicing_active_frac"] <= 1
    assert abs(f["low_band_ratio_0_1k"] + f["mid_band_ratio_1_4k"] + f["high_band_ratio_4_8k"] - 1.0) < 1e-6
    assert quality_supported(f)


def test_feature_matrix_shape():
    rows = [extract_quality_features(_speechlike(seed=i)) for i in range(5)]
    feats, supported = feature_matrix(rows)
    assert feats.shape == (5, len(QUALITY_FEATURES)) and supported.shape == (5,)
    assert np.isfinite(feats).all()


def test_only_first_four_seconds_matter():
    x = _speechlike(6.0)
    assert extract_quality_features(x) == extract_quality_features(x[:CLIP_SAMPLES])


def test_short_and_silent_inputs_are_unsupported():
    assert not quality_supported(extract_quality_features(_speechlike(0.25)))
    assert not quality_supported(extract_quality_features(np.zeros(SAMPLE_RATE, np.float32)))
    assert not quality_supported(extract_quality_features(np.array([], np.float32)))


def test_clipping_fraction():
    x = np.full(SAMPLE_RATE, 0.995, np.float32)
    assert extract_quality_features(x)["clipping_frac"] == 1.0


def test_host_pcm_resamples_and_truncates():
    x = _speechlike(5.0)
    up = np.repeat(x, 3)  # 48 kHz
    out = host_pcm(up, 48000)
    assert out.shape == (CLIP_SAMPLES,) and out.dtype == np.float32
    assert host_pcm(x, SAMPLE_RATE).shape == (CLIP_SAMPLES,)
