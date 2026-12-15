import numpy as np
import pytest
import torch

from rvsd.audio import (
    crop_or_pad_wave,
    inference_starts,
    normalize_wave_fp32,
    plan_windows,
    tile_short_xfa,
    windows_from_samples,
)
from rvsd.constants import CLIP_SAMPLES

N = CLIP_SAMPLES


@pytest.mark.parametrize(
    "frames,expected_n",
    [(1000, 1), (N, 1), (N + 1, 2), (2 * N, 2), (2 * N + 1, 3), (3 * N + 5, 4), (10 * N, 4)],
)
def test_window_counts(frames, expected_n):
    starts = inference_starts(frames, N)
    assert len(starts) == expected_n
    assert starts[0] == 0
    if expected_n > 1:
        assert starts[-1] == frames - N  # last window ends at the end of the file
        assert starts == sorted(starts)


def test_max_windows_one_is_first_window_only():
    assert inference_starts(10 * N, N, max_windows=1) == [0]
    with pytest.raises(ValueError):
        inference_starts(N, N, max_windows=0)


def test_plan_windows_scales_with_native_rate():
    # A 4 s window is 192000 samples at 48 kHz; the start offsets are computed in native samples.
    assert plan_windows(480000, 48000) == inference_starts(480000, 192000)


def test_xfa_tiling_length_and_seam_is_blended():
    x = torch.linspace(-1, 1, 5000)
    out = tile_short_xfa(x, N)
    assert out.shape == (N,)
    assert torch.equal(out[:5000 - 160], x[:5000 - 160])  # untouched prefix
    seam = out[5000 - 160 : 5000]
    t = torch.linspace(0, 1, 160)
    torch.testing.assert_close(seam, x[-160:] * (1 - t) + x[:160] * t)


@pytest.mark.parametrize("n", [1, 7, 8, 20, 500])
def test_xfa_tiling_handles_tiny_inputs(n):
    out = tile_short_xfa(torch.arange(1.0, n + 1), N)
    assert out.shape == (N,) and torch.isfinite(out).all()


def test_crop_is_centred_and_unmasked():
    x = torch.arange(float(N + 10))
    wave, mask = crop_or_pad_wave(x)
    assert wave[0].item() == 5.0 and mask.all()


def test_mask_zero_policy_pads_after_normalisation():
    x = torch.randn(30000) * 3 + 1
    wave, mask = crop_or_pad_wave(x, short_policy="mask_zero")
    assert mask.sum().item() == 30000 and (wave[30000:] == 0).all()
    assert abs(wave[:30000].mean().item()) < 1e-3
    with pytest.raises(ValueError):
        crop_or_pad_wave(x, short_policy="bogus")


def test_normalize_masked_matches_unmasked_on_valid_region():
    x = torch.randn(1, 1000)
    full = normalize_wave_fp32(x)
    padded = torch.cat([x, torch.zeros(1, 500)], dim=1)
    mask = torch.cat([torch.ones(1, 1000), torch.zeros(1, 500)], dim=1)
    out = normalize_wave_fp32(padded, mask)
    torch.testing.assert_close(out[:, :1000], full, atol=1e-5, rtol=1e-5)
    assert (out[:, 1000:] == 0).all()


def test_windows_from_samples_shapes_for_short_and_long():
    short = np.random.default_rng(0).normal(size=20000).astype(np.float32)
    waves, masks = windows_from_samples(short, 16000)
    assert waves.shape == (1, N) and masks.all()
    long = np.random.default_rng(0).normal(size=3 * N + 100).astype(np.float32)
    waves, masks = windows_from_samples(long, 16000)
    assert waves.shape == (4, N)
    torch.testing.assert_close(waves[0], torch.from_numpy(long[:N]))
    torch.testing.assert_close(waves[-1], torch.from_numpy(long[-N:]))


def test_windows_cut_at_native_rate_then_resample():
    x = np.random.default_rng(0).normal(size=int(48000 * 9.0)).astype(np.float32)
    waves, _ = windows_from_samples(x, 48000)
    assert waves.shape == (3, N)
