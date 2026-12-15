"""Window selection, short-clip policy and waveform normalisation used at inference.

The scored unit is a 4 s window. Longer files contribute up to ``max_windows`` evenly spaced windows
(cut at the file's native rate, then resampled); shorter files are extended to 4 s with a cross-faded
tiling ("xfa") so the repeat seam has no hard click.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from ..constants import CLIP_SAMPLES, EVAL_MAX_WINDOWS, SAMPLE_RATE
from .io import resample_to_16k


def tile_short_xfa(wave: torch.Tensor, target: int = CLIP_SAMPLES) -> torch.Tensor:
    n = int(wave.numel())
    if n == 0:
        raise ValueError("Empty waveform cannot be tiled")
    if n >= target:
        return wave[:target]
    if n < 8:
        return wave.repeat(math.ceil(target / n))[:target]
    fade = min(160, n // 4)
    if fade <= 1 or n <= fade:
        return wave.repeat(math.ceil(target / n))[:target]
    t = torch.linspace(0.0, 1.0, fade, dtype=wave.dtype, device=wave.device)
    out = wave.clone()
    while int(out.numel()) < target:
        blended = out[-fade:] * (1.0 - t) + wave[:fade] * t
        out = torch.cat((out[:-fade], blended, wave[fade:]), dim=0)
    return out[:target]


def normalize_wave_fp32(wave: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Zero-mean, unit-variance normalisation over valid samples, always in FP32."""
    with torch.autocast("cuda", enabled=False):
        x = wave.float()
        if mask is None:
            mean = x.mean(dim=-1, keepdim=True)
            var = x.var(dim=-1, keepdim=True, unbiased=False)
            return (x - mean) / torch.sqrt(var + 1e-7)
        m = mask.to(dtype=torch.float32, device=x.device)
        denom = m.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mean = (x * m).sum(dim=-1, keepdim=True) / denom
        diff = (x - mean) * m
        var = diff.square().sum(dim=-1, keepdim=True) / denom
        return diff / torch.sqrt(var + 1e-7) * m


def crop_or_pad_wave(
    wave: torch.Tensor, target_samples: int = CLIP_SAMPLES, *, short_policy: str = "xfa"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic (evaluation) crop or extension to ``target_samples`` plus a sample-level valid mask.

    Longer input is centre-cropped. Shorter input is tiled ("xfa") or zero-padded after normalisation
    with an explicit mask ("mask_zero").
    """
    n = int(wave.numel())
    if n == 0:
        raise ValueError("Empty audio")
    if n > target_samples:
        start = (n - target_samples) // 2
        return wave[start : start + target_samples], torch.ones(target_samples, dtype=torch.bool)
    if n == target_samples:
        return wave, torch.ones(target_samples, dtype=torch.bool)
    if short_policy == "xfa":
        return tile_short_xfa(wave, target_samples), torch.ones(target_samples, dtype=torch.bool)
    if short_policy != "mask_zero":
        raise ValueError(f"Unknown short_policy {short_policy!r}")
    normed = normalize_wave_fp32(wave.unsqueeze(0)).squeeze(0)
    mask = torch.zeros(target_samples, dtype=torch.bool)
    mask[:n] = True
    return F.pad(normed, (0, target_samples - n)), mask


def inference_starts(num_frames: int, needed: int, max_windows: int = EVAL_MAX_WINDOWS) -> list[int]:
    """Start offsets of the evenly spaced windows covering ``num_frames`` samples."""
    if max_windows < 1:
        raise ValueError("max_windows must be >= 1")
    if num_frames <= needed:
        return [0]
    n = min(max_windows, int(math.ceil(num_frames / needed)))
    return np.linspace(0, num_frames - needed, n, dtype=int).tolist()


def plan_windows(num_frames: int, sample_rate: int, max_windows: int = EVAL_MAX_WINDOWS) -> list[int]:
    """Native-rate start offsets of the windows scored for a file of ``num_frames`` at ``sample_rate``."""
    needed = round(CLIP_SAMPLES * sample_rate / SAMPLE_RATE)
    return inference_starts(num_frames, needed, max_windows)


def windows_from_samples(
    samples: np.ndarray,
    sample_rate: int,
    *,
    max_windows: int = EVAL_MAX_WINDOWS,
    short_policy: str = "xfa",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(waves[W, 64000], masks[W, 64000])`` for one decoded mono file at its native rate."""
    needed = round(CLIP_SAMPLES * sample_rate / SAMPLE_RATE)
    waves, masks = [], []
    for start in plan_windows(len(samples), sample_rate, max_windows):
        seg = torch.from_numpy(np.ascontiguousarray(samples[start : start + needed]))
        wave, mask = crop_or_pad_wave(resample_to_16k(seg, sample_rate), CLIP_SAMPLES, short_policy=short_policy)
        waves.append(wave)
        masks.append(mask)
    return torch.stack(waves), torch.stack(masks)
