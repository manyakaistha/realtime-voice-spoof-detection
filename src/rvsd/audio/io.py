"""Decoding and sample-rate conversion."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import soundfile as sf
import torch
import torchaudio

from ..constants import SAMPLE_RATE


def load_audio(path: str) -> tuple[np.ndarray, int]:
    """Decode a file to mono float32 at its native rate (channels are averaged)."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if not data.flags.c_contiguous or data.dtype != np.float32:
        data = np.ascontiguousarray(data, dtype=np.float32)
    return data, int(sr)


@lru_cache(maxsize=64)
def _get_resampler(src_sr: int, dtype_str: str, device_str: str) -> torchaudio.transforms.Resample:
    dtype = getattr(torch, dtype_str)
    resampler = torchaudio.transforms.Resample(orig_freq=src_sr, new_freq=SAMPLE_RATE, dtype=dtype)
    if device_str != "cpu":
        resampler = resampler.to(device_str)
    return resampler


def resample_to_16k(wave: torch.Tensor, sr: int) -> torch.Tensor:
    src_sr = int(sr)
    if src_sr == SAMPLE_RATE:
        return wave
    dtype_str = str(wave.dtype).removeprefix("torch.")
    return _get_resampler(src_sr, dtype_str, str(wave.device))(wave)
