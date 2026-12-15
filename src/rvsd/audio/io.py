"""Decoding and sample-rate conversion."""
from __future__ import annotations

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

from ..constants import SAMPLE_RATE


def load_audio(path: str) -> tuple[np.ndarray, int]:
    """Decode a file to mono float32 at its native rate (channels are averaged)."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return data.mean(axis=1).copy(), int(sr)


def resample_to_16k(wave: torch.Tensor, sr: int) -> torch.Tensor:
    if int(sr) == SAMPLE_RATE:
        return wave
    return AF.resample(wave, int(sr), SAMPLE_RATE)
