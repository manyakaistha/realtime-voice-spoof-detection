"""Score an arbitrary audio file with a trained V9 checkpoint.

The raw margin is a ranking score, not a calibrated probability. The default
decision threshold was selected on ASVspoof5 dev and may need recalibration for
a different recording environment.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

from config import CHECKPOINT, CLIP_SAMPLES, SAMPLE_RATE
from dataset import tile_short
from model import DetectorV9, load_trainable_state


def load_windows(path, max_windows):
    info = sf.info(path)
    if info.frames <= 0 or info.samplerate <= 0:
        raise ValueError(f"Empty or invalid audio: {path}")
    needed = round(CLIP_SAMPLES * info.samplerate / SAMPLE_RATE)
    if info.frames <= needed:
        starts = [0]
    else:
        n = min(max_windows, int(np.ceil(info.frames / needed)))
        starts = np.linspace(0, info.frames - needed, n, dtype=int).tolist()
    windows = []
    for start in starts:
        data, sr = sf.read(path, start=start, frames=needed, dtype="float32",
                           always_2d=True)
        wave = torch.from_numpy(data.mean(axis=1).copy())
        if sr != SAMPLE_RATE:
            wave = AF.resample(wave, sr, SAMPLE_RATE)
        windows.append(tile_short(wave))
    return torch.stack(windows), info.frames / info.samplerate


def predict(path, checkpoint=CHECKPOINT, max_windows=6, threshold=None, operating_point="balanced"):
    if max_windows < 1:
        raise ValueError("max_windows must be positive")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved.get("version") != 9 or saved.get("score_direction") != "higher_is_spoof":
        raise ValueError("Not a compatible V9 checkpoint")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    model = DetectorV9(saved["pretrained"], variant=saved["model_variant"]).to(device)
    load_trainable_state(model, saved["model_state_dict"])
    model.eval()
    windows, duration = load_windows(path, max_windows)
    ssl_scores, spectral_scores = [], []
    with torch.no_grad():
        for chunk in windows.split(8):
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                output = model(chunk.to(device))
            ssl_scores.extend(output["ssl"].float().cpu().tolist())
            spectral_scores.extend(output["spectral"].float().cpu().tolist())
    ssl_score = float(np.mean(ssl_scores))
    spectral_score = float(np.mean(spectral_scores))
    weight = float(saved["dev"]["ssl_fusion_weight"])
    score = weight * ssl_score + (1 - weight) * spectral_score
    cutoff = float(saved["dev"]["operating_thresholds"][operating_point] if threshold is None else threshold)
    return {"path": str(Path(path).resolve()), "duration_sec": duration,
            "windows": len(windows), "spoof_score": score,
            "ssl_score": ssl_score, "spectral_score": spectral_score,
            "threshold": cutoff, "decision": "fake" if score >= cutoff else "real",
            "score_is_calibrated_probability": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio")
    parser.add_argument("--checkpoint", default=CHECKPOINT)
    parser.add_argument("--max-windows", type=int, default=6)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--operating-point", choices=["balanced", "real_fpr_1pct"], default="balanced")
    args = parser.parse_args()
    print(json.dumps(predict(args.audio, args.checkpoint, args.max_windows,
                             args.threshold, args.operating_point), indent=2))
