"""
Local test: 500 real audio clips from the V5 held-out eval set, run back-to-back
on MPS, measuring per-clip inference latency AND accuracy, broken out by clip
length (2s / 3s / 4s -- shorter clips are tiled up to 4s the same way the
trainer does, since the model's input contract is fixed at 64000 samples).

Run from the project root:  python3 kaggle/v5/test_500_clips_local.py
"""

import warnings
warnings.filterwarnings("ignore")

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent

MANIFEST = "v5_eval_kaggle_export/manifests/eval_manifest.csv"
AUDIO_BASE = "v5_eval_kaggle_export"
CHECKPOINT = "deployment/best_detector_fixed_v5.pth"
N_CLIPS = 500
SEED = 42
LENGTH_BUCKETS_SEC = [2, 3, 4]  # clip length fed to the model, cycled across the 500 draws

# ---- Load model + dataset code from the actual trainer file (same architecture,
# same _tile_to_length fix, no reimplementation). __name__ != "__main__" in an
# exec'd namespace, so the file's own `if __name__ == "__main__"` guard at the
# bottom never fires. Resolved relative to this script's own directory so it
# still finds its sibling regardless of the caller's working directory. ----
ns = {"__name__": "model_trainer_v5_module"}
trainer_path = SCRIPT_DIR / "model_trainer-v5.py"
src = open(trainer_path).read()
exec(compile(src, str(trainer_path), "exec"), ns)

DeepfakeDetectorV4 = ns["DeepfakeDetectorV4"]
SAMPLE_RATE = ns["SAMPLE_RATE"]

device = torch.device("mps" if torch.backends.mps.is_available() else
                      "cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device.type}")

print(f"Loading checkpoint: {CHECKPOINT}")
ckpt = torch.load(CHECKPOINT, map_location=device)
model = DeepfakeDetectorV4(n_generators=0).to(device)
model.load_state_dict(ckpt["model_state_dict"], strict=False)
model.eval()
threshold = ckpt.get("ce_optimal_threshold", 0.5)
print(f"  threshold: {threshold:.4f}")

# ---- Sample 500 rows, balanced real/spoof ----
df = pd.read_csv(MANIFEST, keep_default_na=False)
rng = random.Random(SEED)
real_rows = df[df["label"] == 0].sample(N_CLIPS // 2, random_state=SEED)
spoof_rows = df[df["label"] == 1].sample(N_CLIPS - N_CLIPS // 2, random_state=SEED)
sample_df = pd.concat([real_rows, spoof_rows]).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
print(f"Sampled {len(sample_df)} clips ({(sample_df['label']==0).sum()} real / {(sample_df['label']==1).sum()} spoof)")

# ---- Assign each row a target length, cycling through the buckets ----
sample_df["target_sec"] = [LENGTH_BUCKETS_SEC[i % len(LENGTH_BUCKETS_SEC)] for i in range(len(sample_df))]


def tile_to_length(wav, target_len, fade_ms=10.0, sr=SAMPLE_RATE):
    """Same crossfade-loop the trainer uses for clips shorter than the model's window."""
    n = wav.shape[0]
    if n <= 0:
        return torch.zeros(target_len, dtype=torch.float32)
    fade = min(int(sr * fade_ms / 1000.0), n // 2)
    if fade > 1:
        t = torch.linspace(0.0, 1.0, fade, dtype=wav.dtype)
        unit = wav.clone()
        unit[-fade:] = wav[-fade:] * (1.0 - t) + wav[:fade] * t
    else:
        unit = wav
    reps = -(-target_len // n)
    return unit.repeat(reps)[:target_len]


def load_clip(path, target_sec):
    """Load audio, take/tile exactly target_sec seconds at 16 kHz -- what the model
    actually receives at that "length" is the same 64000-sample tensor either way
    (padded/tiled up to the model's fixed 4s window), so we report a SEPARATE
    "content_sec" column: how much real signal the model saw vs how much was
    filler from tiling.
    """
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    wav = torch.from_numpy(np.asarray(data, dtype=np.float32))
    if wav.dim() > 1:
        wav = wav.mean(dim=-1)
    if sr != SAMPLE_RATE:
        import torchaudio.functional as aF
        wav = aF.resample(wav, sr, SAMPLE_RATE)

    target_samples = int(target_sec * SAMPLE_RATE)
    n = wav.shape[0]
    if n > target_samples:
        start = max((n - target_samples) // 2, 0)
        wav = wav[start:start + target_samples]
        content_sec = target_sec
    else:
        content_sec = n / SAMPLE_RATE  # real content available, before tiling

    # Model's fixed input window is 4s (64000 samples); tile up to that.
    model_input = tile_to_length(wav, ns["CLIP_SAMPLES"])
    return model_input, content_sec


# ---- Pre-load all clips (so I/O doesn't pollute the inference-time measurement) ----
print("Loading and preparing clips ...")
inputs, labels, target_secs, content_secs = [], [], [], []
import os
for _, row in sample_df.iterrows():
    wav, content_sec = load_clip(os.path.join(AUDIO_BASE, row["path"]), row["target_sec"])
    inputs.append(wav)
    labels.append(int(row["label"]))
    target_secs.append(row["target_sec"])
    content_secs.append(content_sec)

# ---- Run back-to-back, one clip at a time, timing each forward pass ----
print(f"\nRunning {len(inputs)} clips back-to-back on {device.type} ...")


def sync():
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


# Warmup
with torch.no_grad():
    for wav in inputs[:5]:
        model(wav.unsqueeze(0).to(device))
sync()

times_ms, scores, preds = [], [], []
with torch.no_grad():
    for wav in inputs:
        x = wav.unsqueeze(0).to(device)
        sync()
        t0 = time.perf_counter()
        out = model(x)
        sync()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        prob = F.softmax(out["logits"].float(), dim=-1)[0, 1].item()
        scores.append(prob)
        preds.append(int(prob >= threshold))

results = pd.DataFrame({
    "label": labels, "pred": preds, "score": scores,
    "latency_ms": times_ms, "target_sec": target_secs, "content_sec": content_secs,
})
results["correct"] = results["label"] == results["pred"]

# ---- Report ----
def summarize(d, name):
    n = len(d)
    if n == 0:
        return
    acc = 100.0 * d["correct"].mean()
    lat_mean = d["latency_ms"].mean()
    lat_median = d["latency_ms"].median()
    print(f"  {name:<28} n={n:<5} acc={acc:6.2f}%   "
          f"latency mean={lat_mean:6.2f}ms  median={lat_median:6.2f}ms")


print(f"\n{'=' * 70}")
print(f"500-CLIP BACK-TO-BACK TEST -- {device.type}")
print(f"{'=' * 70}")

overall_acc = 100.0 * results["correct"].mean()
lat = results["latency_ms"]
print(f"\nOVERALL  n={len(results)}  accuracy={overall_acc:.2f}%")
print(f"  latency  mean={lat.mean():.2f}ms  median={lat.median():.2f}ms  "
      f"p95={lat.quantile(0.95):.2f}ms  min={lat.min():.2f}ms  max={lat.max():.2f}ms")
print(f"  throughput: {1000.0 / lat.mean():.2f} clips/sec")

print("\nBy true label:")
summarize(results[results["label"] == 0], "REAL")
summarize(results[results["label"] == 1], "SPOOF")

print("\nBy target clip length fed to the pipeline:")
for sec in LENGTH_BUCKETS_SEC:
    summarize(results[results["target_sec"] == sec], f"{sec}s clips")

print("\nBy target length x label:")
for sec in LENGTH_BUCKETS_SEC:
    for lbl, name in [(0, "real"), (1, "spoof")]:
        summarize(results[(results["target_sec"] == sec) & (results["label"] == lbl)],
                  f"{sec}s / {name}")

print(f"\n{'=' * 70}")
print("NOTE: clips shorter than the model's fixed 4s window are tiled "
      "(crossfaded loop),\nnot zero-padded, matching training. 'target_sec' "
      "is how much audio was fed in\nbefore tiling; the model always sees "
      "a 4s (64000-sample) tensor either way.")
