"""
V5 inference-time benchmark: single-clip latency on whatever device Kaggle hands you.

Run this in the SAME Kaggle notebook session as model_trainer-v5.py, after that
file's classes/constants have been defined (DeepfakeDetectorV4, OUTPUT_CHECKPOINT,
CLIP_SAMPLES, USE_AMP, etc.) -- nothing here is redefined or reimported.

Also runs locally on a Mac with MPS: same code, it just measures whatever
torch.device it lands on and reports which one.
"""

import statistics
import time

import torch


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt.get("model_config", {})
    n_generators = cfg.get("n_generators", 0)

    model = DeepfakeDetectorV4(n_generators=n_generators).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()
    return model


def benchmark_model(checkpoint_path=None, device=None, batch_size=1,
                    n_warmup=10, n_runs=50, use_amp=None):
    """Times a single-batch forward pass and reports latency + throughput.

    checkpoint_path : defaults to OUTPUT_CHECKPOINT.
    use_amp         : defaults to USE_AMP (only applies on cuda).
    """
    device = device or pick_device()
    checkpoint_path = checkpoint_path or OUTPUT_CHECKPOINT
    use_amp = USE_AMP if use_amp is None else use_amp

    print(f"Device: {device.type}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    print(f"Loading checkpoint: {checkpoint_path}")
    model = load_model(checkpoint_path, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  {n_params:,} total parameters")

    x = torch.randn(batch_size, CLIP_SAMPLES, device=device)
    amp_enabled = use_amp and device.type == "cuda"

    print(f"\nBenchmarking on {device.type} "
          f"(batch_size={batch_size}, warmup={n_warmup}, runs={n_runs}, amp={amp_enabled}) ...")

    with torch.no_grad():
        for _ in range(n_warmup):
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                model(x)
        sync(device)

        times_ms = []
        for _ in range(n_runs):
            sync(device)
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                model(x)
            sync(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    times_ms.sort()
    mean = statistics.mean(times_ms)
    median = statistics.median(times_ms)
    p95 = times_ms[int(0.95 * len(times_ms)) - 1]
    best, worst = times_ms[0], times_ms[-1]
    per_clip = mean / batch_size

    print(f"\n{'=' * 62}")
    print(f"V5 INFERENCE BENCHMARK -- {device.type}")
    print(f"{'=' * 62}")
    print(f"  mean:   {mean:8.2f} ms/batch   ({per_clip:6.2f} ms/clip)")
    print(f"  median: {median:8.2f} ms")
    print(f"  p95:    {p95:8.2f} ms")
    print(f"  min/max:{best:8.2f} / {worst:.2f} ms")
    print(f"  throughput: {1000.0 * batch_size / mean:.2f} clips/sec")
    print(f"{'=' * 62}")

    return {
        "device": device.type, "batch_size": batch_size,
        "mean_ms": mean, "median_ms": median, "p95_ms": p95,
        "min_ms": best, "max_ms": worst,
        "throughput_clips_per_sec": 1000.0 * batch_size / mean,
    }


# Run immediately when pasted/executed in the notebook.
if __name__ == "__main__":
    benchmark_model()
