"""Benchmarks single-clip inference latency on whatever device is available
(CUDA on Kaggle, MPS locally, CPU as fallback). Same script runs unmodified in
both environments -- it just reports what it finds.

Run from the project root:  python3 src/v6/benchmark_inference.py [checkpoint] [--batch-size N]
"""

import argparse
import statistics
import time

import torch

from config import CLIP_SAMPLES, OUTPUT_CHECKPOINT
from model import DeepfakeDetector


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
    n_attacks = ckpt.get("model_config", {}).get("n_attacks", 0)
    model = DeepfakeDetector(n_attacks=n_attacks).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()
    return model


def benchmark(model, device, batch_size, n_warmup, n_runs):
    x = torch.randn(batch_size, CLIP_SAMPLES, device=device)
    with torch.no_grad():
        for _ in range(n_warmup):
            model(x)
        sync(device)

        times_ms = []
        for _ in range(n_runs):
            sync(device)
            t0 = time.perf_counter()
            model(x)
            sync(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    return times_ms


def report(times_ms, batch_size):
    times_ms.sort()
    mean = statistics.mean(times_ms)
    p95 = times_ms[int(0.95 * len(times_ms)) - 1]
    print(f"  runs: {len(times_ms)}  batch_size: {batch_size}")
    print(f"  mean:   {mean:8.2f} ms/batch   ({mean / batch_size:6.2f} ms/clip)")
    print(f"  median: {statistics.median(times_ms):8.2f} ms")
    print(f"  p95:    {p95:8.2f} ms")
    print(f"  min/max:{times_ms[0]:8.2f} / {times_ms[-1]:.2f} ms")
    print(f"  throughput: {1000.0 * batch_size / mean:.2f} clips/sec")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", nargs="?", default=OUTPUT_CHECKPOINT)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    args = parser.parse_args()

    device = pick_device()
    print(f"Device: {device.type}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    print(f"Loading checkpoint: {args.checkpoint}")
    model = load_model(args.checkpoint, device)
    print(f"  {sum(p.numel() for p in model.parameters()):,} total parameters")

    print(f"\nBenchmarking on {device.type} (warmup={args.warmup}, runs={args.runs}) ...")
    report(benchmark(model, device, args.batch_size, args.warmup, args.runs), args.batch_size)


if __name__ == "__main__":
    main()
