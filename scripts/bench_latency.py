"""Single-clip latency of a bundle: wall time for one 4 s window through every member plus calibration.

    python scripts/bench_latency.py --bundle <dir> --system v16 --device cuda --runs 50

Reports the median and 95th percentile after warm-up. Timings depend on hardware, precision and thread
count; quote them together with the device and library versions.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np
import torch

from rvsd.inference import Ensemble


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bundle", required=True)
    p.add_argument("--system", required=True, choices=("v14", "v16"))
    p.add_argument("--device", default="auto")
    p.add_argument("--runs", type=int, default=30)
    p.add_argument("--warmup", type=int, default=5)
    args = p.parse_args()

    ens = Ensemble.from_bundle(args.bundle, args.system, device=args.device)
    x = (np.random.default_rng(0).standard_normal(64000) * 0.05).astype(np.float32)

    def once() -> float:
        t0 = time.perf_counter()
        scored = ens.score_samples(x, 16000)
        ens.calibrate([scored])
        if ens.device.type == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    for _ in range(args.warmup):
        once()
    ms = sorted(once() for _ in range(args.runs))
    print(json.dumps({
        "system": args.system, "device": str(ens.device), "runs": args.runs, "torch": torch.__version__,
        "median_ms": statistics.median(ms), "p95_ms": ms[min(len(ms) - 1, int(0.95 * len(ms)))], "mean_ms": statistics.fmean(ms),
    }, indent=2))


if __name__ == "__main__":
    main()
