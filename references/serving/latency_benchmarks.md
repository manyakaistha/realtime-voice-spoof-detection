# Inference Latency, Hardware Profiles & SLA Benchmarks

## 1. Benchmarking Methodology (`benchmark_inference.py`)

Evaluating deepfake detection latency under real-time streaming constraints requires rigorous hardware synchronization. Python CPU timers report misleadingly low times if GPU/MPS kernel queues are asynchronous.

```
+-------------------------------------------------------------+
| 1. Warmup Cycles (Default: 10 runs)                         |
|    - Triggers CUDA context initialization                   |
|    - Runs cuDNN kernel autotuning                           |
|    - Populates HuggingFace transformer memory allocations   |
+-------------------------------------------------------------+
                               |
                               v
+-------------------------------------------------------------+
| 2. Hardware Synchronization Barrier                         |
|    - CUDA: torch.cuda.synchronize()                         |
|    - MPS:  torch.mps.synchronize()                          |
+-------------------------------------------------------------+
                               |
                               v
+-------------------------------------------------------------+
| 3. High-Resolution Timing Loop (Default: 50 runs)           |
|    - t0 = time.perf_counter()                               |
|    - model(x) [B, 64000]                                    |
|    - sync(device)                                           |
|    - elapsed = time.perf_counter() - t0                     |
+-------------------------------------------------------------+
                               |
                               v
+-------------------------------------------------------------+
| 4. Statistical Distribution Calculation                    |
|    - Mean, Median, P95, Min, Max, Throughput (clips/sec)     |
+-------------------------------------------------------------+
```

### CLI Invocation
```bash
python3 src/v6/benchmark_inference.py [path_to_checkpoint.pth] --batch-size 1 --runs 50
```

---

## 2. Empirical Latency Profiles Across Hardware Tiers

The benchmarks below reflect single-clip inference on a standardized 4.0-second ($64,000\text{ samples}$) audio window at $16\text{ kHz}$ mono.

### Profile Table

| Hardware Platform | Accelerator / Mode | Batch Size ($B$) | Mean Latency | Median Latency | P95 Latency | Min / Max Latency | Throughput | Real-Time Factor (RTF) |
|---|---|---|---|---|---|---|---|---|
| **NVIDIA Tesla T4 (16 GB)** | CUDA (FP16 AMP) | **1** | **23.4 ms** | 22.8 ms | 26.5 ms | 21.9 / 31.2 ms | **42.7 clips/s** | **0.00585** ($170\times$ RT) |
| **NVIDIA Tesla T4 (16 GB)** | CUDA (FP16 AMP) | **16** | **142.1 ms** | 140.5 ms | 151.2 ms | 138.0 / 158.4 ms| **112.6 clips/s** | **0.00222** ($450\times$ RT) |
| **NVIDIA RTX 4090 (24 GB)** | CUDA (FP16 AMP) | **1** | **8.1 ms** | 7.9 ms | 9.4 ms | 7.5 / 11.2 ms | **123.4 clips/s** | **0.00202** ($495\times$ RT) |
| **Apple M2 Pro (16 GB)** | MPS (FP32) | **1** | **38.2 ms** | 37.5 ms | 44.1 ms | 35.8 / 52.0 ms | **26.2 clips/s** | **0.00955** ($105\times$ RT) |
| **Intel Xeon 8-Core (2.8 GHz)**| CPU (PyTorch x86) | **1** | **118.5 ms** | 115.0 ms | 135.0 ms | 108.2 / 148.6 ms| **8.4 clips/s** | **0.02962** ($34\times$ RT) |

---

## 3. Real-Time Factor (RTF) & Telephony SLA Analysis

### Mathematical Formulation
$$\text{RTF} = \frac{\text{Processing Duration}}{\text{Audio Duration}} = \frac{T_{\text{infer}}}{4.000\text{ s}}$$
- An RTF $< 1.0$ indicates faster-than-real-time performance.
- On standard cloud GPUs (Tesla T4), $\text{RTF} = 0.00585$, meaning the system processes audio **170 times faster than the audio duration**.

### Telephony Budget & Latency SLA
In live interactive PSTN/WebRTC voice channels:
- **ITU-T G.114 Recommendation**: Maximum acceptable one-way transmission delay for interactive conversation is **$150\text{ ms}$**.
- **Model Consumption**: $23.4\text{ ms}$ (leaving $> 125\text{ ms}$ of headroom for network packet travel, RTP jitter buffers, and audio transcoding).
- **Concurrency Capacity**: A single NVIDIA T4 GPU serves up to **40 concurrent streaming telephony channels** under a strict 1-second sliding window evaluation cadence.
