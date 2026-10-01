# Serving Domain Reference Index

This directory documents the deployment architecture, production FastAPI microservice, dependency-free LoRA inference runtime, and empirical hardware latency benchmarks.

## Navigation & Document Routing

| Document | Key Topics Covered | Target Readers / Usage |
|---|---|---|
| [fast_api_service.md](file://<REPO_ROOT>/references/serving/fast_api_service.md) | FastAPI microservice architecture, `/health`, `/load`, `/infer/pcm` endpoints, RMS silence gating (< 0.002), streaming sliding window tail slicing, 3-state risk boundaries (`safe`, `verify`, `high_risk`). | Backend engineers, telephony integration developers, API consumers. |
| [dependency_free_lora.md](file://<REPO_ROOT>/references/serving/dependency_free_lora.md) | Custom `LoraLinear` module, elimination of Hugging Face `peft` dependency in production serving, parameter namespace matching, two-tier checkpoint loading and backbone merging. | Deployment engineers, DevOps, and machine learning infrastructure leads. |
| [latency_benchmarks.md](file://<REPO_ROOT>/references/serving/latency_benchmarks.md) | Latency benchmarking methodology (`benchmark_inference.py`), hardware barrier synchronization, empirical profiles across GPU/MPS/CPU, RTF analysis (< 0.006), ITU-T G.114 150 ms SLA compliance. | Site reliability engineers (SRE), performance engineers, systems architects. |

## Quick Rule Summary
1. **Never import `peft` in deployment**: Use the native `LoraLinear` implementation in `deployment/detector_service/model.py`.
2. **Silence gate early**: Any buffer with $\text{RMS} < 0.002$ must return `state: "insufficient"` to avoid running inference on ambient line noise.
3. **Slice the window tail**: Streaming inference must take the most recent 4.0 seconds (`-64000:` samples), never a random or center crop.
4. **Always synchronize hardware before timing**: Benchmark measurements must call `torch.cuda.synchronize()` or `torch.mps.synchronize()`.
