# Master AI Navigational Router

> **Notice to AI Coding Agents**: 
> This reference system is modular and shallow. **DO NOT ingest this entire directory at once.** 
> Identify the specific engineering task or technical query in the routing table below, load **only** the target file indicated, and follow its frozen technical contracts and negative invariants.

---

## Technical Routing Table

| If Your Task / Technical Inquiry Involves... | Load Target Document | Crucial File-Specific Invariants & Scar Tissue |
|---|---|---|
| **ASVspoof 5 corpus layout, partition splits, attacks A01–A32, eval codecs C01–C11** | [data/asvspoof5_protocol.md](file://<REPO_ROOT>/references/data/asvspoof5_protocol.md) | `acoustic_condition` is `-` for 100% of real and `AC*` for 100% of spoof (100% label leak; audit only). |
| **Dataset capping budgets (66k clips), speaker round-robin queues, leakage audit hard gates** | [data/capping_and_splits.md](file://<REPO_ROOT>/references/data/capping_and_splits.md) | Zero speaker, attack, or file overlap across train/dev/eval; 2-tier SHA-256 deduplication. |
| **Manifest CSV schemas (10 columns), dynamic path resolution, flat export names, multi-window eval** | [data/manifests_and_schemas.md](file://<REPO_ROOT>/references/data/manifests_and_schemas.md) | `resolve_path_column()` avoids per-row `exists()`; deterministic slicing for clips $> 8.0\text{ s}$. |
| **In-house synthetic data generation, Chatterbox-Nano, Common Voice streaming, demo tools** | [data/synthetic_generation.md](file://<REPO_ROOT>/references/data/synthetic_generation.md) | Reference audio $\ge 10.0\text{ s}$; MPS float64 monkey-patch; chunking prompts to $\le 2$ sentences. |
| **Audio standards (16 kHz, 64k samples), seamless loop tiling, silence gating (RMS < 0.002)** | [pipeline/audio_contract.md](file://<REPO_ROOT>/references/pipeline/audio_contract.md) | Never zero-pad short audio (use 10 ms linear crossfade); streaming tail slicing `[-64000:]`. |
| **Front-end extractors: LogMel (80 bins), WavLM + LoRA (layers 6-11), SincNet + strided convs** | [pipeline/frontends_and_features.md](file://<REPO_ROOT>/references/pipeline/frontends_and_features.md) | Force float32 on LogMel under AMP; align all three branches to exactly $T = 200$ frames. |
| **Stochastic augmentations, FFmpeg probing, real MP3/OGG codecs, μ-law companding, band-limiting** | [pipeline/augmentations_and_codecs.md](file://<REPO_ROOT>/references/pipeline/augmentations_and_codecs.md) | Codec augmentation bridges train-eval gap; strictly disabled when `train=False`. |
| **Balanced batch sampling, 50/50 real-spoof share, uniform attack distribution across 8 generators** | [pipeline/balanced_sampling.md](file://<REPO_ROOT>/references/pipeline/balanced_sampling.md) | Each training generator gets exactly 6.25% batch share; required for stable GRL gradients. |
| **Model forward pass, Bidirectional Cross-Attention (W2M & M2W), AASIST Graph Backend, 160-d embedding** | [models/architecture_multistream.md](file://<REPO_ROOT>/references/models/architecture_multistream.md) | 8-head W2M and 4-head M2W cross-attention; AASIST master node; Top-K pooling ($0.7 \to 0.5$). |
| **Domain-Adversarial Head, Gradient Reversal Layer (GRL), per-step dynamic $\alpha$ ramp, `da/attack_acc`** | [models/domain_adversarial_grl.md](file://<REPO_ROOT>/references/models/domain_adversarial_grl.md) | Never step $\alpha$ per epoch (must be per step); real audio masked out (`ignore_index = -100`). |
| **Training loop, 5-tier learning rates, decoupled weight decay, AMP scaling, ~38 MB checkpoint schema** | [models/training_and_optimization.md](file://<REPO_ROOT>/references/models/training_and_optimization.md) | No weight decay on 1D tensors/biases; `collect_trainable_state` saves only trainable delta. |
| **Model version genealogy (V1–V6), comparative design matrix, V3 failure autopsy, V5 vs V6 divergence** | [models/evolution_v1_to_v6.md](file://<REPO_ROOT>/references/models/evolution_v1_to_v6.md) | V5 is a Chatterbox memorization specialist; V6 is an ASVspoof 5 generalization detector. |
| **FastAPI detector service, `/health`, `/load`, `/infer/pcm`, risk states (`safe`, `verify`, `high_risk`)** | [serving/fast_api_service.md](file://<REPO_ROOT>/references/serving/fast_api_service.md) | Live streaming slices tail window; early return `insufficient` if $\text{RMS} < 0.002$. |
| **Dependency-free LoRA runtime (`LoraLinear`), PEFT elimination in serving, checkpoint merging** | [serving/dependency_free_lora.md](file://<REPO_ROOT>/references/serving/dependency_free_lora.md) | 25-line native LoRA module matches PEFT keys 100%; ignores `mel_transform` and `da_head.*`. |
| **Latency benchmarking CLI (`benchmark_inference.py`), hardware profiles (T4/MPS/CPU), RTF analysis** | [serving/latency_benchmarks.md](file://<REPO_ROOT>/references/serving/latency_benchmarks.md) | Explicit barrier synchronization (`torch.cuda.synchronize()`); RTF $< 0.006$ ($> 170\times$ RT). |
| **Autopsy of the V3 model failure: attack classification trap, ECAPA consistency flaw, MaxPool phase** | [incidents/v3_forensic_audit.md](file://<REPO_ROOT>/references/incidents/v3_forensic_audit.md) | 98.99% attack accuracy while VC EER oscillated at 24%; phase destroyed by MaxPool 320x. |
| **Exhaustive catalog of 12 frozen negative invariants ("Never / Do Not") with technical proofs** | [incidents/negative_invariants.md](file://<REPO_ROOT>/references/incidents/negative_invariants.md) | Check before proposing any architectural change or data pipeline modification. |
| **Chronological operational scar tissue (`Symptom -> Cause -> Fix -> Defensive Rule`)** | [incidents/operational_scar_tissue.md](file://<REPO_ROOT>/references/incidents/operational_scar_tissue.md) | MPS float64 crash, Kaggle imports, non-finite loss spikes, headless W&B, checkpoint bloat. |

---

## Domain Sub-Indices
For domain-level navigation, refer directly to each subdomain index:
- [data/INDEX.md](file://<REPO_ROOT>/references/data/INDEX.md)
- [pipeline/INDEX.md](file://<REPO_ROOT>/references/pipeline/INDEX.md)
- [models/INDEX.md](file://<REPO_ROOT>/references/models/INDEX.md)
- [serving/INDEX.md](file://<REPO_ROOT>/references/serving/INDEX.md)
- [incidents/INDEX.md](file://<REPO_ROOT>/references/incidents/INDEX.md)
