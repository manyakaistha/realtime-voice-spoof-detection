# Reference System & Operations Manual

Welcome to the technical reference manual for the **Real-Time Voice Deepfake Detection** codebase. This directory tree serves as the single source of truth for architectural contracts, physical invariants, operational incident records, and reproduction workflows.

---

## 1. Quick Reproduction Runbook

### Environment Setup
```bash
# Clone and enter repository
cd SIH_2026_real_time_voice_deepfake_detection

# Install project and dependencies via pip / pyproject.toml
pip install -e .
```

### Dataset Ingestion & Gated Verification
Parses raw ASVspoof 5 protocols, enforces stratified speaker capping, runs cryptographic leakage audits, and packages the 66,000-clip (~11.2 GiB) Kaggle bundle:
```bash
python3 src/v6/build_dataset.py \
    --datasets-root audio_deepfake_datasets \
    --out-manifests-dir v6_dataset/manifests \
    --reports-dir v6_dataset/reports \
    --flatten-audio-out v6_kaggle_export/audio \
    --export-manifests-out v6_kaggle_export/manifests
```

### Model Training (Local or Cloud Cluster)
Executes the V6 multi-stream training loop with Domain-Adversarial regularizer and channel augmentations:
```bash
# Train on local GPU / workstation
python3 src/v6/train.py \
    --manifests-dir v6_dataset/manifests \
    --out-dir v6_checkpoints \
    --epochs 12 \
    --batch-size 16 \
    --grad-accum 2 \
    --wandb
```

### Latency Benchmarking
Evaluates single-clip inference latency and throughput with GPU/MPS hardware synchronization:
```bash
python3 src/v6/benchmark_inference.py v6_checkpoints/best_detector_v6.pth --batch-size 1 --runs 50
```

### Production Serving (FastAPI Microservice)
Launches the real-time inference microservice with dependency-free LoRA execution:
```bash
# Run startup script (sets environment and binds Uvicorn to port 8000)
bash deployment/detector_service/start.sh

# Or start directly via Uvicorn
python3 -m uvicorn deployment.detector_service.main:app --host 0.0.0.0 --port 8000 --workers 1
```

### In-House Synthetic Demo Generation
Generates a 60-second voice clone demo using Chatterbox-Nano with Apple Silicon MPS float32 compatibility:
```bash
python3 demo/generate_demo_clone.py
```

---

## 2. Directory Tree Map

```text
references/
├── INDEX.md                             # Root AI navigational router (lookup dispatch table)
├── README.md                            # This human engineer operations guide
│
├── data/                                # Data layer specifications & contracts
│   ├── INDEX.md                         # Subdomain router
│   ├── asvspoof5_protocol.md            # ASVspoof 5 corpus, attack taxonomy (A01-A32), codecs (C01-C11)
│   ├── capping_and_splits.md            # 66k capping quotas, speaker round-robin, 5 audit gates
│   ├── manifests_and_schemas.md         # 10-column manifest CSV schema, dynamic path resolution
│   └── synthetic_generation.md          # Chatterbox-Nano generation, Common Voice streaming, MPS fix
│
├── pipeline/                            # Audio processing & transformations
│   ├── INDEX.md                         # Subdomain router
│   ├── audio_contract.md                # 16 kHz audio standard, loop tiling (no zero-padding), RMS gate
│   ├── frontends_and_features.md        # LogMel (forced FP32), WavLM + LoRA (layers 6-11), SincNet
│   ├── augmentations_and_codecs.md      # FFmpeg probe, real MP3/OGG, μ-law companding, bandlimiting
│   └── balanced_sampling.md             # Attack-uniform sampler, 6.25% per training generator
│
├── models/                              # Neural network architectures & training
│   ├── INDEX.md                         # Subdomain router
│   ├── architecture_multistream.md      # Multi-stream topology, BiCrossAttention, AASIST Hetero-GAT
│   ├── domain_adversarial_grl.md        # GRL formulation, per-step alpha ramp, da/attack_acc metric
│   ├── training_and_optimization.md     # 5-tier learning rates, decoupled weight decay, ~38 MB checkpoint
│   └── evolution_v1_to_v6.md            # V1-V6 genealogy, comparison matrix, autopsy of V3 failures
│
├── serving/                             # Deployment & real-time inference
│   ├── INDEX.md                         # Subdomain router
│   ├── fast_api_service.md              # FastAPI microservice API, streaming PCM endpoint, risk bands
│   ├── dependency_free_lora.md          # Native LoraLinear (no peft), two-tier checkpoint merging
│   └── latency_benchmarks.md            # Hardware latency profiles (T4/MPS/CPU), RTF analysis
│
└── incidents/                           # Operational scar tissue & defensive rules
    ├── INDEX.md                         # Subdomain router
    ├── v3_forensic_audit.md             # The V3 diagnostic paradox: 99% attack acc vs 24% VC EER
    ├── negative_invariants.md           # 12 frozen negative invariants ("Never / Do Not")
    └── operational_scar_tissue.md       # Chronological register: Symptom -> Cause -> Fix -> Rule
```

---

## 3. Four Core Principles for Contributors

1. **AI Routing Over Monoliths**: Never create monolithic single-file documentation. Reference documents must remain shallow, domain-specific, and strictly indexed.
2. **Empirical Precision**: Avoid vague recommendations. Always specify exact counts, tensor dimensions (e.g. `[B, 200, 64]`), sample rates, and decibel ranges.
3. **Enforce Negative Invariants**: Consult [incidents/negative_invariants.md](file://<REPO_ROOT>/references/incidents/negative_invariants.md) prior to introducing any change to data pipelines, model branches, or serving endpoints.
4. **Preserve Operational Scar Tissue**: When resolving a bug, silent numerical failure, or platform quirk, document it immediately in [incidents/operational_scar_tissue.md](file://<REPO_ROOT>/references/incidents/operational_scar_tissue.md).
