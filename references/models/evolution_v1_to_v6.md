# Model Architecture & Training Evolution: V1 through V6

## 1. Executive Evolutionary Chronology

The repository's model design evolved through six distinct architectural phases. Each iteration resolved technical failures and operational scar tissue identified in earlier designs.

```
V1 (Proof of Concept)
  │  • Flat script, basic spectrogram features, binary CE
  ▼
V2 (Multi-Feature Exploration)
  │  • Early fusion experiments, unconstrained feature sets
  ▼
V3 (Curriculum & Multi-Head Monolith) ──> [Forensic Audit: Fatal Flaws]
  │  • 101 KB monolithic script, ECAPA speaker consistency, attack classifier head
  │  • Fatal flaws: Attack head memorized generators (99% acc) while VC failed (24% EER);
  │    MaxPool destroyed phase; 160-d gate failed to specialize
  ▼
V4 (Modular Restructure & Early DA)
  │  • Codebase split into single-responsibility modules; early domain adversarial head
  │  • Single-pool stratified capping; cryptographic deduplication
  ▼
V5 (Chatterbox Specialist)
  │  • Modern backbone: WavLM (LoRA) + LogMel + SincNet -> BiCrossAttn -> AASIST
  │  • Deliberate overfit test on Chatterbox-Nano; shared speakers in train/dev; DA disabled
  ▼
V6 (Production ASVspoof5 Generalization)
  │  • Backbone frozen from V5; trained strictly on ASVspoof 5 canonical disjoint splits
  │  • Domain-Adversarial Head restored (DA_LAMBDA = 0.2) with per-step GRL ramp
  │  • Channel/codec augmentation added to bridge eval gap; selection on unseen dev EER
```

---

## 2. Comprehensive Multi-Version Comparison Matrix

| Architectural Feature | V1 Baseline | V2 Multi-Feat | V3 Specialist | V4 Modular | V5 Specialist | V6 Generalization (Current) |
|---|---|---|---|---|---|---|
| **Primary Objective** | Binary detection | Multi-feature test | Curriculum family routing | Modular training test | Single-generator memorization | Out-of-distribution generalization |
| **Training Corpus** | Heterogeneous small | Mixed datasets | Multi-dataset curriculum | Curated multi-source | Chatterbox + real audio | **ASVspoof 5 canonical only** |
| **Train/Dev Partitions** | Random split | Random split | Epoch manifests | Speaker-disjoint | **Speaker-overlapping** (by design)| **Disjoint across speakers, utts, attacks** |
| **Front-End Streams** | Spectrogram | Mel + MFCC | Raw + Mel + ECAPA | Raw + Mel + WavLM | WavLM + Mel + SincNet | **WavLM + Mel + SincNet** |
| **SSL Backbone** | None | None | None | WavLM-base | WavLM-base-plus (LoRA r=8) | **WavLM-base-plus (LoRA r=8)** |
| **Raw Waveform Stem** | None | None | Conv1d + MaxPool (320x) | Strided Conv1d | SincConv (k=251) + ResBlocks | **SincConv (k=251) + ResBlocks** |
| **Fusion Mechanism** | None (Single) | Concatenation | 160-d Gated Fusion | Cross-Attention | Bidirectional Cross-Attn | **Bidirectional Cross-Attn** |
| **Graph Backend** | None | None | AASIST-style (partial) | AASIST Backend | AASIST Hetero-GAT (160-d) | **AASIST Hetero-GAT (160-d)** |
| **Auxiliary Head** | None | None | Attack-Classifier (0.1 wt)| Early GRL | **None** (`DA_LAMBDA = 0`) | **GRL Discriminator** (`DA_LAMBDA = 0.2`) |
| **Channel Augmentation**| None | None | None | Basic noise | Basic noise | **FFmpeg codecs + μ-law + bandlimiting**|
| **Checkpoint Size** | ~15 MB | ~25 MB | ~180 MB | ~410 MB | ~38 MB (Trainable delta) | **~38.4 MB (Trainable delta)** |

---

## 3. Deep Architectural Autopsy of V3

`legacy/v3/model_trainer-v3.py` (101 KB monolith) represented the peak complexity of early multi-branch attempts. Its forensic audit in `archive/model-v3_review/` revealed core architectural failures:

### Failure 1: The Broken Speaker Consistency Assumption
- **V3 Implementation**: Injected a 7-dimensional speaker consistency vector extracted by comparing ECAPA-TDNN embeddings across four 1.0s chunks.
- **The Core Flaw**: High-quality modern voice conversion (e.g. StarGAN-ZSVC, Seed-VC) and zero-shot voice cloning are mathematically designed to **preserve target speaker identity across the entire utterance**. Genuine speech has high consistency; modern deepfakes also have high consistency. The feature was useless precisely against the strongest attacks.

### Failure 2: The Attack-Classification Trap
- **V3 Implementation**: Placed an auxiliary classifier head over the fused embedding to predict attack types (`TTS`, `CLONE`, `VC`, `CODEC`).
- **The Result**: Attack accuracy hit **98.99% by Epoch 5**, while VC validation EER degraded from 10.4% to 20.3%. The network learned to classify generator identities rather than detecting synthesis artifacts.

### Failure 3: Phase Annihilation via MaxPool
- **V3 Implementation**: Raw waveform stem downsampled 64,000 samples by 320x using `MaxPool1d(4)` and aggressive pooling.
- **The Result**: Max pooling destroyed fine-grained phase coherence, harmonic phase alignment, and vocoder excitation periodicity, rendering the raw branch redundant with log-Mel.

---

## 4. The V5 vs. V6 Divergence

V5 (`src/v5/`) established the stable three-branch backbone (WavLM + LoRA, LogMel, SincNet with strided convs, and AASIST). However, V5 was explicitly designed to test memorization:
- **Corpus**: Chatterbox synthetic speech paired with real audio.
- **Split Strategy**: Train and dev shared speakers by design.
- **Domain Adversarial Head**: Switched off (`DA_LAMBDA = 0`) because V5 deliberately aimed to capture Chatterbox's exact vocoder fingerprint.

V6 (`src/v6/`) repurposed the V5 backbone to solve **true zero-shot generalization**:
- Switched corpus strictly to ASVspoof 5 canonical partitions.
- Reactivated the Domain-Adversarial Head with a 3-epoch GRL ramp to systematically purge generator fingerprints.
- Introduced channel and telephony codec augmentations to bridge the gap to ASVspoof 5's C01–C11 evaluation partition.
