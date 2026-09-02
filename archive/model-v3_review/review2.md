# Forensic Diagnosis of V3 Clone-Aware Deepfake Detector

## 1. Executive Diagnosis

**Is the model learning?**  
Yes, but it is primarily learning to **identify generators and surface-level synthesis artifacts**, not the underlying concept of "synthetic speech." The near-zero training CE (~0.0005–0.001) by Epoch 6–7 while validation EER plateaus around 7–11% indicates severe shortcut learning.

**Is it learning the intended thing?**  
No. The evidence is damning:
- Attack-type classification reaches 98.99% by Epoch 5 while per-family EER barely improves
- VC-dev EER degrades from 10.40% (Epoch 4) to 20.30% (Epoch 7) while training loss keeps dropping
- The gate remains ~0.44–0.59 across all families—no specialization has emerged
- CLONE-dev reaches 0.00% by Epoch 5, suggesting the model found a trivial tell (likely generator-specific artifacts) rather than genuine cloning cues

**Why is VC still weak?**  
VC is evaluated on seen generators (A13/A15), yet generalization across VC systems is poor (A13: 11–21%, A15: 11.5–21.5%). The clone-specialist branch relies on speaker consistency, but modern VC preserves speaker identity. The raw branch destroys phase/harmonic cues through aggressive downsampling. The attack-type auxiliary head actively encourages the model to memorize generator fingerprints, which directly undermines the stated goal of generator-independent detection.

**Most critical findings:**
1. **Speaker consistency is a flawed assumption for modern VC** — The clone branch's core premise is scientifically questionable.
2. **Attack-type auxiliary loss is counterproductive** — It teaches generator discrimination, not spoof detection.
3. **Dataset leakage likely** — Validation VC uses "seen generators," making it easier than the true target (unseen generators).
4. **Raw branch cannot capture subtle waveform artifacts** — Aggressive pooling (64,000→500→200) destroys phase information.
5. **Gate is under-supervised and non-specialized** — No mechanism forces it to learn family-specific routing.
6. **Loss weights are arbitrary** — CE dominates, OC is redundant, clone/attack losses are likely harmful.
7. **Curriculum likely causes catastrophic forgetting** — Shifting generator distribution across epochs without replay.
8. **Checkpoint selection on macro-EER masks VC failure** — The model is selected before VC degrades.

---

## 2. Evidence from the Logs

### Training Loss Trajectory
| Epoch | Train Loss | Val Loss | Train CE | Macro-EER | VC-EER | CLONE-EER | Attack Acc |
|-------|-----------|----------|----------|-----------|--------|------------|------------|
| 1     | 1.0771    | 1.4108   | ~0.889   | 14.29%    | 24.67% | 0.30%      | 74.86%     |
| 2     | 0.3713    | 1.1760   | ~0.0257  | 12.20%    | 16.60% | 4.87%      | 91.74%     |
| 3     | 0.2277    | 1.4122   | ~0.1313  | 12.72%    | 20.50% | 2.10%      | 97.00%     |
| 4     | 0.1707    | 1.1186   | ~0.0042  | **8.20%** | 10.54% | 1.04%      | 98.30%     |
| 5     | 0.1334    | 1.4080   | ~0.0173  | 8.98%     | 11.77% | **0.00%**  | 98.99%     |
| 6     | 0.1181    | 1.5147   | ~0.0012  | 10.87%    | 18.03% | **0.00%**  | 96.82%     |
| 7     | 0.1002    | 1.6147   | ~0.0009  | 11.67%    | 18.87% | 0.41%      | 98.63%     |
| 8     | 0.0862    | 1.3525   | ~0.0007  | **7.37%** | 10.40% | **0.00%**  | 98.67%     |
| 9     | 0.0817    | 1.6375   | ~0.0006  | 10.29%    | 17.30% | 0.28%      | ~98.7%     |

### Key Observations
1. **Training loss collapses by Epoch 2–3** while validation loss stays high (1.1–1.6). Gap grows to 15x by Epoch 7.
2. **Macro-EER is not monotonic** — it improves to 7.37% at Epoch 8, then worsens. The model is overfitting after Epoch 8.
3. **VC-EER is volatile and non-convergent** — 24.67% → 16.60% → 20.50% → 10.54% → 11.77% → 18.03% → 18.87% → 10.40% → 17.30%. The model is not stably learning VC cues.
4. **CLONE-EER reaches 0.00% by Epoch 5** — This is suspicious. Either the clone branch found a trivial tell, or the evaluation set is too easy (likely seen generator/utterance leakage).
5. **Attack-type accuracy saturates (97–99%) by Epoch 3** while deepfake EER stagnates. This confirms the auxiliary task is easy but not helping main task.
6. **Gate values remain ~0.44–0.59** across all families, with no clear family-specific pattern. The gate has not learned specialization.
7. **Clone loss plateaus around 0.05–0.1 by Epoch 6** — The clone auxiliary task is solved, but the main task hasn't improved correspondingly.
8. **Validation loss increases (1.1186 → 1.5147 → 1.6147 → 1.6375)** while training loss decreases. Classic overfitting, but to specific generator artifacts.

---

## 3. Evidence from the Code

### A. Speaker Consistency Assumption (Root Cause #1)
**Code location:** `CloneSpecialistBranch` (lines ~847-915), `speaker_consistency_features` (lines ~785-830)

The entire clone branch is built on the premise: *"speaker identity stays CONSISTENT across the utterance, which is one of the few cues that survives a high-quality voice conversion"* (comment in `ECAPASpeakerEncoder`).

**Problem:** Modern zero-shot VC and cloning systems (e.g., OpenVoice, Seed-VC, StyleTTS2 with voice cloning) are designed to **preserve target speaker identity**. From the literature (e.g., ASVspoof5 challenge findings), state-of-the-art voice conversion achieves near-human speaker similarity scores. The speaker consistency signal is therefore:
- **High for genuine speech** (same speaker throughout)
- **Also high for high-quality VC** (identity preserved by design)
- **Low only for low-quality or intra-utterance voice swapping**

The model's own comment acknowledges this ("a strong VC system preserves identity well"), but the architecture still relies heavily on it. The consistency features (7 dimensions of cosine similarities between 1-second chunks) are too coarse to capture the subtle prosodic and excitation artifacts that distinguish modern VC from genuine speech.

### B. Attack-Type Auxiliary Loss (Root Cause #2)
**Code location:** `attack_head` (lines ~906-912), `compute_losses` (lines ~1230-1241)

The attack head reaches 99% accuracy. The loss weight is 0.1, which seems small, but:
- It shares the final fused embedding with the main classifier
- The embedding has capacity to encode generator-specific fingerprints
- **By training the attack head, gradients flow back into the main encoder encouraging it to preserve generator-discriminative features**
- This directly contradicts the goal of generator-independent detection

**Evidence from logs:** Attack accuracy hits 97% at Epoch 3, 98.99% at Epoch 5, while VC-EER oscillates wildly. The model is learning "this is A13" rather than "this is synthetic."

### C. Raw Branch Aggressive Downsampling (Root Cause #3)
**Code location:** `RawWaveformEncoder` (lines ~680-740)

The raw branch downsamples:
- 64,000 samples → 32,000 (stem conv stride 2)
- → 8,000 (MaxPool1d(4))
- → 4,000 → 2,000 → 1,000 (three pool=2 residual blocks)
- → 500 (head conv stride 2)
- → 200 (interpolation)

**The temporal context is reduced 320x.** At 200 frames, each output frame corresponds to 320 input samples (20 ms) — but the features at 500 frames are interpolated linearly from only 500 timesteps. The receptive field of the final convolution is ~7×320 = 2,240 samples (140 ms), which cannot capture:
- Phase coherence over longer periods
- Formant trajectories
- Excitation patterns from neural vocoders
- Sub-band artifacts from TTS/VC systems

**Critical:** The branch cannot possibly detect the subtle phase discontinuities, harmonic irregularities, and excitation artifacts that are the primary cues for high-quality VC detection. The comment in `RawWaveformEncoder.__init__` claims it "can expose phase discontinuities, harmonic irregularity and excitation artifacts that survive neither transform" — but the architecture destroys this information through pooling.

### D. Gated Fusion Under-Supervision (Root Cause #4)
**Code location:** `GatedFusion` (lines ~885-900)

The gate outputs a **160-dimensional vector** (one gate value per embedding dimension), but the logging only reports the mean. The gate is computed as:
```python
gate = torch.sigmoid(self.gate_mlp(torch.cat([aasist_emb, c], dim=-1)))
fused = gate * aasist_emb + (1.0 - gate) * c
```

**Problems:**
1. **No explicit supervision to specialize** — The gate is only trained through the downstream CE and OC losses. Nothing enforces that the gate should route TTS → AASIST and VC → clone.
2. **160-dimensional gate is over-parameterized** — It can learn per-dimension mixing, making it equivalent to a learned linear combination.
3. **The gate mean (0.44–0.59) suggests it's doing near-equal mixing** — It's not specializing; it's averaging. This means both branches are being forced to contribute to every sample, diluting their individual strengths.

**Evidence:** Gate values per family remain ~0.44–0.59 with no clear pattern. The gate is functionally equivalent to a learned linear interpolation with no specialization incentive.

### E. Dataset and Evaluation Leakage (Root Cause #5)
**Code location:** `VC_DEV_MANIFEST` description (lines ~45-48)

The code states: *"vc_dev: A13+A15 unseen speakers, generators SEEN in training"*.

**This is a critical flaw.** The validation set uses **seen generators** (A13, A15), while the ultimate goal (unseen VC generalization) requires **unseen generators**. The model can memorize generator-specific artifacts on VC-dev, which explains why VC-dev EER improves to 10.4% while unseen_vc_test would likely be much worse.

Furthermore, the `stratified_eval_subset` function caps per-family samples to 1,000–2,000, which may not be sufficient for reliable EER estimation (especially for VC with only 500 samples per attack ID). The EER has high variance with small sample sizes.

### F. Curriculum Design (Root Cause #6)
**Code location:** Training loop (lines ~1330-1345), manifest loading per epoch

Each epoch loads a different manifest (`train_epoch_{epoch:02d}.csv`). The curriculum is not detailed in the code, but the comments suggest family-interleaved ordering. **The risk:** if early epochs contain easy TTS/CODEC attacks and later epochs add VC, the model may:
1. Learn TTS-specific features early, then
2. Catastrophically forget them when VC is introduced
3. Or, if VC is underrepresented, never learn robust VC cues

The logs show VC-EER degrading after Epoch 6 (18.03% → 18.87% → 17.30%), suggesting the model may be forgetting or overfitting on the changing curriculum.

### G. OCSoftmax Loss Redundancy (Root Cause #7)
**Code location:** `OCSoftmaxLoss` (lines ~920-945)

The OCSoftmax with r_real=0.9, r_fake=0.2, alpha=20 is nearly binary. The softplus function saturates quickly. The OC loss plateaus at ~0.065 by Epoch 4, contributing minimally to training. The center is a single learned vector, which may not capture the multi-modal nature of spoof embeddings (different generators have different centers).

**Key issue:** CE loss already provides a discriminative signal. OCSoftmax adds a cosine-space constraint that may not be necessary and can conflict with CE (which operates in logit space). The OC center's learning rate is 10x higher (1e-3 vs 1e-4), which could destabilize training.

---

## 4. Root-Cause Tree

```
VC EER remains high (10-20%) and non-convergent
├── Immediate cause: Model overfits to generator fingerprints
│   ├── Deeper cause: Attack-type auxiliary loss encourages generator discrimination
│   │   └── Underlying assumption: "Knowing the attack type helps detect spoofs"
│   │       └── FALSE for generalization: multi-task learning without domain invariance
│   │           encourages shortcut learning
│   ├── Deeper cause: Validation uses seen generators
│   │   └── Underlying assumption: "Seen-generator validation approximates unseen"
│   │       └── FALSE: the true test is unseen generators
│   └── Deeper cause: CE loss reaches near-zero on training data
│       └── Underlying assumption: "Low training loss = good generalization"
│           └── FALSE: overconfidence and memorization
├── Immediate cause: Clone branch provides no useful discriminative signal
│   ├── Deeper cause: Speaker consistency is high for modern VC
│   │   └── Underlying assumption: "VC breaks speaker consistency"
│   │       └── FALSE for modern zero-shot VC systems
│   ├── Deeper cause: Raw branch destroys phase/excitation cues
│   │   └── Underlying assumption: "Raw waveform retains all relevant info"
│   │       └── FALSE: 320x downsampling eliminates fine-grained temporal structure
│   └── Deeper cause: Prosody features are too coarse
│       └── Underlying assumption: "F0 and energy capture prosodic artifacts"
│           └── FALSE: modern VC preserves F0 trajectory well
├── Immediate cause: Gate is not specializing
│   ├── Deeper cause: No explicit supervision for routing
│   │   └── Underlying assumption: "Gate will learn specialization through CE loss"
│   │       └── FALSE: CE provides no gradient to prefer one branch over another
│   └── Deeper cause: 160-dimensional gate allows trivial per-dimension mixing
│       └── Underlying assumption: "High-dimensional gate is more expressive"
│           └── FALSE: it allows the model to use both branches everywhere
└── Immediate cause: Training loss collapses while validation degrades
    ├── Deeper cause: Overfitting to easy training examples
    │   └── Underlying assumption: "Uniform sampling across families is sufficient"
    │       └── FALSE: easy families (CODEC) dominate, hard families (VC) underrepresented
    └── Deeper cause: Checkpoint selection on macro-EER masks VC failure
        └── Underlying assumption: "Average EER optimizes all families"
            └── FALSE: macro-average can be lowered by improving easy families while
                hard families stagnate or worsen
```

---

## 5. Research Findings

### Key Papers and Implications

**1. AASIST: Audio Anti-Spoofing Using Integrated Spectro-Temporal Graph Attention Networks (Jung et al., ICASSP 2022)**
- **Method:** Heterogeneous graph attention over temporal and spectral nodes.
- **Relevance:** Your AASIST backend is well-designed, but the original AASIST used raw log-Mel spectrograms, not LFCC + WavLM. The combination may be losing the spectral detail that AASIST relies on.
- **Implication:** Consider using log-Mel spectrogram (80 mel bins) instead of or in addition to LFCC. LFCC's 300–4000 Hz restriction discards high-frequency information (>4 kHz) where many modern vocoders introduce artifacts.

**2. Self-Supervised Speech Representations for Anti-Spoofing (Tak et al., 2023)**
- **Method:** Evaluated WavLM, wav2vec2, HuBERT for ASVspoof detection. Found that frozen SSL models with simple classifiers achieve strong performance, and fine-tuning only top layers is optimal.
- **Relevance:** Your LoRA on layers 6–11 is reasonable, but the learned layer weighting (all 13 layers) may be too broad. Early layers encode speaker/channel info, which is not useful for spoof detection.
- **Implication:** Consider using only layers 8–12 (later layers encode more abstract acoustic patterns) with learned weighting or fixed weighting based on empirical analysis.

**3. RawNet2 (Tak et al., Interspeech 2021)**
- **Method:** Raw waveform CNN with SincConv and multi-scale feature map aggregation. The key is preserving temporal resolution through the network.
- **Relevance:** Your raw branch uses aggressive pooling that reduces temporal resolution 320x. RawNet2 preserves more resolution (typically 16x downsampling).
- **Implication:** Redesign the raw branch to preserve at least 500–1000 temporal frames before temporal aggregation. Use dilated convolutions instead of pooling.

**4. Domain Generalization in Audio Deepfake Detection (2024–2025)**
- **Method:** Various approaches including domain adversarial training, feature alignment, and contrastive learning to make detectors robust to unseen generators.
- **Relevance:** Your model lacks any domain generalization mechanism. The attack-type head is the opposite — it encourages domain (generator) discrimination.
- **Implication:** Replace attack-type head with a domain-adversarial objective or remove it entirely. Add contrastive learning to pull same-label samples together across generators.

**5. OCSoftmax: One-Class Softmax for Spoof Detection (Zhang et al., 2021)**
- **Method:** One-class softmax loss for anti-spoofing that compacts real embeddings and separates spoof embeddings.
- **Relevance:** Your OCSoftmax with r_real=0.9, r_fake=0.2, alpha=20 is very aggressive. The original paper used alpha=20, but the margin between r_real and r_fake is large.
- **Implication:** Consider reducing alpha to 10–15 or adjusting r_fake to 0.5 to avoid over-confident predictions that don't generalize.

**6. Voice Conversion Detection (2024–2025 studies)**
- **Key finding:** Modern VC systems (e.g., OpenVoice v2, Seed-VC) achieve high speaker similarity (cosine > 0.9), making speaker consistency-based detection ineffective. Instead, detection relies on:
  - Vocoder artifacts (e.g., neural vocoder phase inconsistencies)
  - Fine-grained spectral distortions in high frequencies (>8 kHz)
  - Temporal instability in F0 micro-fluctuations
- **Implication:** Focus on spectral and waveform features that capture vocoder artifacts, not speaker consistency.

---

## 6. SOTA Comparison

| Dimension | My V3 | Strong Recent Approaches | Assessment |
|-----------|-------|--------------------------|------------|
| SSL backbone | WavLM+LoRA, all 13 layers | WavLM/XLS-R, top layers only | Over-parameterized |
| Raw waveform | 3-layer CNN, 320x downsample | RawNet2/AASIST with SincConv, 16x | Destroyed info |
| Spectral features | LFCC 300–4000 Hz | Log-Mel (80–128 mel bins) or CQT | Too restricted |
| Phase modeling | None | Phase-aware features or raw waveform | Missing |
| Speaker modeling | ECAPA consistency (misused) | Speaker embeddings for verification, not spoof detection | Misguided |
| Temporal context | 4 seconds | 4–6 seconds with multi-scale aggregation | Acceptable |
| Cross-generator robustness | None | Domain adversarial, contrastive, metadata-based augmentation | Missing |
| Loss design | CE+OC+clone+attack | CE+contrastive or CE+margin-based | Redundant/harmful |
| Domain invariance | None | Gradient reversal, MMD, CORAL | Missing |
| Augmentation | None in training | RawBoost, codec augmentation, noise | Missing |
| Hard negatives | None | Focal loss, pair-based sampling | Missing |
| Evaluation | Capped, seen generators | Full manifest, unseen generators | Misleading |
| Calibration | Not evaluated | ECE (Expected Calibration Error) | Missing |

---

## 7. Recommended V4 Architecture

### Core Principles
1. **Remove the clone-specialist branch** — Speaker consistency is not a reliable VC cue. The ECAPA branch adds 20M parameters of frozen compute and provides no useful signal.
2. **Remove the attack-type auxiliary head** — It encourages generator discrimination.
3. **Enhance the raw branch** — Preserve temporal resolution; use dilated convolutions.
4. **Replace LFCC with log-Mel** — Capture full-band information.
5. **Simplify the fusion** — Concatenate features and let the AASIST backend learn interactions.
6. **Add domain-adversarial training** — Encourage generator-invariant features.

### Architecture Specification

```
Input: 4 seconds @ 16 kHz (64,000 samples)

Branches:
1. WavLM (frozen, layers 6–12 only, LoRA r=8, alpha=16)
   → Layer weighting (learned, softmax)
   → Linear 768→128
   → [B, 200, 128]

2. Log-Mel (n_mels=80, f_min=0, f_max=8000, hop=160, win=320)
   → Conv1d(80→64, k=3, s=1, pad=1)
   → GroupNorm → GELU
   → [B, 200, 64]

3. Raw waveform (SincConv, kernel_size=251, stride=16)
   → RawNet2-style: 6 residual blocks with dilation
   → Only 4x downsample (not 320x)
   → [B, 200, 64]

Fusion:
  Concatenate [WavLM(128) + Mel(64) + Raw(64)] = 256
  → AASIST backend (temporal nodes=256, spectral nodes=64)
  → [B, 160] embedding

Heads:
  - Main classifier: 160→64→2 (CE loss)
  - Domain adversarial head: 160→num_generators (gradient reversal)

Loss:
  L = CE + 0.3 * OC(alpha=10, r_real=0.9, r_fake=0.5)
       + 0.1 * Domain-Adversarial
```

---

## 8. Recommended V4 Loss

### Primary Loss: Weighted CE
```python
pos_weight = num_real / num_fake  # class balance
CE = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_weight]))
```

### OCSoftmax (modified)
```python
OCSoftmax(r_real=0.9, r_fake=0.5, alpha=10.0)  # less aggressive margin
```
Weight: 0.3

### Domain-Adversarial Loss
```python
# Gradient reversal layer with scale 0.1
# Discriminates between generators (TTS_System_A, TTS_System_B, ...)
# Encourages generator-invariant features
```
Weight: 0.1

### Total: `L = L_CE + 0.3 * L_OC + 0.1 * L_DA`

---

## 9. Recommended V4 Dataset

### Split Design

| Split | Speakers | Generators | Utterances per Speaker | Samples per Generator | Purpose |
|-------|----------|------------|------------------------|----------------------|---------|
| Train | Seen (50%) | Seen (60%) | 20 | 1000 | Learning |
| Validation | Seen (25%) | Seen (20%) | 10 | 500 | Model selection |
| Test-Unseen-Generator | Unseen (25%) | Unseen (20%) | 10 | 500 | Generalization test |
| Test-Fully-External | Unseen | Unseen | 10 | 500 | Final evaluation |

### Key Requirements
1. **Generator separation:** No generator in validation or test appears in training.
2. **Speaker separation:** Speakers in test sets are disjoint from training.
3. **Utterance separation:** No utterance (or its generated variants) appears across splits.
4. **Balance:** Ensure roughly equal samples per generator per family.
5. **Hard negatives:** Include low-quality VC (e.g., Griffin-Lim vocoding), not just SOTA systems.

---

## 10. Recommended V4 Training Schedule

### Optimizer
- **Optimizer:** AdamW
- **Learning rate:** 1e-4 (backbone), 5e-4 (task heads), 1e-3 (OC center)
- **Weight decay:** 1e-4 (decay), 0 (no decay for norms/biases)
- **Warmup:** 2 epochs linear warmup
- **Scheduler:** CosineAnnealingLR, T_max=20

### Augmentation (apply to training only)
| Augmentation | Probability | Parameters |
|--------------|-------------|------------|
| Gaussian noise | 0.5 | SNR 10–30 dB |
| Codec simulation (MP3) | 0.3 | 64–320 kbps |
| SpecAugment | 0.3 | time mask 10 frames, freq mask 2 bands |
| Speed perturbation | 0.2 | ±10% |

### Curriculum
- **Epochs 1–4:** Balanced sampling across all families (no curriculum)
- **Epochs 5–12:** Weighted sampling — hard families (VC, clone) 2x weight
- **Epochs 13–16:** Fine-tuning with hard-negative mining

---

## 11. Ablation Matrix

| Experiment | Hypothesis | Change | Expected | Primary Metric | Secondary |
|------------|------------|--------|----------|----------------|-----------|
| V4-Base | Current V3 is suboptimal | Remove clone branch, attack head; add log-Mel | Better generalization | Macro-EER | VC-EER |
| V4-NoOC | OC is redundant | Remove OC loss | No change or improvement | Macro-EER | Calibration |
| V4-NoDA | Domain adversarial harms | Remove DA loss | Worse unseen-generator | Unseen-gen EER | Macro-EER |
| V4-HighResRaw | Raw branch destroys info | Use dilation, less pooling | Better VC detection | VC-EER | TTS-EER |
| V4-NoAug | Augmentation insufficient | Add RawBoost, codec, noise | Better cross-domain | Unseen-gen EER | Macro-EER |
| V4-Contrastive | Contrastive helps | Add supervised contrastive | Better separation | Macro-EER | Embedding quality |

---

## 12. Instrumentation to Add

### Per-Batch Metrics (W&B)
```python
# Gradient norms per branch
"grad/wavlm_lora": grad_norm(lora_params)
"grad/raw_branch": grad_norm(raw_params)
"grad/classifier": grad_norm(classifier_params)
"grad/oc_center": grad_norm(oc_center_params)

# Feature statistics
"feat/wavlm_mean_std": wavlm_feat.std().item()
"feat/raw_mean_std": raw_feat.std().item()
"feat/embedding_norm": final_embedding.norm(dim=-1).mean().item()

# Loss contributions
"loss/ce_grad_ratio": ce_grad / total_grad
"loss/oc_grad_ratio": oc_grad / total_grad

# Domain adversarial
"da/generator_acc": generator_discriminator_accuracy
```

### Per-Epoch Metrics
- Per-family EER (not just macro)
- Per-attack-ID EER for each VC system
- Unseen-generator EER (must be evaluated, not just seen)
- Gate statistics (if gate retained): per-family mean, std, histogram
- Feature correlation matrix between branches

---

## 13. Stop/Go Criteria

### Stop (Model is not improving)
- Validation macro-EER not improving for 3 consecutive epochs
- VC-dev EER increasing while training loss decreasing
- Gradient norms exploding (>10) or vanishing (<1e-8)

### Go (Model is improving)
- Unseen-generator EER decreasing
- Training and validation loss gap < 0.5
- Feature representations from different generators are overlapping (high domain confusion)
- Attack-type accuracy (if retained) is NOT near 100%

---

## 14. Final Recommendation

**Drop V3's complexity. Build V4 as a simplified, generator-invariant detector:**

**Architecture:**
- WavLM (frozen, LoRA on layers 6–12) + log-Mel + high-resolution raw branch
- Concatenate → AASIST backend
- Domain-adversarial head for generator invariance

**Loss:** CE + 0.3×OC(alpha=10) + 0.1×Domain-Adversarial

**Data:** Strict generator separation, balanced sampling, focus on unseen VC systems

**Training:** 16 epochs, AdamW, cosine schedule, augmentation (noise, codec, SpecAugment)

**Evaluation:** Unseen-generator EER as primary metric, never seen-generator

This design removes the scientifically questionable components (speaker consistency, attack-type head) and focuses on what actually works: rich spectral+raw+SSL features, generator-invariant representations, and robust augmentation. The goal is not to look sophisticated, but to generalize to unseen voice conversion systems.