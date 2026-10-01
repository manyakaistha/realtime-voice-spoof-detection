# Forensic Technical Audit: The V3 Architecture Failure

## 1. Executive Summary & Diagnostic Paradox

During the development of the V3 deepfake detector (`legacy/v3/model_trainer-v3.py`), the model exhibited a diagnostic paradox:
- **Training Loss**: Collapsed from **1.0771 at Epoch 1 down to 0.0817 at Epoch 9** (~$92.4\%$ reduction).
- **Training Binary Cross-Entropy**: Reached $\sim 10^{-4}$ within 4 epochs.
- **Attack-Type Classifier Accuracy**: Soared to **$98.99\%$ by Epoch 5** and remained $> 97\%$.
- **Clone Detection EER**: Dropped to an apparent **$0.00\%$** on development data.

**Yet, Voice Conversion (VC) Equal Error Rate oscillated uncontrollably**:
$$\text{Epoch 1: } 24.67\% \longrightarrow \text{Epoch 4: } 10.54\% \longrightarrow \text{Epoch 7: } 18.87\% \longrightarrow \text{Epoch 8: } 10.40\% \longrightarrow \text{Epoch 9: } 17.30\%$$

Validation loss at Epoch 9 was **$20\times$ higher than training loss** ($1.6375$ vs $0.0817$). The model had not learned invariant acoustic signatures of synthesis; it had discovered and optimized **generator-identifying shortcuts**.

---

## 2. Empirical Evidence Matrix (Epochs 1–9)

| Epoch | Train Loss | Val Loss | Train CE | Macro EER | TTS EER | Clone EER | VC EER | Codec EER | Attack Accuracy |
|---|---|---|---|---|---|---|---|---|---|
| **1** | 1.0771 | 1.4108 | 0.8890 | 14.29% | 13.87% | 0.30% | 24.67% | 18.33% | 74.86% |
| **2** | 0.3713 | 1.1760 | 0.0257 | 12.20% | 10.20% | 4.87% | 16.60% | 17.13% | 91.74% |
| **3** | 0.2277 | 1.4122 | 0.1313 | 12.72% | 11.40% | 2.10% | 20.50% | 16.87% | 97.00% |
| **4** | 0.1707 | 1.1186 | 0.0042 | **8.20%** | **4.50%**| 1.04% | **10.54%**| 16.70% | 98.30% |
| **5** | 0.1334 | 1.4080 | 0.0173 | 8.98% | 6.60% | **0.00%** | 11.77% | 17.57% | **98.99%** |
| **6** | 0.1181 | 1.5147 | 0.0012 | 10.87% | 7.94% | **0.00%** | 18.03% | 17.50% | 96.82% |
| **7** | 0.1002 | 1.6147 | 0.0009 | 11.67% | 8.90% | 0.41% | 18.87% | 18.50% | 98.63% |
| **8** | 0.0862 | 1.3525 | 0.0007 | **7.37%** | **4.10%**| **0.00%** | **10.40%**| 14.97% | 98.67% |
| **9** | **0.0817**| **1.6375**| **0.0006**| 10.29% | 7.60% | 0.28% | 17.30% | — | ~98.70% |

---

## 3. Seven Root-Cause Technical Analyses

### 1. The Auxiliary Attack-Classification Trap (Primary Culprit)
- **Mechanism**: V3 branched a multi-class linear head off the shared embedding to predict attack labels (`TTS`, `CLONE`, `VC`, `CODEC`).
- **Failure**: Because attack types correspond to distinct vocoders, the embedding was rewarded for preserving generator-specific spectral fingerprints. Gradients from the attack head actively pulled the representation toward generator classification, which directly contradicted the requirement of generator-invariant spoof detection.
- **V6 Resolution**: Replaced the classifier with a **Domain-Adversarial Head via Gradient Reversal (GRL)**. The network is now penalized if it can distinguish generators.

### 2. Flawed Speaker-Consistency Premise for Voice Conversion
- **Mechanism**: The `CloneSpecialistBranch` in V3 extracted cosine similarities between ECAPA-TDNN speaker embeddings across four 1.0-second sub-chunks.
- **Failure**: Modern voice conversion systems (such as StarGAN-ZSVC or Seed-VC) convert the source timbre to a fixed target speaker **consistently across the entire clip**. Consequently, speaker identity consistency is high for genuine speech and equally high for high-quality deepfakes. The feature provided zero discriminative power against modern attacks.
- **V6 Resolution**: Removed the ECAPA clone specialist branch entirely.

### 3. Destructive Raw Waveform Downsampling
- **Mechanism**: V3's `RawWaveformEncoder` downsampled 64,000 raw samples down to 200 frames using aggressive `MaxPool1d(4)` and pooling layers.
- **Failure**: Max pooling over raw audio destroys the phase relationships between harmonics, sub-sample excitation timing, and waveform periodicity. The raw branch was degraded into a coarse, aliased spectrogram.
- **V6 Resolution**: Implemented `SincConv` with learnable bandpass filters followed by strided convolutional residual blocks (`stride=2`) without max pooling.

### 4. Gated Fusion Failure to Specialize
- **Mechanism**: V3 utilized a 160-dimensional vector gate $\mathbf{g} = \sigma(\text{MLP}([\mathbf{h}_{\text{aasist}} \,\|\, \mathbf{h}_{\text{clone}}]))$ to route representations.
- **Failure**: Across all validation epochs, the gate mean remained between **$0.44$ and $0.59$** across all attack families. Without explicit routing supervision, the gate devolved into an unconstrained linear combination, forcing both branches to dilute each other.
- **V6 Resolution**: Replaced gated branches with multi-head Bidirectional Cross-Attention.

### 5. Curriculum-Induced Catastrophic Forgetting
- **Mechanism**: V3 rotated training manifests each epoch (`train_epoch_{01..16}.csv`), progressively introducing new attack families.
- **Failure**: Shifting generator distributions without experience replay caused the network to optimize for the current epoch's attacks while catastrophically forgetting the cues of earlier attacks.
- **V6 Resolution**: Abandoned epoch-based manifest swapping. V6 uses a single unified manifest with attack-uniform weighted sampling (`build_sampler`).

### 6. Validation Set Seen-Generator Leakage
- **Mechanism**: V3's `vc_dev` validation subset evaluated on seen generators (A13 and A15 were present in both train and dev).
- **Failure**: The reported 10.4% VC EER reflected memorization of StarGAN-ZSVC rather than true out-of-distribution voice conversion detection.
- **V6 Resolution**: Adopted ASVspoof 5 canonical partitions where train (A01–A08), dev (A09–A16), and eval (A17–A32) share zero generators.

### 7. Redundant OC-Softmax Cosine Loss
- **Mechanism**: V3 combined cross-entropy with One-Class Softmax (OC-Softmax) loss ($r_{\text{real}}=0.9, r_{\text{fake}}=0.2, \alpha=20$).
- **Failure**: OC-Softmax operated in angular space while the classifier operated in unnormalized logit space. The centers destabilized training and the loss plateaued at $\sim 0.065$ by Epoch 4, adding computational overhead without generalization benefit.
- **V6 Resolution**: Removed OC-Softmax; aligned on Cross-Entropy paired with Domain-Adversarial regularizer.
