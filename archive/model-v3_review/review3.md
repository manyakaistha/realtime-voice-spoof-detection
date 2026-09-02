### 1. Executive Diagnosis

**Is the model actually learning?**
Yes, but it is learning shortcuts. The optimization is successful (training loss drops from 1.07 to 0.08), but the representation is flawed.

**Is it learning the intended thing?**
No. The model is learning *generator fingerprints* and *speaker identities*, not intrinsic synthesis artifacts. By perfectly minimizing the auxiliary `L_attack` objective, the network encodes "this sounds like A13" rather than "this sounds synthetic."

**Why is VC still weak?**
Voice Conversion generalization remains fundamentally broken because the V3 hypothesis—that VC introduces speaker inconsistency—is outdated. Modern VC preserves speaker identity and F0 exceptionally well. Consequently, the ECAPA and Prosody branches do not extract "spoof cues"; they extract raw speaker identity. Because `VC-DEV` evaluates *unseen speakers*, the clone branch fails completely because it overfit to the training set's speaker distribution.

**Top Findings:**

1. **The Attack Objective is Fatal to Generalization:** Achieving 98.99% attack-type accuracy is a diagnostic red flag, not a success. It forces the final embedding to linearly separate generators, penalizing the model for learning a universal "spoof" manifold.
2. **ECAPA Injects Speaker Bias:** Feeding raw speaker embeddings into a temporal Transformer allows the model to "cheat" by memorizing which training speakers belong to real vs. spoofed datasets.
3. **The Gate is Dead:** The gating mechanism remains at ~0.53 across all epochs and families. It failed to specialize.
4. **The Raw Branch Destroys Phase Information:** Applying a `MaxPool1d(4)` immediately after a 25-sample kernel at 16kHz decimates the high-frequency phase and excitation artifacts it was designed to capture.
5. **WavLM Layers are Misaligned:** LoRA is applied to deep layers (6-11), which in WavLM encode phonetic and semantic content. Audio deepfake artifacts (acoustic anomalies) live in the early layers (1-6).

---

### 2. Evidence from the Logs

* **Shortcut Memorization:** By Epoch 5, Attack-type accuracy hits 98.99%. However, `VC-DEV` EER (unseen speakers, *seen* generators) sits at 12.20% and worsens to 17.30% by Epoch 9. If the model truly understood the seen generators' spoof cues, `VC-DEV` would be near 0%. It instead memorized the training speakers associated with those generators.
* **Clone Overfitting:** `CLONE-DEV` EER reaches 0.00% by Epoch 5, while `VC-DEV` remains poor. This extreme disparity indicates the model found a trivial shortcut (likely a single generator fingerprint or dataset recording condition) for the `CLONE` set.
* **Gate Failure:** The gate logs consistently report `overall=~0.50` to `0.51` across all 9 epochs. Real samples yield `~0.57`, and CLONE yields `~0.46`. A gate value hovering around 0.5 means the network is simply averaging the branches, not dynamically switching experts.
* **Loss Imbalance:** By Epoch 4, `CE` loss is 0.0042, while `OC` loss remains at 0.0676 and `Clone` loss at 0.2246. The network essentially solved the binary classification task on the training set instantly, meaning the rest of the epochs are spent overfitting generator signatures.

---

### 3. Evidence from the Code

* **ECAPA Interpolation Synthetic Gradients:** In `CloneSpecialistBranch`, expanding 4 chunk embeddings to 200 frames via `F.interpolate(mode='linear')` creates artificial blended speaker embeddings between chunks. This is mathematically meaningless for categorical identity and destroys the discrete step-changes the Transformer is supposed to detect.
* **Raw Branch Downsampling:** In `RawWaveformEncoder`, `nn.MaxPool1d(4)` directly after the stem reduces a 64,000-sample waveform to 8,000 samples instantly. At 16kHz, this enforces a Nyquist limit of 2kHz for the rest of the residual blocks, actively discarding the 4kHz–8kHz band where neural vocoder (HiFi-GAN, MelGAN) phase artifacts reside.
* **WavLM Semantic Bias:** `LORA_LAYERS = [6, 7, 8, 9, 10, 11]`. WavLM layers >6 encode phonetics and linguistics. Fine-tuning these for anti-spoofing forces the model to ignore acoustic artifacts.
* **Gated Fusion Architecture:** `gate = torch.sigmoid(self.gate_mlp(torch.cat([aasist_emb, c], dim=-1)))`. Because both embeddings are concatenated and pushed through an MLP, and the target is a shared CE loss, there is no auxiliary penalty forcing the gate to binarize.

---

### 4. Root-Cause Tree

**Failure 1:** `VC-DEV` EER remains unacceptably high.

* **Immediate Cause:** The clone-specialist branch does not provide discriminative information for unseen speakers.
* **Deeper Cause:** The branch relies on ECAPA speaker embeddings and F0 extraction to detect VC.
* **Underlying Assumption (False):** Modern VC struggles to preserve target speaker identity and pitch. (Truth: SOTA VC matches F0 perfectly and generates highly consistent speaker embeddings; inconsistency is a feature of *2019-era* VC, not modern VC).

**Failure 2:** The model fails to generalize across generators.

* **Immediate Cause:** The main representation is clustered by generator ID rather than spoof/bonafide.
* **Deeper Cause:** The 0.1 weight on `masked_cross_entropy` for `attack_type_logits`.
* **Underlying Assumption (False):** Learning to identify the specific attack type forces the model to learn deep structural details of spoofing. (Truth: It forces the model to learn surface-level domain fingerprints, destroying generalization).

---

### 5. Research Findings

* **Self-Supervised Models for Anti-Spoofing:** *Wang et al. (2022/2023)* and ASVspoof 2021/2024 findings demonstrate that early layers of SSL models (WavLM/XLSR) contain acoustic information critical for artifact detection, while deep layers contain robust linguistic information that *hurts* anti-spoofing by introducing content bias.
* **Action:** Shift LoRA targets to layers 1–6.


* **Raw Waveform Modeling:** *RawNet2* (Tak et al.) relies explicitly on first-layer sinc-convolutions with high temporal resolution to capture sub-segmental phase distortions from neural vocoders. Aggressive early pooling destroys this.
* **Action:** Replace the 25-kernel standard Conv1d with a parameter-efficient `SincConv` and defer pooling until after the first residual blocks.


* **Domain Generalization in Deepfakes:** Recent literature (e.g., *Zhang et al., ICCV 2023*) shows that multi-class generator classification hurts unseen deepfake detection. State-of-the-art systems use Domain Adversarial Neural Networks (DANN) via Gradient Reversal Layers (GRL) to force the representation to be *generator-agnostic*.
* **Action:** Invert the `Attack` loss. Penalize the network if it can identify the generator.


* **Speaker-Disjoint Anti-Spoofing:** Research consistently shows anti-spoofing models easily collapse into speaker verification models if given the chance.
* **Action:** Completely remove the ECAPA branch. It is a fundamental liability.



---

### 6. SOTA Comparison

| Dimension | My V3 | Strong recent approaches | Assessment |
| --- | --- | --- | --- |
| **SSL backbone** | WavLM layers 6-11 + LoRA | Wav2Vec2/WavLM layers 1-6 + Linear / LoRA | **Flawed.** Focusing on semantic layers misses acoustic spoof cues. |
| **Raw waveform** | Standard Conv1d + early pool | SincConv + late pooling (RawNet2) | **Flawed.** Destroys phase/vocoder artifacts instantly. |
| **Spectral features** | LFCC 300-4000Hz | LFCC / CQT / Learnable front-end | **Outdated.** Discards high-freq bands crucial for TTS/VC detection. |
| **Speaker modeling** | ECAPA + consistency logic | Intentionally withheld from model | **Harmful.** Causes severe speaker-identity overfitting. |
| **Loss design** | CE + OCSoftmax + Attack-ID | CE + GRL (Domain Adv) / Contrastive | **Harmful.** Attack head forces fingerprint learning. |
| **Gate logic** | Dense MLP fusion | Mixture of Experts / Attentive Sum | **Ineffective.** Collapsed to 0.5 mean. |

---

### 7. Recommended V4 Architecture

**Drop the Clone-Specialist Branch entirely.** It is intellectually appealing but empirically harmful.
**Construct a streamlined, powerful V4:**

1. **WavLM Branch:** Target LoRA on layers **1 through 6** (acoustic layers). Use a learned weighted sum of these layers, not a softmax.
2. **Raw Branch (RawNet2-Lite):** Replace the standard Conv1d stem with a `SincConv` layer. Remove the immediate `MaxPool1d(4)`. Use standard 3-layer residual blocks with stride-2 to preserve phase as long as possible. Output size should match WavLM frames via striding, not linear interpolation.
3. **LFCC Branch:** Expand to 0–8000 Hz (Nyquist limit for 16kHz). High-frequency artifacts are critical for detecting neural vocoder phase issues.
4. **Fusion:** Retain the AASIST Bi-Cross-Attention graph, feeding it the unified WavLM + Raw + LFCC tensors.

---

### 8. Recommended V4 Loss

**1. Main Objective:** Binary Cross Entropy (CE).
**2. Domain Adversarial Loss (Replaces Attack Loss):** Implement a Gradient Reversal Layer (GRL) before the attack classifier.

* *Formula:* $L = L_{CE} + \lambda L_{OC} - \alpha L_{Attack}$ (where $\alpha$ ramps from 0 to 0.1 over the first 5 epochs).
* *Purpose:* Forces the final embedding to be stripped of generator-specific fingerprints, forcing the model to learn universal spoof artifacts.
**3. OCSoftmax:** Keep, but lower weight to 0.1. It shouldn't compete with CE; it should lightly structure the manifold.

---

### 9. Recommended V4 Dataset

To prevent generator and speaker memorization, you must structurally redesign the splits:

* **Train Set:** Generators A, B, C. Speakers 1-100.
* **Dev Set (Model Selection):** Generators D, E. Speakers 101-150. (This forces the selection metric to reward *unseen* generators).
* **Test Set:** Generators F, G. Speakers 151-200.
* **Hard Negatives:** Add augmented real speech (telephony noise, compression, EQ) to the real class so the model doesn't learn "clean = real, noisy = fake".

---

### 10. Recommended V4 Training Schedule

* **Optimizer:** AdamW.
* **Learning Rate:** Base $1e^{-4}$ for random weights, $1e^{-5}$ for LoRA weights. (Do not use same LR for pre-trained and random weights).
* **Epochs:** 12.
* **Batch Size:** 32 (Gradient accumulation to 64 if possible).
* **Augmentation:** Use SpecAugment (time/freq masking) on the LFCC branch and WavLM inputs to prevent localized artifact memorization. Do NOT add channel noise yet if telephony is out of scope.
* **Curriculum:** Abandon it. Present a uniform, balanced draw of all generators and families in every epoch.

---

### 11. Ablation Matrix

Execute these in exact sequence. Do not combine them.

1. **Ablation 1 (The Fingerprint Test):** Baseline V3 vs. V3 with `W_ATTACK = 0.0`.
* *Expected effect:* Attack accuracy plummets, but `VC-DEV` EER improves.


2. **Ablation 2 (The Speaker Overfit Test):** Baseline V3 vs. V3 with ECAPA branch detached (return zero tensor).
* *Expected effect:* `CLONE-DEV` gets slightly worse, `VC-DEV` improves significantly.


3. **Ablation 3 (The Acoustic Layer Test):** WavLM LoRA on 6-11 vs. WavLM LoRA on 1-6.
* *Expected effect:* Global improvement across all families.


4. **Ablation 4 (The Phase Preservation Test):** Raw branch stem `MaxPool1d(4)` removed.
* *Expected effect:* `CODEC` and `VC` EER improvement.



---

### 12. Instrumentation to add before training

Add these W&B metrics immediately to diagnose gradient flow:

1. `wandb.log({"grad_norm/attack_head": model.attack_head[0].weight.grad.norm()})`
2. `wandb.log({"grad_norm/classifier": model.classifier[0].weight.grad.norm()})`
3. `wandb.log({"grad_norm/wavlm_lora": [track average norm of LoRA A/B matrices]})`
4. `wandb.log({"embed_similarity/real_vs_spoof": [cosine sim between average real and average spoof batch embeddings]})`
*If `grad_norm/attack_head` > `grad_norm/classifier`, the model is optimizing for the wrong task.*

---

### 13. Stop/Go Criteria

* **The model is genuinely improving IF:** `val/ce_eer` drops AND `val_loss` drops concurrently.
* **VC generalization is improving IF:** `VC-DEV` (unseen speakers) drops below 5% while Attack Accuracy is *random/low*.
* **The model is overfitting IF:** `val/attack_acc` > 90% while `VC-DEV` EER plateaus.
* **The attack head is harmful IF:** Removing it (Ablation 1) improves Macro-EER on unseen datasets.

---

### 14. Final Recommendation

If I am responsible for this experiment, I am immediately discarding the `CloneSpecialistBranch` and the `L_attack` objective. The underlying hypothesis of V3 is fatally flawed because it optimizes for a 2019-era definition of voice conversion.

**Train this exact V4:**

1. **Architecture:** WavLM (LoRA layers 1-6) + LFCC (0-8000Hz) + RawNet2 (SincConv, late pool) $\rightarrow$ Bi-Cross-Attention $\rightarrow$ AASIST backend.
2. **Loss:** $L = L_{CE} + 0.1 L_{OC} + \text{GRL}(\text{Generator\_Classifier})$.
3. **Selection:** Checkpoint strictly on the average EER of **unseen** generators in the dev set, not on a capped mix of seen training data.