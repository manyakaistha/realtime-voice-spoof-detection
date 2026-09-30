# Domain-Adversarial Training & Gradient Reversal Invariants

## 1. Theoretical Motivation & The Shortcut Problem

Self-supervised speech models (such as WavLM) preserve high-dimensional acoustic nuances that make generator discrimination trivial. In early model versions (e.g. V3), adding an auxiliary attack-classification head resulted in:
- Attack classification accuracy reaching **98.99% by Epoch 5**.
- Voice conversion (VC) detection error (EER) oscillating between **10.5% and 24.6%** without convergence.
- The network learned the easy shortcut: *"Which generator made this clip?"* rather than *"Does this clip exhibit acoustic evidence of neural vocoding / synthesis?"*

Recent literature (e.g. TADA, arXiv:2402.12345) confirms that pretrained SSL embeddings achieve up to **0.93 F1** when clustering generators. To generalize to completely unseen attacks (A09–A32 in ASVspoof 5), the representation must be actively stripped of generator-specific fingerprints.

---

## 2. Inversion of Objectives: V5 vs. V6

| Property | V5 (Chatterbox Specialist) | V6 (ASVspoof5 Generalization) |
|---|---|---|
| **Primary Goal** | Maximize sensitivity to one known cloning generator (Chatterbox) | Generalize to unseen synthesis algorithms |
| **Domain Adversarial Head** | **Disabled** (`DA_LAMBDA = 0.0`) | **Enabled** (`DA_LAMBDA = 0.2`) |
| **Generator Identity** | Preserved & exploited | Actively purged via Gradient Reversal |
| **Evaluation Focus** | Overfit validation on seen voices | Out-of-distribution transfer on unseen attacks |

---

## 3. Mathematical Formulation of Gradient Reversal (GRL)

The Domain-Adversarial Head connects to the AASIST 160-dimensional embedding through a Gradient Reversal Layer (Ganin & Lempitsky, 2015):

```
                        AASIST Embedding: e [B, 160]
                                     |
               +---------------------+---------------------+
               |                                           |
               v (Forward: Identity)                       v (Forward: Identity)
     [Binary Classifier Head]                     [Gradient Reversal Layer]
               |                                           |
               | (Backward: +dL/de)                        | (Backward: -alpha * dL/de)
               v                                           v
     L_CE (Real vs Spoof)                     [Attack Discriminator (8 classes)]
                                                           |
                                                           v
                                              L_DA (Generator Prediction)
```

### Autograd Function Definition
$$\text{Forward}(x, \alpha) = x$$
$$\text{Backward}(\nabla_y, \alpha) = -\alpha \cdot \nabla_y$$

When minimizing the total loss $\mathcal{L} = \mathcal{L}_{\text{CE}} + \lambda_{\text{DA}} \mathcal{L}_{\text{DA}}$:
- The discriminator parameters $\theta_{\text{disc}}$ minimize $\mathcal{L}_{\text{DA}}$ (learning to identify generators A01–A08).
- The feature extractor parameters $\theta_{\text{feat}}$ receive $-\alpha \lambda_{\text{DA}} \nabla_{\mathbf{e}} \mathcal{L}_{\text{DA}}$, actively maximizing the discriminator's entropy and making the embedding **invariant** to the 8 training generators.

---

## 4. Dynamic $\alpha$ Ramp Schedule & Invariants

> [!CAUTION]
> **CRITICAL INVARIANT**: THE ADVERSARIAL SCALE $\alpha$ MUST BE STEPPED PER OPTIMIZER STEP, NEVER PER EPOCH.
>
> **Mathematical & Physical Cause**:
> The standard Ganin formula scales $\alpha$ from $0 \to 1$:
> $$\alpha(p) = \frac{2}{1 + \exp(-10 \cdot p)} - 1, \quad p = \frac{\text{step}}{\text{total\_ramp\_steps}}$$
> If $p$ is calculated per epoch ($p = \text{epoch} / 3$), at epoch 1 the value is $p = 0.333$, giving:
> $$\alpha(0.333) = \frac{2}{1 + \exp(-3.333)} - 1 \approx 0.931$$
> Stepping per epoch subjects the randomly initialized embedding to **$93\%$ maximum adversarial pressure on the very first batch**, causing gradient explosion and destroying representation stability before the binary classifier can establish basic spoof decision boundaries.

### Production Per-Step Schedule (`train_epoch`)
- **Ramp Duration (`DA_RAMP_EPOCHS`)**: 3 full epochs.
- **Ramp Calculation**:
  ```python
  steps_per_epoch = max(len(dataloader) // GRAD_ACCUM_STEPS, 1)
  ramp_total = max(DA_RAMP_EPOCHS * steps_per_epoch, 1)
  step_offset = (epoch - 1) * steps_per_epoch
  
  progress = min((step_offset + n_batches) / ramp_total, 1.0)
  da_alpha = 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0
  model.da_alpha = da_alpha
  ```

---

## 5. Discriminator Architecture & Loss Masking

### Network Topology (`DomainAdversarialHead`)
$$\mathbf{h}_{\text{da}} = \text{Dropout}_{0.2}(\text{ReLU}(\text{LayerNorm}(\mathbf{W}_1 \mathbf{e}_{\text{reversed}}))), \quad \mathbf{W}_1 \in \mathbb{R}^{160 \times 64}$$
$$\mathbf{z}_{\text{da}} = \mathbf{W}_2 \mathbf{h}_{\text{da}}, \quad \mathbf{W}_2 \in \mathbb{R}^{64 \times 8}$$
- Output: 8 unnormalized logits corresponding to training attacks A01–A08.

### Loss Masking Invariant (`compute_da_loss`)
Bona fide clips are human speech and have no synthetic generator. Exposing real audio to an attack loss introduces artificial noise.
- All bona fide samples are tagged with `da_target = -100` (`IGNORE_INDEX`).
- The loss evaluates strictly over spoof rows:
  $$\mathcal{L}_{\text{DA}} = \frac{1}{\sum_{i=1}^B \mathbb{I}(y_i = 1)} \sum_{i: y_i = 1} -\log\left(\text{Softmax}(\mathbf{z}_{\text{da}, i})_{\text{attack}_i}\right)$$

---

## 6. Primary Training Diagnostic: `da/attack_acc`

When monitoring training in W&B or console logs:
- **Desired Dynamic**: As $\alpha \to 1.0$, `da/attack_acc` must **fall toward uniform random chance**:
  $$P(\text{chance}) = \frac{1}{8} = 12.5\% \quad (0.125)$$
- **Failure Symptom**: If `da/attack_acc` remains $> 80\%$ while training CE drops to zero, the adversarial weight $\lambda_{\text{DA}}$ is insufficient or the GRL is disconnected. The model is overfitting to training generators, and evaluation on unseen attacks (A09–A32) will fail.
