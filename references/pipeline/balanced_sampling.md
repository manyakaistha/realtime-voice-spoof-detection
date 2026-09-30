# Balanced Sampling & Attack-Uniform Strategy

## 1. Rationale: Mitigating Generator Dominance

In voice deepfake datasets, raw sample counts across generator systems are frequently imbalanced. In unweighted training, high-volume generators dominate the optimizer's gradient updates, allowing the network to minimize empirical risk by memorizing the dominant generator's idiosyncratic spectral artifacts.

In V6, attack balance is mathematically required because of the **Domain-Adversarial Head (GRL)**. The adversarial head pushes the embedding to make all 8 training generators indistinguishable. If one generator dominates the batch composition, the adversarial gradient pulls the embedding away from that generator alone, destabilizing the feature space.

---

## 2. Mathematical Formulation (`build_sampler`)

The data loader wraps the dataset with a PyTorch `WeightedRandomSampler` with sampling weights calculated as follows:

Let $N_{\text{total}}$ be the total number of clips in the training manifest, $N_{\text{real}}$ be the count of bona fide clips, and $N_{\text{spoof}}$ be the count of spoof clips. Let $\mathcal{A}_{\text{train}} = \{\text{A01}, \dots, \text{A08}\}$ ($K = 8$).

### Bona Fide Sample Weight ($y = 0$)
$$\forall i \text{ where } y_i = 0, \quad w_i = \frac{S_{\text{real}}}{N_{\text{real}}} = \frac{0.5}{N_{\text{real}}}$$

### Spoof Sample Weight ($y = 1$)
For each attack generator $a \in \mathcal{A}_{\text{train}}$ with sample count $C_a$:
$$\forall i \text{ where } y_i = 1 \text{ and } \text{attack}_i = a, \quad w_i = \frac{1.0 - S_{\text{real}}}{K \times C_a} = \frac{0.5}{8 \times C_a}$$

```python
# Exact implementation from src/v6/dataset.py
weights = np.zeros(len(df), dtype=np.float64)
if n_real > 0:
    weights[is_real] = SAMPLER_REAL_SHARE / n_real

if n_spoof > 0:
    spoof_df = df[~is_real]
    atk = spoof_df["attack_id"].astype(str)
    counts = atk.value_counts()
    n_attacks = len(counts)
    spoof_share = 1.0 - SAMPLER_REAL_SHARE
    weights[~is_real] = atk.map(lambda a: spoof_share / (n_attacks * counts[a])).values

sampler = WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(df), replacement=True)
```

---

## 3. Batch Distribution Contracts

Under this weighting policy, the mathematical expectations across every sampled batch are:

| Class / Domain Component | Expected Batch Share | Number of Samples ($B=16$) | Number of Samples ($B_{\text{eff}}=32$) |
|---|---|---|---|
| **Bona Fide (Real)** | **50.0%** | 8 samples | 16 samples |
| **Spoof Total** | **50.0%** | 8 samples | 16 samples |
| $\to$ **Attack A01 (Glow-TTS)** | $6.25\%$ | 1 sample | 2 samples |
| $\to$ **Attack A02 (Glow-TTS)** | $6.25\%$ | 1 sample | 2 samples |
| $\to$ **Attack A03 (Glow-TTS)** | $6.25\%$ | 1 sample | 2 samples |
| $\to$ **Attack A04 (Grad-TTS)** | $6.25\%$ | 1 sample | 2 samples |
| $\to$ **Attack A05 (Grad-TTS)** | $6.25\%$ | 1 sample | 2 samples |
| $\to$ **Attack A06 (Grad-TTS)** | $6.25\%$ | 1 sample | 2 samples |
| $\to$ **Attack A07 (FastPitch)** | $6.25\%$ | 1 sample | 2 samples |
| $\to$ **Attack A08 (VITS)** | $6.25\%$ | 1 sample | 2 samples |

---

## 4. Interaction with DataLoader & Gradient Accumulation

- **Micro-Batch Size (`BATCH_SIZE`)**: 16 clips per forward pass.
- **Gradient Accumulation (`GRAD_ACCUM_STEPS`)**: 2 steps.
- **Effective Batch Size**: $16 \times 2 = 32$ clips.
- **Worker Configuration**: `num_workers = 4`, `pin_memory = True`.
- **Replacement Sampling**: `replacement = True` is required by `WeightedRandomSampler` to satisfy exact non-uniform distribution sampling across large manifests.
