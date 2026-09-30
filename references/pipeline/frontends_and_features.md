# Front-End Feature Extractors & Representations

## 1. Architectural Overview & Rationale

Deepfake speech contains synthetic artifacts that manifest across multiple distinct acoustic domains:
1. **Semantic & Sub-Phonetic Inconsistencies**: Captured via self-supervised speech representations (WavLM).
2. **Spectral Envelope & Harmonic Distortion**: Captured via log-Mel filterbanks.
3. **Phase Discontinuities & Excitation Ringing**: Captured directly from the raw waveform using learnable bandpass filters (SincNet).

To capture all three without domain interference, the front-end runs three parallel feature branches synchronized to an exact temporal grid of **$N = 200$ frames** ($20\text{ ms}$ resolution across a $4.0\text{ s}$ clip).

```
                      Raw Audio: [B, 64000]
                                |
     +--------------------------+--------------------------+
     |                          |                          |
     v                          v                          v
[Log-Mel Branch]         [WavLM Branch]           [Raw SincNet Branch]
• 80 Mel filterbanks     • WavLM-base-plus        • SincConv (k=251, s=16)
• Log clamp (float32)    • LoRA on layers 6-11    • 3x ResBlocks (conv s=2)
• Conv1d stride 2        • 13-layer weighted sum  • Interpolate to 200
     |                          |                          |
     v                          v                          v
Mel Feat: [B, 200, 64]   WavLM Feat: [B, 200, 128]  Raw Feat: [B, 200, 64]
```

---

## 2. Spectral Front-End (`LogMelFrontEnd`)

### Acoustic Parameters
- **Sampling Rate**: 16,000 Hz
- **FFT Size (`n_fft`)**: 512
- **Window Length (`win_length`)**: 400 samples (25.0 ms)
- **Hop Length (`hop_length`)**: 160 samples (10.0 ms)
- **Mel Filter Bins (`n_mels`)**: 80
- **Frequency Range**: $20.0\text{ Hz}$ to $8000.0\text{ Hz}$
- **Power**: 2.0 (Energy Spectrogram)

### Mathematical Formulation
$$\text{Mel}[b, t] = \sum_{k=0}^{N_{\text{fft}}/2} H_b[k] \cdot |X[k, t]|^2$$
$$\text{LogMel}[b, t] = \log\left(\max(\text{Mel}[b, t], \, 10^{-8})\right)$$

### Downsampling & SpecAugment
1. **SpecAugment**: During training, applies `torchaudio.transforms.FrequencyMasking(freq_mask_param=12)` and `TimeMasking(time_mask_param=30)`.
2. **Temporal Alignment**: Clamps or zero-pads time dimension to $2 \times N_{\text{frames}} = 400$ frames.
3. **Strided Convolution**: Downsamples from 400 to 200 frames:
   $$\text{Conv1d}(80 \to 64, \, k=3, \, s=2, \, p=1) \to \text{GroupNorm}(8, 64) \to \text{GELU}$$
4. **Output Shape**: `[B, 200, 64]`

### Critical AMP Invariant: Forced Float32 Execution
> [!IMPORTANT]
> `mel_branch` forward pass is wrapped in `with torch.amp.autocast('cuda', enabled=False):`.
>
> In FP16/BF16 mixed precision, small Mel filter outputs frequently underflow below $10^{-7}$, causing `torch.log` to evaluate to $-\infty$ or produce NaNs. Forcing this stage to native 32-bit float guarantees numerical stability before downsampling.

---

## 3. Self-Supervised Speech Backbone (`WavLMFrontEnd`)

### Model Specifications
- **Base Pretrained Checkpoint**: `microsoft/wavlm-base-plus` (arXiv:2110.13900)
- **Backbone Dimensions**: 12 Transformer encoder blocks, 768 hidden units, 12 attention heads, 94.7M parameters.
- **Frozen Feature Extractor**: Convolutional stem is frozen via `wavlm.freeze_feature_encoder()`. All base transformer parameters have `requires_grad = False`.

### Parameter-Efficient Fine-Tuning (PEFT / LoRA)
To adapt WavLM to deepfake synthesis boundaries without destroying upstream linguistic representations or inducing catastrophic forgetting, Low-Rank Adaptation (LoRA) is injected into the upper layers:
- **Target Transformer Layers**: $[6, 7, 8, 9, 10, 11]$ (top 6 layers only; layers 0–5 remain frozen).
- **Target Matrices**: Query projection (`q_proj`) and Value projection (`v_proj`).
- **Rank ($r$)**: 8
- **LoRA Alpha ($\alpha$)**: 16
- **Scaling Factor**: $\alpha / r = 2.0$
- **Dropout**: 0.1

### Dynamic Multi-Layer Hidden State Aggregation
Rather than discarding intermediate representations, all 13 hidden layers (layer 0 embeddings + 12 encoder blocks) are dynamically combined using learnable softmax-normalized weights:
$$w = \text{Softmax}(\mathbf{\theta}_{\text{layer}}), \quad \mathbf{\theta}_{\text{layer}} \in \mathbb{R}^{13}$$
$$\mathbf{H}_{\text{fused}} = \sum_{l=0}^{12} w_l \cdot \mathbf{H}_l, \quad \mathbf{H}_l \in \mathbb{R}^{B \times 199 \times 768}$$

### Temporal Interpolation & Compression
1. **Interpolation**: WavLM downsamples 64,000 samples by 320x, emitting 199 temporal frames. A 1D linear interpolation aligns this to exactly $N_{\text{frames}} = 200$.
2. **Dimension Compressor**:
   $$\text{Linear}(768 \to 128) \to \text{LayerNorm}(128) \to \text{GELU}$$
3. **Output Shape**: `[B, 200, 128]`

---

## 4. Raw Waveform Front-End (`RawWaveformEncoder`)

The raw waveform encoder extracts sub-sample phase inconsistencies and vocoder excitation artifacts that are smoothed out by Fourier transforms.

### SincNet Stem (`SincConv`)
Unlike standard unconstrained convolutions, `SincConv` (Ravanelli & Bengio, 2018) constrains filter kernels to mathematically parameterized bandpass filters:
$$g[n, f_1, f_2] = 2f_2 \left(\frac{\sin(2\pi f_2 n)}{2\pi f_2 n}\right) - 2f_1 \left(\frac{\sin(2\pi f_1 n)}{2\pi f_1 n}\right)$$
- **Kernel Size**: 251 samples
- **Stride**: 16 samples
- **Output Channels**: 64
- **Window Function**: Hamming window buffer (`register_buffer("window_right_")`)
- **Initialization**: Cutoff frequencies $f_1, f_2$ are initialized across the Mel scale between $50\text{ Hz}$ and $7900\text{ Hz}$.

### Strided Residual Downsampling (Anti-Aliasing)
To avoid the destructive pooling bugs discovered in V3 (where MaxPool destroyed phase), the encoder uses three strided residual blocks:
- **Block Architecture**:
  $$\text{Conv1d}(64, 64, k=3, s=1) \to \text{GroupNorm}(8) \to \text{LeakyReLU}(0.2) \to \text{Conv1d}(64, 64, k=3, s=2) \to \text{GroupNorm}(8)$$
- **Residual Shortcut**: $1\times 1$ convolution with stride 2.
- **Stage Progression**:
  $$64,000 \xrightarrow{\text{SincConv } s=16} 4,000 \xrightarrow{\text{Block 1 } s=2} 2,000 \xrightarrow{\text{Block 2 } s=2} 1,000 \xrightarrow{\text{Block 3 } s=2} 500$$
- **Final Alignment**: Linear interpolation from 500 to 200 frames.
- **Output Shape**: `[B, 200, 64]`

---

## 5. Front-End Tensor Dimension Summary

| Branch Name | Primary Acoustic Signal | Temporal Reduction | Input Tensor | Output Tensor | Memory Footprint (FP32, $B=16$) |
|---|---|---|---|---|---|
| `LogMelFrontEnd` | Spectral energy, formants | $400 \to 200$ (conv $s=2$) | `[B, 64000]` | `[B, 200, 64]` | $16 \times 200 \times 64 \times 4\text{ B} \approx 819.2\text{ KiB}$ |
| `WavLMFrontEnd` | Phonemic & speaker context | $199 \to 200$ (linear) | `[B, 64000]` | `[B, 200, 128]` | $16 \times 200 \times 128 \times 4\text{ B} \approx 1.638\text{ MiB}$ |
| `RawWaveformEncoder` | Phase coherence & excitation | $64000 \to 500 \to 200$ | `[B, 1, 64000]`| `[B, 200, 64]` | $16 \times 200 \times 64 \times 4\text{ B} \approx 819.2\text{ KiB}$ |
| **Combined** | Multi-stream front-end | Synchronized | `[B, 64000]` | **`[B, 200, 256]`** | $\approx 3.277\text{ MiB}$ |
