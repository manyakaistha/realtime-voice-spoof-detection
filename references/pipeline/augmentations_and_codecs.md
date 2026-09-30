# Channel, Codec & Acoustic Augmentation

## 1. Operational Rationale: Bridging the Train-Eval Domain Gap

In ASVspoof 5, the evaluation partition incorporates 11 real-world transmission codecs (C01–C11) across approximately 75% of rows (13,549 clips). Conversely, the **train and dev partitions contain zero codecs** (all files are pristine 16 kHz uncompressed FLAC).

An un-augmented detector encounters lossy compression artifacts for the first time during test evaluation. When performance drops on eval, it is mathematically impossible to determine whether the error stems from:
1. Failure to generalize across unseen attack generators, or
2. Out-of-distribution telephony compression noise.

Applying stochastic codec and channel augmentations during training forces the representation to treat compression artifacts as nuisance variables, preserving sensitivity to synthesis cues.

---

## 2. Dynamic Backend Detection (`_probe_ffmpeg`)

Because local developer machines (macOS) and remote training clusters (Kaggle Linux environments) differ in installed multimedia libraries, the system dynamically probes FFmpeg capability at import:

```python
def _probe_ffmpeg() -> bool:
    try:
        from torchaudio.io import AudioEffector
        probe = torch.zeros(SAMPLE_RATE // 10, 1)
        AudioEffector(format="mp3").apply(probe, SAMPLE_RATE)
        return True
    except Exception:
        return False
```
- **State String (`CODEC_AUG_MODE`)**:
  - If FFmpeg present: `"real-codec (ffmpeg)"`
  - If FFmpeg missing: `"DSP approximation (no ffmpeg)"`
- **Audit Rule**: The detected mode is logged to W&B and printed at script startup; it is saved directly into the checkpoint dictionary (`checkpoint["codec_augmentation"]`).

---

## 3. Augmentation Techniques & Mathematical Formulations

```
Raw Waveform: x [64000]
         |
         v
+-------------------------------------------------------------+
| 1. Codec / Channel Compression (p = 0.35)                   |
|    - If FFmpeg: True MP3 / OGG roundtrip                    |
|    - Else: Low-rate band-limiting (8 kHz / 11.025 kHz)      |
+-------------------------------------------------------------+
         |
         v
+-------------------------------------------------------------+
| 2. G.711 Telephony Quantization (p = 0.15)                  |
|    - 8-bit μ-law companding & expansion                     |
+-------------------------------------------------------------+
         |
         v
+-------------------------------------------------------------+
| 3. Band-limiting Low-pass (p = 0.20)                        |
|    - Dual polyphase resampling (8 kHz / 11.025 kHz)         |
+-------------------------------------------------------------+
         |
         v
+-------------------------------------------------------------+
| 4. Additive Gaussian White Noise (p = 0.30, SNR: 10-25 dB)  |
+-------------------------------------------------------------+
         |
         v
+-------------------------------------------------------------+
| 5. Gain Scaling (p = 0.20, Range: -6 dB to +6 dB)           |
+-------------------------------------------------------------+
         |
         v
Augmented Waveform: x_aug [64000]
```

### 1. True Codec Round-Trip (`_real_codec`)
- **Trigger Probability**: $p = 0.35$ (`AUG_CODEC_P`).
- **Encoders**: Random choice from `["mp3", "ogg"]` (`AUG_CODEC_FORMATS`).
- **Mechanism**: Encodes PCM audio to compressed bitstream and decodes back to PCM via `torchaudio.io.AudioEffector`. If length changes due to encoder padding, the audio is re-sliced or tiled to 64,000 samples.

### 2. $\mu$-Law Telephony Companding (`_mulaw_roundtrip`)
- **Trigger Probability**: $p = 0.15$ (`AUG_MULAW_P`).
- **Physical Model**: Replicates 64 kbps G.711 North American PSTN trunking.
- **Quantization Formula** ($V = 256$ levels):
  $$F(x) = \text{sgn}(x) \frac{\ln(1 + \mu |x|)}{\ln(1 + \mu)}, \quad \mu = 255$$
- Audio is quantized to 8-bit integers and reconstructed back to 32-bit float, adding characteristic telephony quantization hiss.

### 3. Band-Limiting Resampling (`_bandlimit`)
- **Trigger Probability**: $p = 0.20$ (`AUG_BANDLIMIT_P`).
- **Downsampling Rates**: Random choice of $8,000\text{ Hz}$ (narrowband toll quality) or $11,025\text{ Hz}$.
- **Mechanism**: Resamples $16,000 \to f_{\text{low}} \to 16,000\text{ Hz}$. Completely zeroes out high-frequency spectrum above the Nyquist limit of $f_{\text{low}} / 2$ (e.g. $4\text{ kHz}$ for narrowband).

### 4. Additive Gaussian Noise Perturbation
- **Trigger Probability**: $p = 0.30$ (`AUG_NOISE_P`).
- **Signal-to-Noise Ratio**: $\text{SNR} \sim \mathcal{U}(10.0, 25.0)\text{ dB}$ (`AUG_NOISE_SNR_RANGE`).
- **Additive Formula**:
  $$\epsilon \sim \mathcal{N}(0, 1), \quad x_{\text{noisy}} = x + \epsilon \cdot \left(\frac{\|x\|_2}{\|\epsilon\|_2 \cdot 10^{\text{SNR} / 20}}\right)$$

### 5. Amplitude Gain Scaling
- **Trigger Probability**: $p = 0.20$ (`AUG_GAIN_P`).
- **Gain Shift**: $\Delta g \sim \mathcal{U}(-6.0, +6.0)\text{ dB}$ (`AUG_GAIN_DB_RANGE`).
- **Multiplication**: $x_{\text{gain}} = x \cdot 10^{\Delta g / 20}$.

### 6. Spectral SpecAugment (Applied in `LogMelFrontEnd`)
- **Frequency Masking**: $F = 12$ channels zeroed out.
- **Time Masking**: $T = 30$ frames zeroed out.

---

## 4. Invariants & Training-Evaluation Gating

1. **Strict Evaluation Isolation**:
   In `AudioDataset.__init__`:
   ```python
   self.augment = augment and train
   ```
   All stochastic noise, codecs, gain changes, and SpecAugment are deactivated when `train=False`. Dev and eval sets are evaluated purely in their deterministically standardized form.
2. **Post-Augmentation Dimensionality Invariant**:
   Any codec that alters tensor length due to encoder framing must pass through length verification:
   $$\text{dim}(x_{\text{aug}}) \equiv [64000]$$
