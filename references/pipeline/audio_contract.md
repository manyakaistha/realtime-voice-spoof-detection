# Audio Contract & Signal Preprocessing Specification

## 1. Frozen Signal Constants

The audio processing pipeline enforces strict physical and mathematical invariants across all data loaders, model forward passes, and deployment inference endpoints.

| Parameter Name | Value | Physical Unit | Operational Rationale |
|---|---|---|---|
| `SAMPLE_RATE` | `16000` | Hertz (Hz) | Standard sampling rate across ASVspoof, WavLM, and telephony codecs. Audio above 8 kHz is aliasing/extraneous. |
| `WINDOW_SECONDS` | `4.0` | Seconds (s) | Captures multiple syllable/phoneme transitions, prosodic pitch contour, and vocoder phase coherence. |
| `CLIP_SAMPLES` | `64000` | Discrete Samples | Exact tensor length: $16,000 \times 4.0 = 64,000$. |
| `N_FRAMES` | `200` | Temporal Steps | Aligns all multi-stream representations to 20 ms hop intervals: $4.0\text{ s} / 200 = 20\text{ ms}$. |
| `CHANNELS` | `1` | Mono | Audio is strictly single-channel. Multi-channel audio is averaged across channels. |
| `DATA_TYPE` | `torch.float32` | 32-bit Float | Amplitude scaled to $[-1.0, 1.0]$. |

---

## 2. Ingestion & Standardization Pipeline (`_standardize`)

Every audio clip ingested from disk or network stream passes through `_standardize()`:

```
[Raw Audio Stream / Disk File]
              |
              v
[Casting & Downmixing] ----------> Mono float32 in [-1.0, 1.0]
              |
              v
[Sample Rate Verification] ------> Resample to 16,000 Hz if sr != 16000
              |
              v
    +---------+---------+
    | Length Check (L)  |
    +---------+---------+
         |         |
     (L < 64000) (L >= 64000)
         |         |
         v         v
  [Seamless Loop]  [Deterministic / Random Slicing]
  (10ms crossfade) (Train: Random | Eval: Center or Multi-Window)
         |         |
         +----+----+
              |
              v
  Output Tensor: [64000] float32
```

### Amplitude Normalization & Downmixing
1. Multi-channel waveforms ($[C, L]$) are downmixed to single-channel ($[1, L]$) via mean reduction across channels:
   $$x_{\text{mono}}[t] = \frac{1}{C} \sum_{c=1}^C x_c[t]$$
2. Numerical stability: Inf/NaN values are clamped via `np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)` and hard-clipped to $[-1.0, 1.0]$.

### Resampling
If source sample rate $f_s \neq 16000\text{ Hz}$, polyphase filterbank resampling is applied via `torchaudio.functional.resample(x, orig_freq=fs, new_freq=16000)`.

---

## 3. Seamless Loop Tiling vs. Zero-Padding (`_tile_to_length`)

> [!CAUTION]
> **NEGATIVE INVARIANT**: NEVER ZERO-PAD SHORT AUDIO CLIPS TO TARGET LENGTH.
>
> **Mathematical & Machine Learning Reason**:
> Zero-padding short audio introduces a bit-identical run of digital silence ($x[t] = 0.000000$). Deep neural networks (especially convolutional stems and attention layers) easily exploit sudden zero-runs as an artificial shortcut for clip length. The model memorizes that certain generators produce shorter clips, achieving false validation gains while completely ignoring acoustic synthesis artifacts.

### Crossfaded Loop Tiling Implementation
When $L < 64000$ samples, the waveform is seamlessly tiled with an equal-power linear crossfade at the junction:
1. **Fade Length**: $\text{fade} = \min\left(\lfloor 16000 \times 0.010 \rfloor, \; \lfloor L / 2 \rfloor\right) = 160\text{ samples}$ (10 ms).
2. **Transition Ramp**:
   $$t \in [0.0, 1.0], \quad x_{\text{faded}}[-160 + i] = x[-160 + i] \cdot (1 - t_i) + x[i] \cdot t_i$$
3. **Repetition**: The smoothed unit is repeated $\lceil 64000 / L \rceil$ times and truncated exactly to 64,000 samples.

---

## 4. Temporal Cropping & Windowing Strategy

| Execution Mode | Duration Condition ($L$) | Windowing Policy | Indexing Formula |
|---|---|---|---|
| **Training** | $L > 64000$ | Uniform Random Offset | $\text{start} \sim \mathcal{U}(0, L - 64000)$ |
| **Training** | $L \le 64000$ | Full clip + Loop Tiling | Sliced directly to 64,000 samples |
| **Dev / Eval** | $64000 < L \le 128000$ | Exact Center Crop | $\text{start} = \lfloor (L - 64000) / 2 \rfloor$ |
| **Dev / Eval** | $L > 128000$ | Multi-Window Expansion | Up to 4 non-overlapping deterministic windows at $0, 64000, 128000, \dots$ |

---

## 5. Live Streaming Silence Gating (RMS Invariant)

In production serving (`deployment/detector_service/main.py`), audio buffers sent over WebSocket or HTTP must be gated prior to model invocation.

### Root-Mean-Square (RMS) Calculation
$$\text{RMS} = \sqrt{\frac{1}{N} \sum_{i=1}^N x_i^2}$$

### Decision Threshold
- **Threshold**: $\text{RMS} < 0.002$ (equivalent to $\approx -54\text{ dBFS}$).
- **Action**: If $\text{RMS} < 0.002$ or non-finite, the detector returns early with:
  ```json
  {
    "state": "insufficient",
    "spoof_probability": null,
    "confidence": 0.0,
    "rms": 0.00084
  }
  ```
- **Rationale**: Prevents ambient room silence or line noise from triggering arbitrary classifier predictions or polluting downstream telephony call logs.
