# Explicit System Negative Invariants ("Never / Do Not")

## 1. Overview & Defensive Enforcement Policy

Every negative invariant in this document represents a hard architectural boundary. Violating any of these rules introduces subtle bugs, silent performance collapse, or data leakage.

---

## 2. Invariants Catalog

### INVARIANT 01: `acoustic_condition` as a Model Input
> [!CAUTION]
> **NEVER feed the `acoustic_condition` protocol column to any model branch or extraction pipeline.**
- **Reason**: In ASVspoof 5, `acoustic_condition` is `"-"` for 100% of bona fide audio and `"AC1"`, `"AC2"`, or `"AC3"` for 100% of spoofed audio across all partitions.
- **Consequence**: The network achieves 0.00% training EER by checking for `"-"` vs `"AC*"`, completely bypassing acoustic learning.

---

### INVARIANT 02: Zero-Padding Variable-Length Audio
> [!CAUTION]
> **NEVER zero-pad short audio clips ($< 64,000$ samples) with digital silence.**
- **Reason**: Trailing runs of exact zeros ($0.000000$) create unnatural flatlines in time and frequency domains. Convolutional and attention kernels memorize these silent regions as an indicator of utterance duration.
- **Enforcement**: Always use `_tile_to_length()` with a 10 ms linear crossfade seam.

---

### INVARIANT 03: Mixed Precision (FP16) on LogMel Transform
> [!CAUTION]
> **NEVER execute `LogMelFrontEnd` under FP16 or BF16 automated mixed precision.**
- **Reason**: In 16-bit floating point, low-energy filterbank coefficients frequently underflow below the representable range, causing `torch.log` to evaluate to $-\infty$ or produce NaNs.
- **Enforcement**: Wrap the Mel extraction and log transform in `with torch.amp.autocast('cuda', enabled=False):`.

---

### INVARIANT 04: Per-Epoch Stepping of Domain-Adversarial $\alpha$
> [!CAUTION]
> **NEVER update the GRL parameter $\alpha$ on an epoch-level cadence.**
- **Reason**: At Epoch 1, an epoch-level ramp schedule ($p = 1/3$) sets $\alpha \approx 0.931$. Subjecting an uninitialized embedding to 93% maximum adversarial force destabilizes gradients and prevents the binary classifier from forming basic boundaries.
- **Enforcement**: Calculate and update $\alpha$ per optimizer step (`progress = (step_offset + n_batches) / ramp_total`).

---

### INVARIANT 05: Max-Pooling on Raw Audio Waveforms
> [!CAUTION]
> **NEVER use max-pooling operations (`MaxPool1d`) in raw waveform feature branches.**
- **Reason**: Max pooling discards phase timing, harmonic phase coherence, and zero-crossing intervals, destroying the exact physical cues that distinguish neural vocoders from human vocal tracts.
- **Enforcement**: Downsample strictly via learnable `SincConv` and strided residual convolutions (`stride=2`).

---

### INVARIANT 06: Weight Decay on 1D Parameters and Biases
> [!CAUTION]
> **NEVER apply weight decay ($L_2$ regularization) to 1D tensors (biases, normalization scale/shift).**
- **Reason**: Weight decay shrinks LayerNorm/GroupNorm affine parameters toward zero, destabilizing normalization layers and degrading gradient flow.
- **Enforcement**: Use `split_decay()` to enforce `weight_decay = 0.0` for all parameters with $\text{ndim} \le 1$.

---

### INVARIANT 07: Cross-Cell Package Imports in Kaggle Notebooks
> [!CAUTION]
> **NEVER refactor `kaggle/v6/` standalone scripts to rely on local module imports (`from src.v6 import ...`).**
- **Reason**: Kaggle notebooks run in a unified global Python namespace across concatenated cells and lack standard package resolution. Bare relative paths fail when the working directory shifts during notebook execution.
- **Enforcement**: Keep `kaggle/v6/` fully self-contained with paths anchored via `Path(__file__).resolve().parent`.

---

### INVARIANT 08: Center or Random Cropping in Live Telephony Serving
> [!CAUTION]
> **NEVER use random or center cropping when preparing streaming audio buffers in `deployment/detector_service/main.py`.**
- **Reason**: In live conversational telephony, the latest utterances carry current fraud intent. Random cropping introduces temporal non-determinism, and center cropping delays detection.
- **Enforcement**: Always slice the tail: `waveform = waveform[:, -target:]`.

---

### INVARIANT 09: Hugging Face `peft` in Deployment Microservices
> [!CAUTION]
> **NEVER add `peft` to `deployment/detector_service/requirements.txt`.**
- **Reason**: Packaging `peft` into low-latency serving images introduces version coupling, unnecessary CUDA/accelerate overhead, and dynamic import lag.
- **Enforcement**: Use the 25-line native `LoraLinear` implementation in `deployment/detector_service/model.py`.

---

### INVARIANT 10: Ingesting Transcripts via `datasets.load_dataset()`
> [!CAUTION]
> **NEVER call `datasets.load_dataset("fsicoli/common_voice_17_0")` to obtain transcripts.**
- **Reason**: `load_dataset()` attempts to download and map hundreds of gigabytes of Apache Arrow audio caches even when only text metadata is requested.
- **Enforcement**: Use `huggingface_hub.hf_hub_download` to stream only the lightweight per-language TSV files.

---

### INVARIANT 11: Cross-Partition Overlap
> [!CAUTION]
> **NEVER allow overlapping speakers, attacks, or duplicate audio files across train, dev, and eval.**
- **Reason**: Overlap creates artificial data leakage and invalidates claims of zero-shot generalization.
- **Enforcement**: The build pipeline must pass the five hard gates in `leakage_audit()` before exporting manifests.

---

### INVARIANT 12: Running Inference on Ambient Line Silence
> [!CAUTION]
> **NEVER pass audio buffers with $\text{RMS} < 0.002$ to the deepfake neural model.**
- **Reason**: Ambient background hiss or silence produces chaotic, high-entropy classifier predictions that trigger spurious fraud alerts.
- **Enforcement**: Return `state: "insufficient"` immediately if $\text{RMS} < 0.002$.
