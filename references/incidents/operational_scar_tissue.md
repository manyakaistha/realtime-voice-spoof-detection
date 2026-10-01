# Operational Scar Tissue & Incident Chronicles

## 1. Overview & Incident Record Schema

This document records operational failures, edge cases, and unexpected runtime errors encountered across the development lifecycle. Each incident is recorded using the standard diagnostic schema:
$$\textbf{Symptom} \longrightarrow \textbf{Cause} \longrightarrow \textbf{Fix} \longrightarrow \textbf{Defensive Rule / Verification}$$

---

## 2. Chronological Incident Register

### INCIDENT 01: Apple Silicon MPS Float64 Kernel Crash
- **Symptom**: Running `generate_demo_clone.py` or synthetic dataset generation on macOS Apple Silicon (`device="mps"`) triggered a fatal crash: `TypeError: Cannot perform MPS operation on torch.float64`.
- **Cause**: `librosa.load` and `librosa.resample` return 64-bit floating point arrays (`np.float64`) by default. Chatterbox-Nano converts these arrays directly into PyTorch tensors. MPS hardware acceleration kernels do not support double-precision float64 arithmetic.
- **Fix**: Monkey-patch `librosa.load` and `librosa.resample` inside `load_chatterbox_nano()` to force output casting to `np.float32`.
- **Defensive Rule / Verification**:
  ```python
  def mock_load(*a, **k):
      wav, sr = original_load(*a, **k)
      return wav.astype(np.float32), sr
  ```
  Verify via `python3 demo/generate_demo_clone.py` on an Apple Silicon Mac.

---

### INCIDENT 02: Broken Module Imports & Relative Paths in Kaggle Notebooks
- **Symptom**: Pasting `test_500_clips_local.py` or running refactored training code on Kaggle crashed immediately with `ModuleNotFoundError: No module named 'src'` or `FileNotFoundError: manifests/train_manifest.csv`.
- **Cause**: Kaggle notebook cells execute in a flat shared namespace where current working directory shifts dynamically (e.g. `/kaggle/working/`). Sibling imports from `src/` failed because `src` was not in `sys.path`.
- **Fix**:
  1. Created self-contained scripts in `kaggle/v6/` that embed all helper logic and avoid package imports.
  2. Implemented `resolve_path_column()` to dynamically test candidate paths against local working directory, `manifest_parent`, and parent directories.
- **Defensive Rule / Verification**: Run standalone notebooks by anchoring all root paths to `Path(__file__).resolve().parent`.

---

### INCIDENT 03: Non-Finite Loss Spikes on Corrupted Audio Files
- **Symptom**: During multi-hour training runs on Kaggle, the optimizer gradient norm spiked to `NaN`, followed by all weights collapsing to `NaN` in subsequent epochs.
- **Cause**: A small fraction ($< 0.01\%$) of audio files in large datasets contained corrupt headers or Inf/NaN samples from lossy transcoders. Under mixed precision, these produced infinite loss values that poisoned `GradScaler`.
- **Fix**:
  1. Clamped all audio waveforms in `_standardize()` using `np.nan_to_num()` and `np.clip(-1.0, 1.0)`.
  2. Added a non-finite loss guard in `train_epoch()` that drops the batch and skips `optimizer.step()` if `loss` is not finite.
- **Defensive Rule / Verification**:
  ```python
  if not torch.isfinite(loss):
      log.warning("Non-finite loss detected; skipping batch.")
      continue
  ```

---

### INCIDENT 04: Headless W&B Crash on Unattended Cloud Runs
- **Symptom**: Overnight training jobs executed via `nohup` or background shell crashed at startup with `wandb.errors.UsageError: api_key not configured`.
- **Cause**: `wandb.init()` attempted to open an interactive terminal prompt to request an API key on headless cloud instances.
- **Fix**: Wrapped W&B initialization in a try-except block in `train.py`. If `WANDB_API_KEY` is not present in the environment, the logger automatically switches to offline mode (`mode="disabled"`).
- **Defensive Rule / Verification**:
  ```python
  try:
      wandb.init(project=args.project, mode="online" if os.getenv("WANDB_API_KEY") else "disabled")
  except Exception:
      wandb.init(mode="disabled")
  ```

---

### INCIDENT 05: Paragraph Attention Drift & Looping in Chatterbox-Nano
- **Symptom**: Supplying multi-sentence text prompts ($> 30$ seconds of generated audio) to Chatterbox-Nano resulted in phoneme looping, infinite trailing silences, or runaway high-frequency screeching.
- **Cause**: Chatterbox-Nano is trained on short spectrogram slices. Its cross-attention positional embeddings drift when the token context length exceeds sentence scale.
- **Fix**: Enforced sentence-level chunking in `split_into_chunks(text, max_sentences=2)`. Chunks are generated sequentially conditioned on the same reference prompt, then concatenated with an inserted `0.35 s` silence buffer.
- **Defensive Rule / Verification**: Maximum prompt length sent to Chatterbox-Nano must not exceed 2 sentences or 280 characters.

---

### INCIDENT 06: WavLM Checkpoint Bloat (> 420 MB per epoch)
- **Symptom**: Saving PyTorch checkpoints after each epoch quickly exhausted disk storage on Kaggle instances (12 epochs $\times 420\text{ MB} \approx 5.0\text{ GiB}$), causing jobs to fail with `No space left on device`.
- **Cause**: Standard `torch.save(model.state_dict())` serializes all weights, including the ~360 MB frozen WavLM foundation model weights that never change during training.
- **Fix**: Implemented `collect_trainable_state()`, which iterates through `named_parameters()` and saves only tensors with `requires_grad == True` along with trainable buffers. Checkpoint size dropped to **~38.4 MB**.
- **Defensive Rule / Verification**: Verify checkpoint file sizes: $\text{File Size} \le 45\text{ MB}$.

---

### INCIDENT 07: Out-of-Distribution Codec Evaluation Collapse
- **Symptom**: A model trained on pristine 16 kHz FLAC audio achieved $< 1.0\%$ training EER but collapsed to $> 35.0\%$ EER on ASVspoof 5 eval.
- **Cause**: 75% of clips in the eval partition are compressed with codecs C01–C11 (AMR, G.711, Opus, MP3), whereas train and dev contain zero codecs. The model interpreted compression artifacts as synthetic signatures.
- **Fix**: Introduced stochastic training-time channel augmentations ($p=0.35$ for real/DSP codecs, $p=0.15$ for $\mu$-law companding, $p=0.20$ for band-limiting) in `AudioDataset`.
- **Defensive Rule / Verification**: Ensure `checkpoint["codec_augmentation"]` indicates active channel augmentation.
