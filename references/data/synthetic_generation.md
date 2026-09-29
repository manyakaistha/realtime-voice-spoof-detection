# In-House Synthetic Speech Generation & Tooling

## 1. Pipeline Purpose & Architecture Role

While V6 evaluates out-of-distribution generalization on ASVspoof 5, earlier iterations (V5) and project demonstration modules require generating paired, speaker-matched synthetic speech. The repository contains a specialized generation pipeline located in `data_generation/` and `demo/` built on **Chatterbox-Nano** (Resemble AI).

```text
+-----------------------+     +-------------------------------+
| Real Audio Corpora    |     | Hugging Face Common Voice     |
| (LibriSpeech/ASVspoof)|     | (fsicoli/common_voice_17_0)   |
+-----------------------+     +-------------------------------+
           |                                  |
           v                                  v
+-----------------------+     +-------------------------------+
| Speaker Reference     |     | Sentence Chunking             |
| Cache (10s - 20s)     |     | (Max 2 sentences, 8-280 chars)|
+-----------------------+     +-------------------------------+
           |                                  |
           +----------------+-----------------+
                            |
                            v
           +----------------------------------+
           | Chatterbox-Nano TTS (Perth GRL)  |
           | [Patched Float32 MPS Execution]  |
           +----------------------------------+
                            |
                            v
           +----------------------------------+
           | Paired Synthetic Audio Output    |
           | (16 kHz Mono WAV/FLAC)           |
           +----------------------------------+
```

---

## 2. Chatterbox-Nano Generation Engine

- **Package**: `chatterbox-tts @ git+https://github.com/resemble-ai/chatterbox.git`
- **Vocoder**: `resemble-perth @ git+https://github.com/resemble-ai/Perth.git` (Watermarking & neural vocoder)
- **Model Architecture**: Autoregressive neural acoustic model paired with a multi-band GAN vocoder.
- **Synthesis Modes**:
  1. **Plain TTS**: Synthesizes speech using the default base acoustic model without speaker prompt conditioning.
  2. **Zero-Shot Voice Cloning**: Conditions synthesis on a reference audio prompt from a genuine speaker to reproduce timbre and prosody.

---

## 3. Reference Audio & Transcript Contracts

### Reference Audio Duration Constraints
- **Minimum Reference Duration**: **$10.0\text{ seconds}$** (`min_reference_duration_sec`).
  - *Empirical Cause*: Zero-shot speaker conditioning encoders fail to construct a stable speaker embedding with less than 10 seconds of active speech, leading to robotic artifacts or identity drift.
- **Maximum Reference Duration**: **$20.0\text{ seconds}$** (`reference_max_duration_sec`).
  - Prevents GPU out-of-memory errors in conditioning cross-attention matrices.

### Transcript Pool Ingestion Contract
- **Corpus Source**: `fsicoli/common_voice_17_0` per-language TSV files.
- **Ingestion Rule**: Accessed directly via `huggingface_hub.hf_hub_download` rather than `datasets.load_dataset()`.
  - *Root Cause*: `datasets.load_dataset()` loads massive Arrow tables into memory or caches hundreds of gigabytes of audio shards even when only raw text columns are requested.
- **Text Filtering Bounds**:
  - Minimum length: **8 characters** (`transcript_min_chars`).
  - Maximum length: **280 characters** (`transcript_max_chars`).
  - Normalization: NFKD Unicode decomposition, removal of non-printable ASCII/control characters, stripping leading/trailing punctuation.

---

## 4. Operational Scar Tissue & Defensive Fixes

### Incident 1: Apple Silicon MPS Kernel Crash on Float64 Audio
- **Symptom**: Running `generate_demo_clone.py` or synthetic dataset generation on macOS Apple Silicon (`device="mps"`) triggered a fatal crash: `TypeError: Cannot perform MPS operation on torch.float64`.
- **Root Cause**: `librosa.load` and `librosa.resample` return 64-bit floating point arrays (`np.float64`) by default. Chatterbox-Nano's internal audio preparation directly converts these arrays to PyTorch tensors, creating `torch.float64` tensors. MPS hardware acceleration kernels do not support double precision float64.
- **Fix & Invariant**: Monkey-patch `librosa.load` and `librosa.resample` inside `load_chatterbox_nano()` to force output casting to `np.float32`.
```python
# Defensive wrapper implemented in generate_demo_clone.py
def mock_load(*a, **k):
    wav, sr = original_load(*a, **k)
    return wav.astype(np.float32), sr

def mock_resample(*a, **k):
    return original_resample(*a, **k).astype(np.float32)
```

### Incident 2: Attention Degeneracy & Hallucination on Paragraph Inputs
- **Symptom**: Attempting to generate audio for paragraphs $> 30$ seconds in a single `model.generate()` call caused phoneme looping, infinite trailing silences, or runaway high-frequency screeching.
- **Root Cause**: Chatterbox-Nano is trained on sentence-level spectrogram slices. Long input sequences exceed the transformer context window, destabilizing positional embeddings.
- **Fix & Invariant**: Sentence grouping utility `split_into_chunks(text, max_sentences=2)`. Chunks are generated sequentially conditioned on the **same** reference prompt and concatenated with an inserted `PAUSE_SEC = 0.35` silence buffer.

---

## 5. Script Inventory in `data_generation/`

| Script Path | Purpose & Description | Input Corpora | Output Directory |
|---|---|---|---|
| `data_generation/generate_chatterbox_dataset.py` | Full multi-epoch training corpus generator (16k real / 16k synthetic per epoch). | ASVspoof 5/2019/2021, LibriSpeech, CommonVoice | `chatterbox_synthetic_dataset/` |
| `data_generation/generate_chatterbox_dataset_minimal_dataset.py` | Lightweight version generating a 500-clip test fixture for CI/CD. | LibriSpeech subset | `minimal_dataset/` |
| `data_generation/parallel_data_generator.py` | Multi-GPU / multi-worker generation orchestrator with process pools. | Raw audio indices | Target batch directory |
| `data_generation/pack_minimal_dataset.py` | Packages 500 clips and manifests into a redistributable zip archive. | `minimal_dataset/` | `minimal_export.zip` |
| `data_generation/map_data.py` | Validates relative paths and re-links audio stems across directories. | Local disk manifests | Verified manifest CSVs |
| `data_generation/extract_codecfake_plus.sh` | Shell script unpacking CodecFakePlus multi-part archives. | CodecFake tarballs | `data/raw/CodecFakePlus/` |
