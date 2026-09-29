# Manifests, Schema Contracts & Path Resolution

## 1. Storage Layout & Export Organization

The data ingestion pipeline produces manifests in two parallel locations depending on execution phase:
1. **Local Staging**: `v6_dataset/manifests/`
2. **Kaggle Export Bundle**: `v6_kaggle_export/`
   ```text
   v6_kaggle_export/
   ├── audio/                     # All 66,000 FLAC files in a single flat directory
   │   ├── train__T_0000001.flac
   │   ├── dev__D_0000002.flac
   │   └── eval__E_0000003.flac
   └── manifests/                 # Portable manifests referencing flat paths
       ├── train_manifest.csv     # 38,000 rows
       ├── dev_manifest.csv       # 10,000 rows
       └── eval_manifest.csv      # 18,000 rows
   ```

---

## 2. Frozen Schema Contract

All manifests share a strictly enforced 10-column CSV specification. The table below represents the authoritative technical contract.

| Column Index | Field Name | Data Type | Nullable | Valid Values / Ranges | Example Value | Production Consumer & Usage Rules |
|---|---|---|---|---|---|---|
| `0` | `path` | `str` | No | Valid URI or relative path on filesystem | `audio/train__T_0001234.flac` | Loaded by `AudioDataset` via `soundfile.read()`. Resolved dynamically. |
| `1` | `label` | `int` | No | `{0, 1}` | `1` | Target supervisory signal: `0 = bonafide_real`, `1 = spoofed_fake`. |
| `2` | `attack_id` | `str` | Yes | `A01`–`A32`, or `""` (for real) | `A04` | Used by `build_sampler` to balance train attacks, and for EER breakdowns. |
| `3` | `attack_family`| `str` | Yes | `TTS`, `CLONE`, `VC`, `ADVERSARIAL`, `""` | `CLONE` | Reporting rollup key for per-family macro-EER. Never a model input. |
| `4` | `speaker_id` | `str` | No | Non-empty alphanumeric string | `spk_0402` | Used for stratified capping, leakage audits, and logging speaker counts. |
| `5` | `codec_id` | `str` | Yes | `C01`–`C11`, or `""` | `C03` | Reporting rollup key for per-codec evaluation breakdown. |
| `6` | `acoustic_condition` | `str` | No | `"-"`, `"AC1"`, `"AC2"`, `"AC3"` | `AC2` | **Audit only.** Must NEVER be exposed to the model (100% label giveaway). |
| `7` | `partition` | `str` | No | `{"train", "dev", "eval"}` | `train` | Cross-verification check against source directory. |
| `8` | `duration_sec`| `float` | Yes | $\ge 0.0$ | `4.2815` | Used by `AudioDataset` for multi-window deterministic evaluation slicing. |
| `9` | `sample_rate` | `int` | No | `16000` | `16000` | Verification check. Files not matching 16 kHz are resampled at load time. |

---

## 3. High-Performance Header Probing (`probe_durations`)

To avoid reading multi-gigabyte audio waveforms into memory simply to determine playback length, `src/v6/build_dataset.py` uses a metadata header probing routine:

- **Implementation**: Utilizes `soundfile.info(path)` which reads only the FLAC/WAV container header blocks (e.g. `STREAMINFO` block).
- **Concurrency**: Parallelized using `concurrent.futures.ThreadPoolExecutor(max_workers=16)`.
- **Throughput**: Probes ~66,000 files in under 3.5 seconds on local NVMe storage.
- **Formula**:
  $$\text{duration\_sec} = \frac{\text{info.frames}}{\text{info.samplerate}}$$

---

## 4. Flattening & Namespace Deduplication (`flatten_name`)

In the raw ASVspoof 5 corpus, utterance filenames in `train`, `dev`, and `eval` could theoretically share naming patterns (e.g. generic numbers). When packaging into a flat `audio/` directory for cloud platforms (Kaggle/Colab), flattening ensures global uniqueness while maintaining provenance:

$$\text{Flattened Name} = \text{partition} + \text{"\_\_"} + \text{basename}(\text{raw\_path})$$
- Raw Train: `audio_deepfake_datasets/ASVspoof_5/train/flac_T/T_0001234.flac`
- Exported File: `v6_kaggle_export/audio/train__T_0001234.flac`
- Manifest Reference: `audio/train__T_0001234.flac`

---

## 5. Path Resolution Engine (`resolve_path_column`)

Because manifests may be evaluated locally from the repo root, from inside `src/v6/`, or mounted on Kaggle at `/kaggle/input/<slug>/manifests/`, hardcoded absolute paths cause immediate runtime failures.

`resolve_path_column` resolves paths using the following algorithm:

1. **Fast-Sample Inspection**: Extracts the first 20 non-empty path strings from the manifest.
2. **Absolute Path Check**: If all sample paths are absolute and exist on disk, returns the column unchanged.
3. **Candidate Path Expansion**:
   If paths are relative, tests the 20-sample probe against three candidate roots:
   - Candidate 0: `p` (relative to current working directory)
   - Candidate 1: `os.path.join(manifest_parent, p)`
   - Candidate 2: `os.path.join(os.path.dirname(manifest_parent), p)`
4. **Column-Wide Application**: The candidate function that satisfies 100% of the sample is vectorized across all rows via `.map()`.
5. **Runtime Complexity**: Exactly 60 `os.path.exists()` calls regardless of whether the manifest contains 10,000 or 1,000,000 rows, eliminating per-row filesystem latency during dataset construction.

---

## 6. Multi-Window Evaluation Expansion Contract

During evaluation (`train=False`), long audio files contain acoustic artifacts that may only emerge in specific temporal regions (e.g. vocoder glitches, boundary phase clicks). Slicing only the center or start misses these cues.

`AudioDataset` applies a multi-window deterministic expansion:

- **Activation Condition**: `multi_window=True` and `duration_sec > 2 * (CLIP_SAMPLES / SAMPLE_RATE)` ($> 8.0\text{ s}$).
- **Window Count Formula**:
  $$N_{\text{windows}} = \min\left(\left\lfloor \frac{\text{duration\_sec}}{4.0} \right\rfloor, \; \text{max\_windows}=4\right)$$
- **Index Generation**: For utterance index $i$, generates tuple entries:
  $$\{(i, 0), (i, 1), \dots, (i, N_{\text{windows}}-1)\}$$
- **Window Slicing**:
  $$\text{start\_sample} = \min(w \times 64000, \; L - 64000) \quad \text{for window } w$$
- **Downstream Aggregation**: Per-window logits/scores are collapsed back to a single utterance-level decision via mean aggregation in `aggregate_by_utterance()`.
