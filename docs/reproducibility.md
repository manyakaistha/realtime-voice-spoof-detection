# Reproducibility

What can be reproduced from this repository, what cannot, and how to check that a downloaded bundle is the
one the reported numbers came from.

## 1. Environment

- Python `>=3.11`; `torch>=2.6`, `torchaudio>=2.6`, `transformers>=5.2`, `soundfile>=0.12`, `numpy>=1.24`,
  `scipy>=1.10`, `pyyaml>=6.0`. Optional: `wandb>=0.16` for weight download, `pytest` and `ruff` for
  development. Install with `pip install -e .` (add `'.[wandb]'` or `'.[dev]'`).
- Backbones are resolved from the Hugging Face hub by name (`facebook/wav2vec2-xls-r-300m`,
  `microsoft/wavlm-large`) or from the local cache. Attention runs through SDPA, which is why
  `AttnLoraLinear` exists.
- Reported latency and memory were measured on a single NVIDIA T4 (Kaggle sessions), FP16, with the
  protocol in [methodology](methodology.md) Section 5. Latency on other hardware will differ.
- Metrics are computed in FP64 with NumPy only (no scikit-learn); the ROC and isotonic routines reproduce
  the scikit-learn behaviour that the archived numbers were computed with.
- `PYTHONPATH=src pytest -q` runs **95 offline unit and parity tests** (metric, calibration, windowing,
  quality-feature, model, optimization-parity, and offline bundle checks; 7 bundle-loading tests in
  `tests/test_bundles.py` are skipped unless `RVSD_BUNDLE_DIR` is set). They do not need audio or weights
  beyond small synthetic inputs. In particular, `tests/test_optimizations.py` provides **23 tests**
  verifying FP32 numerical parity (`atol <= 1e-5`), exact frozen `state_dict` key preservation, cache
  invalidation, and batched/prefetched scoring equivalence.

## 2. Bundles and hash verification

`rvsd-score` loads a bundle directory and verifies every checkpoint, the calibrator and (when present) the
candidate lock against the SHA-256 digests in `src/rvsd/configs/v14_ensemble.yaml` and `src/rvsd/configs/v16_ensemble.yaml`
before using any weight. Do not pass `--no-verify` when reproducing reported numbers.

| Artefact | SHA-256 |
|---|---|
| V14 calibrator (BOSARIS-style ridge) | `3b185d81e8d80f531bfc5e6deaa24a00c1d47ce319f372de309bd975bc09ba2d` |
| V16 calibrator (softmin_moe) | `2aac0f837162b58cb54a8344e80331518b9c7275fffcf80b3b469a2a86515c35` |
| V16 candidate lock (immutable) | `923f7cdfb513de58a5f7e3fc1984941731a61aa11fceda1f6ba000b1c3ea8f6b` |
| V16 shared frozen WavLM-Large base | `f53c728eb0e2717a213e8c301d4f7e8c9683a060aa12bd057c0c9915e81ae7f5` |
| V14 member v14-w2-wavlmlarge-mhfa | `1d3c088fbc2fef55fb3babe41f13b8b8957b94978f7b76a1ed95a0bf3c298711` |
| V14 member v14-w2-xlsr-aasist | `7093fcb47ef7869c4694399ac53802fdb151793a3fce2e1889deccf4337ccbfd` |
| V14 member v14-w3-xlsr-nes2net-hard | `35544b38a5bdf73c04d95ce673c7bb8381509bdaaee5ae5e82cf8aab40669260` |
| V16 member v16-w3-wavlmlarge-pcl2w3-ft | `996500cf5472a3afb3dd0511e83e9379aa84c3488d5705d5de06d1db7d3f8a91` |
| V16 member v16-w5-soup-aasist-v14-w4ep2-a30 | `92df22839a0e8fce2884d39c7ac35adf04f28dc57f4b02fe3c4a7e1da7aa94fb` |
| Deploy-bench 50-clip manifest (both benches) | `3b7118a39515c8c12acfafdeb9dd8ddb60a81dca23f273e9c8a2b3577988961b` |
| F2_reserve manifest (pre-registered, never scored) | `55b5414720d3854d1be893caa0373d4dcd8f66a243e47e7f0a19094209739f32` |
| V16 candidate score file, eval_18k | `420aab134812d5838cbbd9da2bdc303721445533f257fd4fb48a0f6909ee8320` |
| V16 candidate score file, F1 | `28a155389aab1fb58d071977ff5e752ae05af97cd0ca5ca735247879ede5a91f` |
| V16 candidate score file, In-the-Wild | `4c69ae2f5c344a72cda8ff2c8d03c80cfe85d63ec04c363630ad63a72a6d701d` |

*Source: `results/frozen_artifacts.json`. The V14 and V16 files are checkpoint files containing LoRA and head
weights only; the pretrained backbones are not part of any bundle.*

The frozen decision threshold in both calibrators is 0.6418538861723947 = ln(1.9).

### Runtime options and parity guarantees

The Python inference API exposes two runtime-optimization controls on `Ensemble.from_bundle(...)` and two throughput controls on `Ensemble.score_files(...)`:

- `Ensemble.from_bundle(bundle, system, *, device="auto", config=None, verify=True, optimize=True, share_backbones=False)`:
  - `optimize=True` (default) enables CUDA TF32 / cuDNN autotuning (`configure_torch_backends`) and folds LoRA deltas into `base_layer.weight` in FP32 via `merge_lora()` (`AttnLoraLinear.merge()`) for standalone detectors in eval mode.
  - `share_backbones=True` (default `False`) pairs remaining same-backbone detectors onto a single frozen SSL base via `SharedBackboneDualHead` (e.g., sharing `XLS-R-300M` across V14's `SLS-AASIST` and `FixedNes2NetX`, matching the `shared_xlsr_trio_fp16` footprint).
- `Ensemble.score_files(paths, *, batch_size=16, num_workers=None)`:
  - Packs windows across files into batches of size `batch_size` (default `16`) and overlaps CPU audio decode, multi-window resampling, and quality-feature extraction via a `ThreadPoolExecutor` (`num_workers=None` defaults to `min(4, len(paths))` when `len(paths) > 1`, else `0`).

All runtime paths preserve the bundle SHA-256 verification gates above (`verify=True`), preserve exact frozen `state_dict` keys (`AttnLoraLinear` auto-unmerges on `.train(True)` and `load_state_dict()`, and `PerLayerNormStack` invalidates its eval affine cache on weight reload or `.train(True)`), and maintain FP32 numerical parity (`atol <= 1e-5`, `rtol <= 1e-5`) verified across all 23 tests in `tests/test_optimizations.py`.

## 3. Rebuilding the sealed panels

No audio, protocol file or utterance list is redistributed here. The panels are constructed from public
corpora, and the construction was fixed before candidate scoring:

| Panel | Construction |
|---|---|
| eval_18k | capped subset of the ASVspoof 5 evaluation partition (18,000 of 680,774 utterances; 6,000 bona fide, 12,000 spoof; 737 bona fide and 367 spoof speakers) |
| F1 | frozen ASVspoof 5 evaluation slice, 24,000 utterances (8,000 bona fide, 16,000 spoof; 737 bona fide and 367 spoof speakers) |
| In-the-Wild | frozen external manifest of 8,000 utterances (4,000 per class) from 54 speakers; the pre-registered plan called for keeping every eligible speaker, a deterministic round-robin sample within class and speaker with seeded hashed ordering, and a floor of at least 30 eligible speakers; the manifest itself is not published |
| F2_reserve | pre-registered manifest hash only; never scored |

Byte-identical reproduction of eval_18k and F1 requires the original utterance lists, which are not
published here. With ASVspoof 5 and In-the-Wild access you can rebuild panels that follow the same rules
and rescore both frozen systems; the numbers will then differ in the usual sampling-noise way and should
be reported as a new panel, not as a replication of the tables in this repository. The score-file hashes
above let anyone holding the original score files confirm which files the comparator consumed.

## 4. What the evaluation pipeline did

1. Both systems were frozen before sealed scoring: checkpoints, calibrator, threshold and the candidate
   lock (with its deploy-bench report hash).
2. Each sealed panel has one candidate score file, whose hash equals the comparator input. No retuning
   followed.
3. The V14 baseline on eval_18k is the archived Stage 5 score file, replayed exactly (the replay check
   passed). The V14 baselines on F1 and In-the-Wild were produced by reference runs of the
   `shared_xlsr_trio_fp16` deployment variant, because the original Stage 5 run covered eval_18k only.
4. A pre-registered comparator applied the decision rule in [methodology](methodology.md) Section 4.
   Download hashes, I/O errors and non-finite scores were verified clean.

Reproduce a comparison on your own scores with `rvsd-eval --scores A.csv --labels labels.csv
--speaker-col speaker_id --compare B.csv --n-boot 1000 --seed 1337`.

## 5. Codec banks

The banks used in V15 and V16 training were built with FFmpeg encoders and neural codecs, with the
encoder identity checked fail-closed (`src/rvsd/codecs/definitions.py` lists the eval condition names and
the encoders each must use). Bank reports, recorded in `results/codec_banks.json`, carry the verification
status, the number of hashed rows, decoded-sample checks, and the counts of sealed-panel overlaps and
banned codecs (all zero). The tooling that rendered the banks is training-side code and is not released.
Pretrained codec models used to render neural conditions are listed in `NOTICE`; DAC and Mimi were
held out of training. The EnCodec 24 kHz checkpoint used for C04 and C07 views has SHA-256
`d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf`, and the Mimi revision was
`89091b3e466eb6a9d11e537bf26b144f194978f7`.

## 6. Experiment archive on W&B

Training, calibration and evaluation runs for V6 to V16 are archived in the W&B project
[https://wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection](https://wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection?nw=pe6aa4v13yf):
114 runs, 89 replayed from offline logs and 25 reconstructed, with 4,054 history rows in total. Four curated workspace views filter out failed/summary-only stubs and separate multi-step training curves from single-step evaluation bar charts: [Overview](https://wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection?nw=pe6aa4v13yf), [Sealed Confirmation & Calibration](https://wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection?nw=uumnvuyn6ro), [SSL Training Curves (V14–V16)](https://wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection?nw=23q3v4og5p6), and [Legacy V9–V12 Progression & Per-Attack EER](https://wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection?nw=93jartf1haw). The
project is currently private because the owning W&B team enforces private projects; access is
available on request. Each run carries its version (`v6` to `v16`), its kind (`train`, `eval`,
`calibration`, `bench`, `analysis`, `smoke`) and an outcome (`keep`, `no_keep`, `not_selected`,
`reference`, `failed`, `aborted`) as tags. Outcomes come from the ledger decision, except for the V14
wave 2 and wave 3 runs: the ledger left those `pending_review` (kept verbatim in each run's
`ledger/decision` summary field), and their tags record whether Stage 4 selected them for the ensemble; sealed confirmation runs are also tagged `sealed`, and the
three V14 members carry `v14-ensemble-member`. Run groups follow the project's ledger (for example
`v14-wave2`, `v15-pilot`, `v16-wave5`, `v16-phase4-confirm`). Configuration paths were rewritten to
`<root>/<last two components>` before upload; no other value was changed.

- **Replayed runs.** These came from offline W&B logs written during the original jobs. Their
  configurations, histories, summaries and logged tables were replayed from those logs.
- **Reconstructed runs, tagged `reconstructed_from_logs`.** For these there was no usable offline run:
  the job predated W&B logging, the offline log was not kept, or the run was a ledger-only record. Their
  metrics were rebuilt from the artefacts that do exist (saved `training_history.json` files, score
  summaries, ledger rows and a version README table) and the run's `source` field says so. Treat them as
  secondary records. They are:
  - V6 and V7 early results, taken from a README table: no training logs exist;
  - V9, V10, V11, V12 and V13 Kaggle training and scoring runs (including the first, checkpoint-invalidated
    V11 run and the V12 run whose development history was invalidated and then rescored);
  - the V14 Wave 1 candidates A to D and the V13 baseline reference, whose logs were lost and which are
    recorded from ledger rows only;
  - V15 launches that failed for configuration reasons (missing index, C11 proxy in the training bank) and
    the two pilot-gate analyses;
  - two V16 preflight smoke runs that failed or were aborted (a FUSE barrier timeout and a FUSE hang).
- **`unlogged` tag.** Runs with no row in any experiment ledger carry `unlogged`: a few V14
  infrastructure benchmarks, V15 council analysis runs, sibling runs of a ledger experiment, and the
  reconstructed V6 to V13 runs, which predate the ledger.

## 7. Regenerating tables and figures

```bash
python docs/figures/make_figures.py                       # draws docs/figures/*.png and *.svg from results/
python docs/figures/make_figures.py --export-results --facts <facts_dir>   # maintainers only
```

The figure stage reads `results/*.json|csv` only. `--export-results` requires the private curated fact
files that the tables were extracted from and is included for transparency, not for users.

## 8. Known gaps

- The exact recipe of the V16 XLS-R weight soup is recorded in run records and is not expanded in this
  repository.
- The quantity of V8 to V9/V14 improvement due to the attention-LoRA fix was not isolated.
- Why the first attempts of two sealed-panel jobs stopped is not recorded.
- The organisers' EnCodec settings and the C11 channel are approximated, not reproduced.
