---
provider: antigravity (mk-jio)
model: gemini-4-hydrogen-high
taskId: node:delegated-task:command%3Amcp%3A39b24bf4-fb22-40e6-9bce-1f5431076e04%3Adelegate-task%3Ae7999ce8-96d7-4cab-95b9-6b4d6bc122f9
---

Requested model gemini-4-hydrogen; the provider reported running gemini-4-hydrogen-high.

### Executive Verdict

**CONDITIONAL GO for Phase 2** (ready for **Step 2a** `deploy_bench` + throughput/billing preflight on Kaggle once the 3 frozen V14 checkpoints and a 50+ clip `>=4s` dev manifest are staged to `<KAGGLE_ACCOUNT_ALT>`, but **NO-GO for Step 1 full dev/train bank builds, Step 2 dev scoring, or Step 3 matched training** until the `BLOCKER` and `HIGH` issues below are resolved).

Phase 1 verification artifacts (`v15-step0-prereg`, `codec_bank_pilot`, `smoke_real_xlsr_cpu`, `deploy_parity_local`) pass their integrity, hash, disjointness, and FP32 parity checks cleanly. However, inspecting the end-to-end Phase 2 handoffs uncovered one data-partition blocker in `codec_bank.py` (`--mode dev` samples outside `dev_split.json` / `V8_DEV_IDS_PATH`), missing Step 2 dev-scoring orchestration, a Kaggle dataset `.tar` auto-extraction / cross-account checkpoint staging risk, and concrete train-root/batch-size pitfalls in Step 3.

---

### Findings by Severity

#### BLOCKER

1. **`codec_bank.py --mode dev` samples from all 140,950 dev rows instead of `dev_split.json` / `V8_DEV_IDS_PATH`, breaking `train.py` checkpoint validation and Step 2 calibration support**
   - **Location:** [src/v15/codec_bank.py:897-910](<REPO_ROOT>/src/v15/codec_bank.py:897-910), [src/v15/codec_bank.py:1249-1271](<REPO_ROOT>/src/v15/codec_bank.py:1249-1271) (`build_codec_bank`, `read_protocol`), vs. [src/v15/train.py:470-507](<REPO_ROOT>/src/v15/train.py:470-507) (`_load_inputs`) and [src/v15/preregister.py:266-318](<REPO_ROOT>/src/v15/preregister.py:266-318) (`create_dev_split`).
   - **Concrete Impact:** `create_dev_split()` freezes [dev_split.json](<REPO_ROOT>/experiments/v15/dev_split.json) exclusively from the 10,000-row `V8_DEV_IDS_PATH` (`2,405` checkpoint-partition utts across `196` speakers + `7,595` calibration utts across `589` speakers). Meanwhile `codec_bank.py --mode dev` reads all `140,950` rows of `ASVspoof5.dev.track_1.tsv` with no ID filter. If `max_dev_rows=12000, n_views=1` (`6,000` roots) is drawn uniformly from `140,950` rows, only ~7.1% (~426 rows) fall inside `V8_DEV_IDS_PATH` and only ~1.7% (~102 rows) fall inside `dev_ckpt_partition_utterance_ids`. `train.py` lines 472–473 and 490–491 filter both `dev` and `dev_channels` to `dev_ckpt_partition_utterance_ids`, leaving ~102 coded rows across 13 codec families (~8 rows/family) and risking a single-class condition crash at [src/v15/train.py:506-507](<REPO_ROOT>/src/v15/train.py:506-507) (`ValueError: Checkpoint condition ... requires both classes`), while starving Step 2's `dev_cal_folds`. (`smoke_real_xlsr_cpu` bypassed this by passing `--dev-split-json None` and a custom speaker JSON.)
   - **Fix:** Add an explicit `--utt-ids` / `--dev-split-json` / partition-aware root selection option to `codec_bank.py` so `mode="dev"` builds strictly from `dev_split.json` (e.g., balanced checkpoint-panel roots from `dev_2400_panel` + calibration-fold roots from `dev_cal_folds`) and verifies per-condition, per-class, and >=30-speaker support per fold before sealing.

2. **Train codec bank only covers balanced `1:1` roots (`37,594` max vs `182,357` train rows), causing `v15_treatment` to crash unless `--train-root-pool-table` is explicitly coordinated with `--pilot-subset-frac`**
   - **Location:** [src/v15/codec_bank.py:1254-1266](<REPO_ROOT>/src/v15/codec_bank.py:1254-1266) vs. [src/v15/train.py:455-466](<REPO_ROOT>/src/v15/train.py:455-466) and [src/v15/train.py:962-965](<REPO_ROOT>/src/v15/train.py:962-965).
   - **Concrete Impact:** `codec_bank.py --mode train` sets `train_roots = min(totals[0], totals[1]) = 18,797` per class (`37,594` total roots out of `182,357` train rows, omitting `~144,763` spoof rows) and selects roots via `_select_sources` (`stable_hash(seed, label, speaker_id, utt_id)`). In contrast, `train.py` loads all `182,357` rows from `full_train_index.parquet` and samples `pilot_subset_frac` per `(label, attack_id, speaker_id)` via `select_train_roots`, then fails closed at `train.py:965` if any selected root lacks a verified treatment variant. Without passing `--train-root-pool-table` to **both** arms, `v15_treatment` immediately raises `ValueError: Treatment bank lacks verified coverage for ... selected roots`. Conversely, if `--train-subset-frac 0.25` is used to build the bank (`9,398` roots) AND `--pilot-subset-frac 0.25` is also passed to `train.py`, training silently shrinks to `6.25%` (`~2,350` roots).
   - **Fix:** For Step 3/4, pass `--train-root-pool-table` pointing to the built `train_codec_shards.parquet` in **both** `legacy_control` and `v15_treatment` commands, and set `--pilot-subset-frac 1.0` if the bank was already built with `--train-subset-frac 0.25` (or build the full `37,594`-root bank and pass `--pilot-subset-frac 0.25` in Step 3 and `1.0` in Step 4). Note also that restricting `raw_train` to `37,594` roots gives `~4,699` spoof roots in a 25% pilot (`~587` per attack A01–A08), which is sufficient for `spoof_per_epoch=3000`.

---

#### HIGH

1. **No Step 2 batch dev-scoring entrypoint exists in `src/v15/` (`eval_stage5.py` hard-blocks dev manifests)**
   - **Location:** [src/v14/eval_stage5.py:166-180](<REPO_ROOT>/src/v14/eval_stage5.py:166-180) (`_load_and_validate_eval_manifest`); `src/v15/` module inventory.
   - **Concrete Impact:** `src/v14/eval_stage5.py` strictly rejects any manifest with `partition != "eval"`, attacks outside `A17–A32`, or any overlap with `V8_DEV_IDS_PATH`. Meanwhile `src/v15/` has `train.py` (which only scores `dev_ckpt_partition_utterance_ids` during training) and `deploy_bench.py` (single-utterance latency/parity benchmark on `>=4s` raw FLACs), with no standalone batch dev scorer for the frozen trio or V15 candidate on the `<=12k` Step 2 calibration/control bank.
   - **Fix:** Add a dedicated `src/v15/eval_dev.py` (or `--eval-only` path) reusing `V14EvalDataset` + `score_eval_dataset` with DDP support, `--short-policy xfa`, SHA-256 checkpoint verification, `0.85*logit + 0.15*mil_logit` operational blending, and `complete.json` hashing before launching Step 2.

2. **Kaggle dataset upload of `.tar` shards via `stage_and_upload_private_dataset` risks server-side archive auto-extraction**
   - **Location:** [src/v15/kaggle_ops_v15.py:383-431](<REPO_ROOT>/src/v15/kaggle_ops_v15.py:383-431) (`stage_and_upload_private_dataset`), [src/v15/train.py:361-367](<REPO_ROOT>/src/v15/train.py:361-367) (`_portable_table`).
   - **Concrete Impact:** V14 kept its `.tar` shards inside Kaggle *kernel outputs* (`v14-cache-cpu-codecs-idx`, `v14-cache-gpu-encodec-vocos-v2`), not Kaggle Datasets. Kaggle's `datasets create` / `datasets version` backend commonly auto-unpacks `.tar` archives into directories of individual files (even with `--keep-tabular`, which only preserves tabular `.csv`/`.parquet` files). If `dev_codec_000.tar` or `train_codec_000.tar` is unpacked into thousands of `.flac` files, `_portable_table` + `IndexedAudioReader.read_bytes_from_shard` (`os.open`/`os.pread` on `.tar`) will fail immediately with `FileNotFoundError`/`IsADirectoryError` (and recreate Kaggle FUSE I/O stalls).
   - **Fix:** Verify `.tar` preservation on a tiny private test dataset (or during Step 2a) before uploading the 1.6 GB dev / 7.5 GB train banks. If Kaggle unpacks `.tar`, store shards with a non-archive suffix (e.g. `.tar.bin` or `.shard`) or upload via a staging kernel output.

3. **Step 2a (`<KAGGLE_ACCOUNT_ALT>`) cannot attach `<ACCOUNT_SLUG>`'s private V14 frozen checkpoints as `kernel_sources`, and `_discover_checkpoint` vs flat dataset naming will conflict without explicit `--checkpoint` flags**
   - **Location:** [experiments/wave2_spec.json:6-102](<REPO_ROOT>/experiments/wave2_spec.json:6-102), [experiments/wave3_spec.json:67-125](<REPO_ROOT>/experiments/wave3_spec.json:67-125), [src/v15/deploy_bench.py:440-445](<REPO_ROOT>/src/v15/deploy_bench.py:440-445), [src/v15/kaggle_ops_v15.py:394](<REPO_ROOT>/src/v15/kaggle_ops_v15.py:394).
   - **Concrete Impact:** All three frozen V14 checkpoints (`v14-w2-xls-r-300m-sls-aasist-v2`, `v14-w2-wavlm-large-mhfa-disp`, `v14-w3-xls-r-300m-nes2net-x-hard`) are private kernels on `<ACCOUNT_SLUG>`, whereas Step 2a and Step 2 run on `<KAGGLE_ACCOUNT_ALT>`. Uploading all three checkpoints into one flat private dataset on `<KAGGLE_ACCOUNT_ALT>` requires renaming them (cannot all be `best_model.pt`), which breaks `_discover_checkpoint` (`best_model.pt` inside a `kernel_slug` path).
   - **Fix:** Upload the three SHA-verified checkpoints from [v14_frozen_ckpts](<EXTERNAL_VOLUME>) to a private dataset on `<KAGGLE_ACCOUNT_ALT>` under distinct names and pass explicit `--checkpoint NAME=/kaggle/input/...` flags to `deploy_bench.py`. Also stage a 50+ clip dev manifest of **`>= 4.0s` raw FLACs** (since `deploy_bench.py:291` requires `len(pcm) == 64000` from `sf.SoundFile(path)`).

4. **`pay_to_scale: true` on both Kaggle accounts with no wall-clock self-termination guard inside `train.py`**
   - **Location:** [experiments/v15/quota_log.jsonl:1-2](<REPO_ROOT>/experiments/v15/quota_log.jsonl:1-2), [src/v15/kaggle_ops_v15.py:256-265](<REPO_ROOT>/src/v15/kaggle_ops_v15.py:256-265), [src/v15/train.py:865-912](<REPO_ROOT>/src/v15/train.py:865-912).
   - **Concrete Impact:** Both `<ACCOUNT_SLUG>` (`5.83 h` left) and `<KAGGLE_ACCOUNT_ALT>` (`12.85 h` left) have `"pay_to_scale": true`. `push_v15_job` checks available quota before push, but Kaggle does not stop a running kernel at `planned_cap_hours` (e.g., `1.50 h` or `5.80 h`), and dual-T4 billing could run at 1x or 2x wall clock. If a job stalls or overruns, Kaggle will consume the 1h reserve and spill into paid overage.
   - **Fix:** Verify 2×T4 charged-quota increment in Step 2a, and add a `--max-wall-minutes` self-termination / epoch-1 projection check to `train.py` (with clean checkpoint/complete flush before exit) for Step 3 and Step 4.

---

#### MEDIUM

1. **`train.py` defaults (`--batch-size 64`, `--grad-ckpt=False`, `--paired-pcl=False`) diverge from W3 (`--batch-size 32 --grad-ckpt --paired-pcl`) and risk T4 OOM if omitted**
   - **Location:** [src/v15/train.py:875-899](<REPO_ROOT>/src/v15/train.py:875-899) vs. [experiments/wave3_spec.json:93-112](<REPO_ROOT>/experiments/wave3_spec.json:93-112) and [docs/v15_research_plan.md:69](<REPO_ROOT>/docs/v15_research_plan.md:69).
   - **Concrete Impact:** W3 XLS-R + Nes2Net-X used `--batch-size 32` (`16`/GPU, `32` clips/forward with `--paired-pcl`) and `--grad-ckpt`. `train.py` defaults to `--batch-size 64` (`32`/GPU = `64` clips/forward with `--paired-pcl`) and `grad_ckpt=False`, `paired_pcl=False`. Running `64` clips/GPU on a 15 GiB T4 has not been memory-benchmarked (`grad_ckpt=False` will certainly OOM; even with `--grad-ckpt`, `local_bs=32` with PCL needs verification).
   - **Fix:** Explicitly pass `--grad-ckpt --paired-pcl` in Step 3/4, and benchmark `--batch-size 64 --accum-steps 2 --grad-ckpt --paired-pcl` vs `--batch-size 32` peak T4 VRAM in the Step 2a throughput pilot.

2. **`--throughput-pilot-steps` fails if CUDA FP16 `GradScaler` skips a single step on `init_scale=65536`**
   - **Location:** [src/v15/train.py:784-797](<REPO_ROOT>/src/v15/train.py:784-797) and [src/v15/train.py:1044-1045](<REPO_ROOT>/src/v15/train.py:1044-1045).
   - **Concrete Impact:** On CUDA FP16, `GradScaler` starts at `65536.0` and often experiences an overflow backoff on step 0 or 1, incrementing `skipped` rather than `updates`. Line 1044 asserts `epoch_record["optimizer_steps"] != args.throughput_pilot_steps` and raises `RuntimeError`, aborting the Step 2a throughput pilot even though `GradScaler` is working as intended. (Also, unlike `src/v14/train.py:718-721`, `v15/train.py:791` does not `dist.all_reduce(..., MIN)` on `stepped`, though DDP gradient all-reduce keeps ranks aligned.)
   - **Fix:** Allow `updates + skipped == expected` (or `updates >= 1`) in line 1044 while logging `amp_skipped_steps`, and sync `stepped` across DDP ranks as in `v14/train.py`.

3. **Observed MPS FP32 instability (`grad_norm=28.873` at step 1, `Non-finite loss` at step 2) confirms MPS is unsafe for training**
   - **Location:** [smoke_real_xlsr_mps/run_summary.json](<EXTERNAL_VOLUME>), [smoke_real_xlsr_cpu/run_summary.json](<EXTERNAL_VOLUME>), [src/v14/audio_ops.py:389-431](<REPO_ROOT>/src/v14/audio_ops.py:389-431), [src/v15/train.py:772-789](<REPO_ROOT>/src/v15/train.py:772-789).
   - **Observed Evidence:** Both `smoke_real_xlsr_mps` and `smoke_real_xlsr_cpu` ran `torch==2.6.0`, `amp_dtype="fp32"`, `nes2net_x` + `facebook/wav2vec2-xls-r-300m`, `batch_size=4`, `accum_steps=2`, `paired_pcl=True`, `adv_fir_prob=0.5`, `adv_fir_start_epoch=1`, `io_error_count=0`. On CPU, step 1 logged `grad_norm=1.757`, `loss_bce=0.75903`, and completed 2 optimizer steps cleanly in `92.639s` (`best_selection_min_dcf=0.85546875`). On MPS, step 1 produced `grad_norm=28.873` (>16× larger prior to the first optimizer update), clipped/stepped once, and raised `FloatingPointError: Non-finite loss at epoch 1, step 2` (consistent with PyTorch 2.6.0 MPS `rfft`/`SDPA`/`GroupNorm` numerical instability after the first non-zero LoRA weight update).
   - **Mitigation:** Keep all training and GPU validation on CUDA T4 (where `GradScaler`, `autocast("cuda")`, and `GroupNorm`/`PerLayerNormStack`/`V14Criterion` FP32 guards match V14's completed 8-epoch W3 run). Do not use `--device mps` for training.

4. **Default `trio_fp16` (`1.939 GB` weights alone) will almost certainly breach the `2.0 GB` decimal VRAM gate on T4**
   - **Location:** [experiments/v15/preregistration.json:1289-1312](<REPO_ROOT>/experiments/v15/preregistration.json:1289-1312), [src/v15/deploy_bench.py:45-46](<REPO_ROOT>/src/v15/deploy_bench.py:45-46), [src/v15/deploy_bench.py:560-561](<REPO_ROOT>/src/v15/deploy_bench.py:560-561).
   - **Concrete Impact:** `three_separate_models.fp16` is `1.9395 GB` decimal (`1.8063 GiB`) for backbone+head weights alone before activations and CUDA buffers, leaving `<61 MB` under `VRAM_LIMIT_GB = 2.0`. By contrast, `two_backbones_shared_xlsr.fp16` (`shared_xlsr_trio_fp16`) is `1.3086 GB` decimal (`1.2187 GiB`), leaving `~691 MB` headroom.
   - **Mitigation:** Step 2a tests all three variants (`default_trio_fp16`, `shared_xlsr_trio_fp16`, `duo_fp16`) on T4. Be prepared to lock `shared_xlsr_trio_fp16` (and check whether its sequential XLS-R dual pass still clears `p95 <= 250 ms` on T4, since V14's summed single-pass means were already `201.14 ms`).

---

#### LOW

1. **Schema mismatch at `evaluate_pilot_gates` boundary (`codec_family`/`condition` vs `codec_id`) and `paired_min_dcf_bootstrap` external default**
   - **Location:** [src/v15/train.py:583-586](<REPO_ROOT>/src/v15/train.py:583-586), [src/v15/metrics_v15.py:60-65](<REPO_ROOT>/src/v15/metrics_v15.py:60-65), [src/v15/metrics_v15.py:253](<REPO_ROOT>/src/v15/metrics_v15.py:253).
   - **Impact:** `dev_scores/epoch_XX_utt.parquet` saves `condition` and `codec_family`, whereas `prepare_paired_frames` requires `codec_id` by default (`require_codec=True`). External/pilot callers must populate `codec_id` (e.g., from `condition` or `""` for uncoded ITW) or pass `require_codec=False` where appropriate.
2. **No `--resume-from` loader in `train.py`**
   - **Location:** [src/v15/train.py:1103-1109](<REPO_ROOT>/src/v15/train.py:1103-1109).
   - **Impact:** `--save-resume-state` writes `resume_state.pt` cleanly, but no CLI flag loads it to resume an interrupted run.
3. **Minor `quota_log.jsonl` key naming inconsistency (`timestamp_utc` vs `timestamp`)**
   - **Location:** [experiments/v15/quota_log.jsonl:1-2](<REPO_ROOT>/experiments/v15/quota_log.jsonl:1-2) vs. [src/v15/tracking.py:138](<REPO_ROOT>/src/v15/tracking.py:138) (`log_quota_snapshot`).

---

### Verification of Phase 1 Artifacts & Metrics

- **Step 0 Preregistration ([preregistration.json](<REPO_ROOT>/experiments/v15/preregistration.json), byte-identical to [v15-step0-prereg.json](<REPO_ROOT>/experiments/v15/runs/v15-step0-prereg.json)):**
  - **V14 18k Replay:** Exact match (`atol=1e-12`) to [stage5_eval_report.json](<REPO_ROOT>/experiments/v14-stage5-frozen-eval/production/stage5_eval_report.json): `EER = 0.02041666666666664`, `min_dcf = 0.05254999999999996`, `act_dcf_llr = 0.08908333333333333`, `cllr = 0.14176309806534226`; all 4 families and 12 codecs verified; `1000/1000` paired and simultaneous subgroup identity draws valid with `D_obs = 0`, `sim_ub95 = 0`.
  - **Sealed F1/F2 Disjointness:** `F1_v15_confirm` (`sha256: 9a3cef86...8bbab`, `24,000` roots) and `F2_reserve` (`sha256: 55b54147...9f32`, `24,000` roots) verified against `3` prior eval manifests and `172` non-sealed parquets (`30,249` seen roots, `18,000` seen utterances): **`0` prior utterance overlap, `0` prior codec-root overlap, `0` F1/F2 overlap**.
  - **Dev Partition ([dev_split.json](<REPO_ROOT>/experiments/v15/dev_split.json), `sha256: caedfa3b...933b6`):** `785` dev speakers, `10,000` utterances; `196` checkpoint speakers (`2,405` utts, `2,400`-row panel); `589` calibration speakers (`7,595` utts across `5` speaker-disjoint folds, each containing bona fide and `A09–A16`); `0` train/dev/eval speaker overlap.
  - **External ITW Manifest ([external_itw_frozen_manifest.csv](<REPO_ROOT>/experiments/v15/external_itw_frozen_manifest.csv), `sha256: c2bfe9a2...370e`):** Projected from `notes` metadata only (`31,779` total utts, `54` both-class speakers, `0` ASVspoof 5 protocol ID/speaker matches); frozen via round-robin to `8,000` utterances (`4,000` bona fide, `4,000` spoof, `54` both-class speakers >= `30` floor).
- **Codec Bank Pilot ([complete.json](<EXTERNAL_VOLUME>), [pilot_benchmark.json](<EXTERNAL_VOLUME>), [verify_report.json](<EXTERNAL_VOLUME>)):**
  - `status: "verified"`, `8` files verified, `0` render errors, `0` excluded sources.
  - Exact class symmetry (`8` BF / `8` spoof per condition across all `C01–C10`, `25` `C07` pairs, `C11_proxy`, `dac`, `mimi`; `C09 Q3` excluded by default).
  - EnCodec CPU/MPS parity passed (`1.5, 3.0, 24.0 kbps`, SNR `60.19–119.97 dB` > `30 dB` floor).
  - **Forecasts (CPU serial, `disk_free_bytes_after_build = 194.42 GB`):** `dev` (`12,000` rows, `6,000` roots): `~40.6 min` (`2437s`), `1.59 GB`; `train_matched_25pct` (`9,398` rows): `~33.5 min` (`2010s`), `1.86 GB`; `train_full` (`37,594` rows): `~133.8 min` (`8027s`), `7.45 GB`. All fit comfortably on Secondary APFS.
- **CPU Smoke ([smoke_real_xlsr_cpu/run_summary.json](<EXTERNAL_VOLUME>), [training_history.json](<EXTERNAL_VOLUME>), [exposure_history.json](<EXTERNAL_VOLUME>), [complete.json](<EXTERNAL_VOLUME>)):**
  - Completed cleanly in `92.639s` (`startup_sec=4.095s`, `train_wall_sec=32.815s`, `validation_sec=55.485s`, `optimizer_steps=2`, `amp_skipped_steps=0`, `io_error_count=0`, `best_selection_min_dcf=0.85546875`, `fir_triggered_steps=4`). Offline W&B stream + media tables + `complete.json` SHA-256 manifest all present.
- **Local Deploy Parity ([deploy_bench.json](<EXTERNAL_VOLUME>)):**
  - CPU parity (`6` clips, `2` warmups, `1` run) passed with `0.0` max abs diff for `SharedXLSRDualHead` (`fp32_max_abs_score_diff_per_head = 0.0`, `deployed_max_abs_diff_vs_separate = 0.0`) and `0.0` member/fused diff for `default_trio_fp16` and `shared_xlsr_trio_fp16`. (`passes_release_gate: false` on CPU as expected: `p95 = 741–753 ms`, `device = "cpu"`.)

---

### Phase 2 Kaggle Readiness Check

- **Quota Margin (`quota_log.jsonl`):**
  - `<KAGGLE_ACCOUNT_ALT>`: `12.85 h` remaining (`1.00 h` reserve -> `11.85 h` usable; Step 2a `0.40 h` + Step 2 `1.50 h` + Step 3 `1.50 h` + Step 4 `5.80 h` + F1 V15 `1.75 h` = `10.95 h`, leaving **`0.90 h`** margin).
  - `<ACCOUNT_SLUG>`: `5.83 h` remaining (`1.00 h` reserve -> `4.83 h` usable; Step 6 caps = `4.60 h`, leaving **`0.23 h` (`13.8 min`)** margin).
  - Both accounts have `pay_to_scale: true`; Step 2a **must** verify actual 2×T4 charged increment vs wall time before launching Steps 2–4.
- **Linux vs Mac Codec Risks:**
  - Codec banks are built locally on Mac (`pilot_benchmark.json` verified `libopus`, `libmp3lame`, `aac`, `speexenc`, `libvo_amrwbenc`, `libopencore_amrnb`, `encodec`, `dac`, `mimi` locally). If `codec_bank.py` were ever run on Linux/Kaggle, `libvo_amrwbenc`/`libopencore_amrnb`/`speexenc` may be missing from default FFmpeg builds, though `_require_ffmpeg_encoder` + `_amr_frame_modes` fail closed instead of silently substituting AAC.
- **Step-by-Step Readiness:**
  - **Step 2a (`<=0.40 h`, `<KAGGLE_ACCOUNT_ALT>`):**
    - `deploy_bench` must run with `use_ddp=False` (`--device cuda --warmup 10 --clips-per-run 50 --runs 5`), explicit `--checkpoint` paths to the 3 V14 checkpoints staged on `<KAGGLE_ACCOUNT_ALT>`, and a 50+ clip dev manifest of **`>=4.0s` raw FLACs**.
    - For the training throughput/billing check (`src.v15.train --throughput-pilot-steps`), test `--batch-size 64 --accum-steps 2 --grad-ckpt --paired-pcl` vs `--batch-size 32` on 2×T4 (`use_ddp=True`) and patch line 1044's strict `optimizer_steps == throughput_pilot_steps` check against FP16 `GradScaler` initial backoffs.
  - **Step 2 (`<=1.50 h`, `<KAGGLE_ACCOUNT_ALT>`):**
    - Blocked until (a) `codec_bank.py --mode dev` filters to `dev_split.json` (`V8_DEV_IDS_PATH`), (b) Kaggle dataset `.tar` non-extraction is verified, and (c) a dedicated V15 batch dev-scoring script (`src/v15/eval_dev.py`) is added.
  - **Step 3 (`<=1.50 h`, `<KAGGLE_ACCOUNT_ALT>`):**
    - CLI compatibility (`--pilot-subset-frac 0.25 --spoof-per-epoch 3000 --epochs 4 --val-epochs 1,2,3,4 --adv-fir-start-epoch 4`) is present in `src/v15/train.py`, and matched `slot.need_gpu_aug` parity cleanly eliminates the V14 ambient-hardening confound.
    - Requires explicitly passing `--grad-ckpt --paired-pcl --train-root-pool-table <...>` to both arms (and aligning `--pilot-subset-frac` with whether the built train bank is `25%` or `100%` of the `37,594` balanced roots), plus Step 2a verification of `local_bs=32` vs `16` VRAM and wall-clock/billing margins.
