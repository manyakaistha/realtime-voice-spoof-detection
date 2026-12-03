# Phase 1 Hydrogen Audit Resolution

- **Audit Source:** [phase1_hydrogen_mkjio_audit.md](file://<REPO_ROOT>/experiments/v15/audits/phase1_hydrogen_mkjio_audit.md) (`antigravity` / `mk-jio`, `gemini-4-hydrogen-high`)
- **Audit Verdict:** **CONDITIONAL GO for Phase 2** (blocked full dev/train codec bank builds, Step 2 dev scoring, and Step 3 matched training until BLOCKER and HIGH items were closed).
- **Resolution Status:** All code/test BLOCKER, HIGH, MEDIUM, and LOW items applicable locally are resolved and verified with **zero Kaggle GPU spend** (`charged_gpu_hours = 0.0`). Operational Kaggle items (`HIGH 3`, `MEDIUM 1`, `MEDIUM 4`, live `.tar.bin` / billing verification) have concrete Step 2a gate checks ready for Phase 2.

---

## Findings Resolution Matrix

### BLOCKER

1. **`codec_bank.py --mode dev` sampled outside `dev_split.json` / `V8_DEV_IDS_PATH`**
   - **Code changes:**
     - [codec_bank.py](file://<REPO_ROOT>/src/v15/codec_bank.py#L1133-L1450): added `dev_split_json: Path | None = None` (`--dev-split-json`), `DEV_PARTITIONS`, `DEV_PARTITION_FOLDS`, `_allocate_pairs`, and `dev_partition_ids`. In `mode="dev"`, splits strictly across the six disjoint partitions (`ckpt` + `cal_0..cal_4`), rejects missing/duplicate/cross-partition utterance or speaker IDs, selects sources per partition via `_select_sources`, tags both `dev_codec_shards.parquet` and `dev_clean_index.parquet` with `dev_partition` and `cal_fold`, re-hashes `dev_split.json`, and records `dev_split_json`, `dev_split_sha256`, and `dev_partitions` in `complete.json`.
     - [verify_codecs.py](file://<REPO_ROOT>/src/v15/verify_codecs.py#L234-L351): added `_verify_dev_partitions` validating zero nulls/integral folds/consistent tags, zero cross-partition speaker overlap, dual-class `{0, 1}` coverage in `ckpt`, `dev_split.json` SHA-256 + partition membership, and `>= 30` speaker support check on `cal_k` partitions when `roots_per_class >= 30`.
     - [v15_codec_smoke.py](file://<REPO_ROOT>/tests/v15_codec_smoke.py#L280-L357): added `test_dev_split` verifying 6-partition independent and combined schedules plus semantic tamper rejection.
   - **Verification:** `tests/v15_codec_smoke.py` (`PASS dev split build: 840 coded + 12 clean rows tagged across 6 partitions`, exit 0) plus real-audio run `codec_bank --mode dev --dev-split-json experiments/v15/dev_split.json --max-dev-rows 360` -> `verify_codecs` (`status="verified"`, `180` coded + `180` clean rows, `A09..A16` covered in every partition, `40` ckpt speakers, `22–25` speakers per `cal_k` fold, zero leakage).

2. **Train bank 1:1 balanced pool (`37,594` max roots vs `182,357` train rows) + double-subsampling hazard**
   - **Code changes:**
     - [codec_bank.py](file://<REPO_ROOT>/src/v15/codec_bank.py#L1425-L1427): records `train_subset_frac` and `train_pool_roots_per_class` in `complete.json` (`splits["train"]`) when `mode="train"`.
     - [verify_codecs.py](file://<REPO_ROOT>/src/v15/verify_codecs.py): validates `train_subset_frac in (0, 1]` and pool size bounds when present.
     - [train.py](file://<REPO_ROOT>/src/v15/train.py#L468-L484): added `--allow-nested-subset` CLI flag; `_load_inputs` checks sibling `complete.json` of `--train-root-pool-table` and raises `ValueError` if `pilot_subset_frac < 1.0` is combined with a subsampled bank (`train_subset_frac < 1.0`) unless `--allow-nested-subset` is set; missing treatment coverage error explicitly instructs passing `--train-root-pool-table` to both arms.
   - **Verification:** `tests/v15_train_smoke.py` (`PASS nested --pilot-subset-frac is rejected on a subsampled bank and the treatment-bank hint is explicit`, exit 0).
   - **Phase 2 operating rule:** Pass `--train-root-pool-table` pointing to `train_codec_shards.parquet` to **both** `legacy_control` and `v15_treatment` arms, and set `--pilot-subset-frac 1.0` if using a 25%-built bank (`9,398` roots) or `0.25` if using the full balanced bank (`37,594` roots).

---

### HIGH

1. **Missing Step 2 batch dev-scoring entrypoint (`eval_stage5.py` blocks dev manifests)**
   - **Code changes:** Created [eval_dev.py](file://<REPO_ROOT>/src/v15/eval_dev.py#L38-L275) (`python -m src.v15.eval_dev`) supporting single-GPU/CPU and DDP evaluation over `--partition {all,ckpt,cal}`, `--dev-split-json` membership & fold validation, SHA-256 checkpoint & calibrator verification (`V14_FROZEN_SPECS` + `:EXPECTED_SHA256` + `--expected-calibrator-sha256`), `0.85*logit + 0.15*mil_logit` consistency checks against `apply_calibrator`, per-partition/per-fold (`ckpt`, `cal`, `cal_0..cal_4`, overall) reports (`eer`, `min_dcf`, `act_dcf`, `cllr`), offline W&B, and SHA-256 `complete.json`.
   - **Verification:** `tests/v15_train_smoke.py` (`PASS eval_dev scores two checkpoints plus a frozen calibrator on a .tar.bin dev bank with split/leakage guards`, exit 0) AND real-data run `eval_dev --exp-id v15-local-dev-split-eval-smoke --partition ckpt --device cpu` against `<EXTERNAL_VOLUME> volume/v15/smoke_dev_split_bank` (`exit 0`, `88` dev rows / `44` utts across all 12 condition groups, `dev_eval_report.json` + `complete.json` + offline W&B `8kslhbd4`).
   - **Note on `dev_split.json` utterance count (`9,995` vs `10,000`):** `dev_2400_panel` (2,400) + `dev_cal_folds` (7,595) totals 9,995 IDs (`5` extra IDs in `dev_ckpt_partition_utterance_ids` of `2,405` are outside `dev_2400_panel`). Building the Step 2 dev bank via `codec_bank.py --mode dev --dev-split-json experiments/v15/dev_split.json` ensures 100% of rows fall inside those 9,995 IDs.

2. **Kaggle Datasets `.tar` archive auto-extraction risk**
   - **Code changes:**
     - [kaggle_ops_v15.py](file://<REPO_ROOT>/src/v15/kaggle_ops_v15.py#L385-L479): added `rename_tar_to_bin: bool = False` on `stage_and_upload_private_dataset` and added `stage_codec_bank_dataset` verifying `verify_report.json["status"] == "verified"` and every `complete.json["files"]` SHA-256 before staging `shards/*.tar` hard-linked as `<basename>.tar.bin`.
     - [train.py](file://<REPO_ROOT>/src/v15/train.py#L355-L376): updated `_portable_table` to probe `nested` -> `flat` -> `flat + ".bin"` -> `flat + ".shard"` before failing closed. (`eval_dev.py` reuses `_portable_table`.)
     - [.gitignore](file://<REPO_ROOT>/.gitignore#L62-L69): added `*.tar.bin` and `*.shard`.
   - **Verification:** `tests/v15_train_smoke.py` (`PASS codec bank stages .tar as .tar.bin with verified SHAs and portable reads from the flat copy`, exit 0, including real `IndexedAudioReader` reads from `.tar.bin`).

3. **Cross-account `<KAGGLE_ACCOUNT_ALT>` access & checkpoint discovery for V14 checkpoints + `>=4s` manifest**
   - **Status (Operational Phase 2 Gate):** Resolved via CLI workflow: upload the 3 SHA-verified checkpoints from `<EXTERNAL_VOLUME> volume/v15/v14_frozen_ckpts` (`7093fcb4...`, `1d3c088f...`, `35544b38...`) + frozen calibrator (`stage4_calibrator_frozen.json`, `3b185d81...`) + 50+ raw `>= 4.0s` dev FLACs & manifest to a single private `<KAGGLE_ACCOUNT_ALT>` dataset before Step 2a, and pass explicit `--checkpoint NAME=/kaggle/input/...` flags to `deploy_bench.py` and `eval_dev.py`.

4. **`pay_to_scale: true` overrun exposure / missing wall-clock self-termination**
   - **Code changes:** [train.py](file://<REPO_ROOT>/src/v15/train.py#L735-L860), [train.py](file://<REPO_ROOT>/src/v15/train.py#L1125-L1285): added `--max-wall-minutes` (`float`, default `0.0`), `_wall_limit_reached` using DDP rank-0 broadcast so all ranks stop cleanly together at epoch boundaries (`epoch > start_epoch`) or mid-epoch optimizer updates, saving `last_model.pt` (+ `resume_state.pt` without unlinking it even when `--cleanup-resume-on-finish` is set), falling back cleanly if `best_model.pt` has not yet been written, and recording `run_status="wall_limit_reached"` + `complete.json`.
   - **Verification:** `tests/v15_train_smoke.py` (`PASS --max-wall-minutes stops mid-epoch and at boundaries, keeps resume state, and --resume-from finishes`, exit 0).
   - **Phase 2 gate:** Measure 2×T4 quota increment vs wall time in Step 2a before launching Steps 2–4, and always pass `--max-wall-minutes` safely below each run's cap.

---

### MEDIUM

1. **`train.py` defaults vs W3 (`--batch-size 64`, `--grad-ckpt=False`, `--paired-pcl=False`)**
   - **Status (Operational Phase 2 Gate):** Kept defaults untouched for unit backwards compatibility; always pass `--grad-ckpt --paired-pcl` explicitly in Step 2a/3/4 and benchmark `--batch-size 64 --accum-steps 2` vs `--batch-size 32` peak T4 VRAM in Step 2a before Step 3.

2. **Throughput pilot intolerance of FP16 `GradScaler` initial backoffs & un-synced DDP `stepped`**
   - **Code changes:** [train.py](file://<REPO_ROOT>/src/v15/train.py#L825-L837), [train.py](file://<REPO_ROOT>/src/v15/train.py#L1145-L1150): added DDP `dist.all_reduce(..., ReduceOp.MIN)` across ranks on `local_stepped`; updated throughput pilot check to verify `optimizer_steps + amp_skipped_steps == args.throughput_pilot_steps and optimizer_steps >= 1`. (Use `--throughput-pilot-steps >= 2` on T4.)
   - **Verification:** `tests/v15_train_smoke.py` (`PASS throughput pilot tolerates an initial GradScaler backoff (updates + skipped == requested steps)`, exit 0).

3. **Apple MPS FP32 numerical instability (`grad_norm=28.873` -> step 2 NaN)**
   - **Status (Mitigation Locked):** Replicated only on `--device mps` with `facebook/wav2vec2-xls-r-300m` + `nes2net_x` (`<EXTERNAL_VOLUME> volume/v15/smoke_real_xlsr_mps/run_summary.json`), whereas the identical command passed cleanly on `--device cpu` (`<EXTERNAL_VOLUME> volume/v15/smoke_real_xlsr_cpu/run_summary.json`, `92.639s`, `io_error_count=0`). Keep all local/remote neural training on CUDA T4 (or CPU for micro-smokes); continue using MPS only for EnCodec waveforms (verified `>= 60.19 dB` SNR).

4. **`default_trio_fp16` (`1.9395 GB` decimal weights) proximity to `2.0 GB` VRAM gate**
   - **Status (Mitigation Ready):** Local CPU FP32 parity (`deploy_parity_local/deploy_bench.json`) verified exact `0.0` max abs score diff for `SharedXLSRDualHead` (`shared_xlsr_trio_fp16`, `1.3086 GB` decimal weights). Step 2a benchmarks `default_trio_fp16`, `shared_xlsr_trio_fp16`, and `duo_fp16` on live T4 CUDA FP16 for latency (`p95 <= 250 ms`) and peak VRAM (`<= 2.0 GB` decimal).

---

### LOW

1. **`dev_scores` missing `codec_id` for `metrics_v15.prepare_paired_frames`:** Fixed in [train.py](file://<REPO_ROOT>/src/v15/train.py#L604-L605) (sets `codec_id = condition` on both `utterances` and `windows`); verified in `tests/v15_train_smoke.py`.
2. **Missing `--resume-from` loader:** Added `--resume-from` in [train.py](file://<REPO_ROOT>/src/v15/train.py#L1086-L1108) (restores model trainable state, optimizer, scheduler, scaler, EMA, `global_step`, `best_epoch`, `best_key`, and validates matching `arch`/`backbone`/`mode`/`lora_r`); verified in `tests/v15_train_smoke.py`.
3. **Quota log timestamp key mismatch (`timestamp_utc` vs `timestamp`):** Noted; `tracking.py::log_quota_snapshot` writes `timestamp` consistently (`quota_log.jsonl` lines 3–4). Downstream consumers should accept either `timestamp` or `timestamp_utc`.

---

## Final Post-Fix Verification Results

All checks ran locally (`HF_HUB_OFFLINE=1 WANDB_MODE=offline`) with **zero changes to `src/v14/**`** and **zero Kaggle GPU spend**:

| Check | Command | Latest Result (after touching its files) |
| :--- | :--- | :--- |
| Step 0 prereg & metrics | `.venv/bin/python tests/v15_step0_verify.py` | **PASS** — Ran 8 tests in 24.972s OK, exit 0 |
| Step 1 codec suite & split guard | `.venv/bin/python tests/v15_codec_smoke.py` | **PASS** — `PASS V15 codec smoke`, exit 0 (ran after Batch 1; no Batch 2 edits touched codec files) |
| Step 2/3/eval smoke suite | `.venv/bin/python tests/v15_train_smoke.py` | **PASS** — `V15 TRAIN SMOKE PASSED`, exit 0 |
| Real dev split build + verify | `codec_bank --mode dev --dev-split-json ... --max-dev-rows 360` + `verify_codecs` | **PASS** — `status="verified"`, `180` coded + `180` clean rows across `ckpt` + `cal_0..cal_4`, exit 0 |
| Real dev split scoring (CPU) | `eval_dev --partition ckpt --device cpu` | **PASS** — `88` ckpt rows scored (`wall_sec=50.357s`, `dev_eval_report.json` + `complete.json` + W&B `8kslhbd4`), exit 0 |
