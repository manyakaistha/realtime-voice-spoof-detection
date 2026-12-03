# V15 Progress Capsule — Step 2a COMPLETE, Launching Step 2

- **Repo Root:** `<REPO_ROOT>`
- **Scratch / Artifact Root:** `<EXTERNAL_VOLUME> volume/v15`
- **Phase 1 Status:** **COMPLETE & VERIFIED** (Zero Kaggle GPU hours spent)
- **Step 2a Status:** **COMPLETE (`PASS_BS32_ACCUM2`)** — `deploy_bench` adopted `shared_xlsr_trio_fp16` (`179.63 ms` p95, `1.4485 GB` dec); `v15-step2a-train-pilot-r5` (`--batch-size 32 --accum-steps 2`) passed (`7.28 ex/s`, `10.54 GiB` peak alloc, `io_error_count=0`, `1.0042×` 2×T4 billing ratio).
- **Local Bank Status:** `codec_bank_dev_12k` **VERIFIED** (`12,000` rows) & staged as `<KAGGLE_ACCOUNT_ALT>/v15-dev-bank-12k`; `codec_bank_train_full` failed MPS OOM at `2304/18797` pairs (re-plan needed); `stage_v14_legacy_cache` (`task-224`) downloading/staging legacy caches.
- **Smokes Verified:** `v15_train_smoke.py`, `v15_codec_smoke.py`, `v15_analysis_smoke.py`, `v15_step5_6_smoke.py` all PASS (`exit 0`)
- **Ledger:** [experiments.tsv](file://<REPO_ROOT>/experiments/v15/experiments.tsv)
- **Quota Log:** [quota_log.jsonl](file://<REPO_ROOT>/experiments/v15/quota_log.jsonl)

---

## 1. Frozen V14 Anchor & Sealed Eval Disjointness
- **V14 18k CPU Score Replay (`atol=1e-12`, [preregistration.json](file://<REPO_ROOT>/experiments/v15/preregistration.json)):**
  - `min_dcf`: **`0.05255`** (`0.05254999999999996`)
  - `EER`: **`2.04167%`** (`0.02041666666666664`)
  - `act_dcf_llr`: `0.08908` (`0.08908333333333333`), `cllr`: `0.14176` (`0.14176309806534226`)
  - Verified across `18,000` utterances (`6,000` bona fide / `12,000` spoof, `737` speakers), all 4 families (`ADVERSARIAL`, `CLONE`, `TTS`, `VC`), all 12 codecs, and `1000/1000` valid paired & simultaneous identity draws.
- **Sealed Fresh Slices (`0` overlap):**
  - `F1_v15_confirm` (`24,000` roots, sha256 `9a3cef86810c61519be2679db5e5192c7e908ef96dcebcb9f83b17427ac8bbab`): `0` overlap with `3` prior eval manifests, `172` parquets (`18,000` utts, `30,249` seen roots), or `F2_reserve`.
  - `F2_reserve` (`24,000` roots, sha256 `55b5414720d3854d1be893caa0373d4dcd8f66a243e47e7f0a19094209739f32`): `0` overlap.
- **Speaker-Grouped Dev Split ([dev_split.json](file://<REPO_ROOT>/experiments/v15/dev_split.json), sha256 `caedfa3b54bbe93ee520e918eb84c86a8bd053953462f7b81696b429d37933b6`):**
  - `785` dev speakers, `10,000` utterances (`0` train/dev/eval speaker overlap).
  - Checkpoint partition: `196` speakers (`2,405` utts), `2,400`-row proportional panel (`997` BF, `1,403` spoof across `A09–A16`).
  - Calibration partition: `589` speakers (`7,595` utts: `3,001` BF, `4,594` spoof) across `5` speaker-disjoint folds (`116–120` speakers per fold; each fold contains BF + all `A09–A16`).
- **External Benchmark Metadata Freeze ([external_itw_frozen_manifest.csv](file://<REPO_ROOT>/experiments/v15/external_itw_frozen_manifest.csv), sha256 `c2bfe9a26a31e6e03e2a5bc6357634205a32010c6048e0fa80fede165f06370e`):**
  - `SpeechAntiSpoofingBenchmarks/InTheWild` (rev `de7a37f6f222afbce26f96cc99390343c82b9645`, labels sha256 `b243114b126e1a223c9b6bb6c1f3c6dd294698728af83894cae15beb8ace2d7f`), frozen from metadata `notes` only: **`8,000` clips** (`4,000` BF, `4,000` spoof), **`54` both-class speakers** (`>= 30` floor), **`0` ASVspoof 5 protocol metadata matches** (audiovisual/alias overlap unresolved due to pseudonymous ASVspoof IDs). `DFADD` remains diagnostic only (`2` reported speakers).

---

## 2. Live Kaggle Quota (`2026-12-03T21:43Z`) & Reserve Posture
- **`<KAGGLE_ACCOUNT_ALT>`:** `used = 32.33 h` (`116,404.049 s`), `allowed = 45.0 h`, **`remaining = 12.67 h`**, `reserved = 0.0 h`, `pay_to_scale = true`.
  - Step 2a total spend: `deploy_bench` (`0.0965 h`) + `r3` (`0.0173 h`, missing index diagnostic) + `r4` (`0.0351 h`, `bs=64` OOM diagnostic) + `r5` (`0.0371 h`, `bs=32` PASS) = **`0.1860 h`** (`<= 0.40 h` shared Step 2a/5 cap).
  - Verified 2×T4 DDP charged-to-wall billing ratio: **`1.004×`** (`r4`: `1.004×`; `r5`: `133.681s / 133.117s = 1.0042×`), leaving **`11.67 h` usable** above the `1.00 h` reserve.
- **`<ACCOUNT_SLUG>`:** `used = 39.17 h` (`141,008.827 s`), `allowed = 45.0 h`, **`remaining = 5.83 h`**, `reserved = 0.0 h`, `pay_to_scale = true`.
  - With `1.00 h` reserve -> `4.83 h` usable. Planned Step 6 confirmation (`1.25 + 1.75 + 0.80 + 0.80 = 4.60 h`) leaves `0.23 h` (`13.8 min`) margin.
- **Pay-to-scale Mitigation:** `src/v15/train.py` supports `--max-wall-minutes` synchronized DDP self-termination (`wall_limit_reached`) and `--resume-from`. Dropping `kernel_sources` unblocked Kaggle scheduling; all Step 2–4 assets are staged as private datasets.

---

## 3. V14 Checkpoint Residency & Local `deploy_bench` Parity
- **Cached Frozen V14 Assets (SHA-verified in `<EXTERNAL_VOLUME> volume/v15`):**
  - `v14-w2-xlsr-aasist`: `7093fcb47ef7869c4694399ac53802fdb151793a3fce2e1889deccf4337ccbfd`
  - `v14-w2-wavlmlarge-mhfa`: `1d3c088fbc2fef55fb3babe41f13b8b8957b94978f7b76a1ed95a0bf3c298711`
  - `v14-w3-xlsr-nes2net-hard`: `35544b38a5bdf73c04d95ce673c7bb8381509bdaaee5ae5e82cf8aab40669260`
  - `stage4_calibrator_frozen.json`: `3b185d81e8d80f531bfc5e6deaa24a00c1d47ce319f372de309bd975bc09ba2d`
  - `rir_bank.pt` (`5ee8f587...`), `musan_bank.pt` (`74a5f41e...`)
- **Weight-Only FP16 Residency Totals (`preregistration.json`):**
  - `three_separate_models.fp16`: **`1.93948 GB`** decimal (`1.80628 GiB`) -> `< 61 MB` margin under `2.0 GB` decimal limit before activations.
  - `two_backbones_shared_xlsr.fp16`: **`1.30860 GB`** decimal (`1.21873 GiB`) -> `~691 MB` headroom.
- **Step 2a T4 FP16 `deploy_bench` (`<KAGGLE_ACCOUNT_ALT>/v15-step2a-deploy-bench`, `5gejgt8y`, `0.0965 h` charged, `5.78 min` wall):**
  - **`shared_xlsr_trio_fp16` (`ADOPTED`):** `p95 = 179.63 ms` (`<= 250 ms`), `mean = 159.42 ms`, `peak_allocated = 1.4485 GB` dec (`1.3490 GiB <= 2.0 GB`), `peak_reserved = 1.5162 GB` dec, `score_parity_diff = 0.0`, `error_count = 0`, `passes_release_gate = true`.
  - `default_trio_fp16`: **FAILED VRAM** (`peak_allocated = 2.0484 GB` dec `> 2.0 GB`, `p95 = 176.65 ms`, `error_count = 0`).
  - `duo_fp16`: **PASS** (`p95 = 114.01 ms`, `peak_allocated = 1.4001 GB` dec, `error_count = 0`).

---

## 4. Codec Bank Pilot & Real-Data Split Build Forecasts
- **Local Codec Pilot (`<EXTERNAL_VOLUME> volume/v15/codec_bank_pilot`):**
  - `status = "verified"`, `files_verified = 8`, `render_errors = 0`, `excluded_sources = 0` across `C01–C11_proxy`, `dac`, `mimi` (`C09 Q3` proxy disabled).
  - EnCodec CPU vs MPS waveform parity (`1.5, 3.0, 24.0 kbps`, `2` clips): SNR **`60.19` to `119.97 dB`** (`>= 30 dB`); throughput `6.30 utts/s` (MPS) vs `4.72 utts/s` (CPU).
  - **Build Forecasts (Serial CPU, `disk_free_bytes_after_build = 194.42 GB`):**
    - `dev` (`12,000` rows: `6,000` clean + `6,000` coded): `est_wall = 2437.04 s` (`~40.6 min`), `1,586,180,965 B` (`1.59 GB`).
    - `train_matched_25pct` (`9,398` rows): `est_wall = 2009.61 s` (`~33.5 min`), `1,862,905,728 B` (`1.86 GB`).
    - `train_full` (`37,594` rows): `est_wall = 8026.52 s` (`~2.23 h`), `7,451,772,131 B` (`7.45 GB`).
- **Real-Data Partitioned Dev Build + `eval_dev` Check (post-Hydrogen fix):**
  - `codec_bank --mode dev --dev-split-json experiments/v15/dev_split.json --max-dev-rows 360 --n-views 1 --encodec-device mps` -> `180` coded + `180` clean views, `verify_codecs` `status = "verified"` across all 6 partitions (`ckpt` `44` rows/`40` spks; `cal_0..cal_4` `26–28` rows/`22–25` spks), all `A09..A16`, zero cross-partition speaker overlap.
  - `eval_dev --partition ckpt --device cpu` (`smoke_xlsr_nes2net`) exited **0** in `50.36 s` (`88` rows / `44` utts, `ckpt.selection_min_dcf = 0.74173`, offline W&B `8kslhbd4`, `complete.json` verified).

---

## 5. Real XLS-R Training Smoke: Apple MPS Instability vs CPU Pass
- **MPS FP32 (`<EXTERNAL_VOLUME> volume/v15/smoke_real_xlsr_mps`):** `facebook/wav2vec2-xls-r-300m` + `nes2net_x` with paired PCL + WorstCaseFIR passed preflight (`288` LoRA tensors) and steps 0–1 (`grad_norm = 28.873`, `loss_bce = 0.76119`), then hit `FloatingPointError: Non-finite loss at epoch 1, step 2` (`io_error_count = 0`).
- **CPU FP32 (`<EXTERNAL_VOLUME> volume/v15/smoke_real_xlsr_cpu`):** Identical setup completed **exit 0** in `92.639 s` (`optimizer_steps = 2`, `amp_skipped_steps = 0`, `io_error_count = 0`, `best_selection_min_dcf = 0.85547`, `best_model.pt` `31.04 MB`, offline W&B `lztzfb71`), isolating step-2 divergence to Apple MPS FP32 numerics and confirming CUDA T4 training target.

---

## 6. Hydrogen (`mk-jio`) Audit & Phase 2 Pre-Launch Action Items
- Verbatim audit: [phase1_hydrogen_mkjio_audit.md](file://<REPO_ROOT>/experiments/v15/audits/phase1_hydrogen_mkjio_audit.md) (**CONDITIONAL GO**).
- Complete fix & verification mapping: [phase1_hydrogen_resolution.md](file://<REPO_ROOT>/experiments/v15/audits/phase1_hydrogen_resolution.md).

- **Step 2a (`r5`) `PASS_BS32_ACCUM2` (`<KAGGLE_ACCOUNT_ALT>/v15-step2a-train-pilot-r5`, `aowl02lq`, `0.0371 h` charged, `2.22 min` wall):**
  - `--batch-size 32 --accum-steps 2 --grad-ckpt --paired-pcl` passed on 2×T4 DDP (`io_error_count=0`, `4` opt steps / `128` ex at `7.280 ex/s`, `13.89%` data stall, `peak_allocated = 10.538 GiB / 11.315 GB dec`, `peak_reserved = 12.514 GiB`, `loss = 0.9110`, `24` `.tar.bin` dev utts finite, `ratio = 1.0042×`).
  - `r4` (`--batch-size 64 --paired-pcl`) proved OOM (`14.19 GiB / 14.56 GiB`). Step 3/4 locked to `--batch-size 32 --accum-steps 2`.
- **Staged Private Datasets (`<KAGGLE_ACCOUNT_ALT>`):** `v15-frozen-trio-assets`, `v15-smoke-dev-bank`, `v15-train-index-and-banks` (`full_train_index.parquet`, `rir_bank.pt`, `musan_bank.pt`), `v15-dev-bank-12k` (`12,000` verified rows, `1.5 GB`, `ckpt` + `cal_0..cal_4`). `task-224` staging `v15-legacy-cpu-cache` + `v15-legacy-gpu-cache`; `codec_bank_train_full` hit MPS OOM at `2304/18797` pairs (re-plan to fix MPS OOM / use CPU).
- **Next:** Launch Step 2 (`<KAGGLE_ACCOUNT_ALT>/v15-step2-dev-controls`, `eval_dev` on `v15-dev-bank-12k`), then re-plan `codec_bank_train_full` fix + Step 3/4 wall caps.
