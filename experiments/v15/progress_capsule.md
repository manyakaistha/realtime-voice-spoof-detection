# V15 Progress Capsule — End of Phase 1 (Zero Kaggle GPU Spend)

- **Repo Root:** `<REPO_ROOT>`
- **Scratch / Artifact Root:** `<EXTERNAL_VOLUME> volume/v15`
- **Phase 1 Status:** **COMPLETE & VERIFIED** (Zero Kaggle GPU hours spent)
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

## 2. Live Kaggle Quota (`phase1_complete`) & Reserve Posture
Queried read-only on `2026-12-03T17:32Z` (`0.0` GPU hours spent in Phase 1):
- **`<KAGGLE_ACCOUNT_ALT>`:** `used = 32.15 h`, `allowed = 45.0 h`, **`remaining = 12.85 h`**, `reserved = 0.0 h`, `pay_to_scale = true`.
  - With `1.00 h` reserve -> `11.85 h` usable. Planned Step 2a (`0.40 h`) + Step 2 (`1.50 h`) + Step 3 (`1.50 h`) + Step 4 (`5.80 h`) + F1 (`1.75 h`) = `10.95 h` (`0.90 h` margin).
- **`<ACCOUNT_SLUG>`:** `used = 39.17 h`, `allowed = 45.0 h`, **`remaining = 5.83 h`**, `reserved = 0.0 h`, `pay_to_scale = true`.
  - With `1.00 h` reserve -> `4.83 h` usable. Planned Step 6 confirmation (`1.25 + 1.75 + 0.80 + 0.80 = 4.60 h`) leaves `0.23 h` (`13.8 min`) margin.
- **Pay-to-scale Mitigation:** `src/v15/train.py` now supports `--max-wall-minutes` synchronized DDP self-termination (`wall_limit_reached`) and `--resume-from`. Step 2a **must** verify actual Kaggle 2×T4 charged-quota increment vs wall time before launching Steps 2–4.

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
- **Local CPU Parity ([deploy_bench.json](file://<EXTERNAL_VOLUME>), 6 real >=4s dev FLACs, 2 warmups, 1 run):**
  - `SharedXLSRDualHead` `base_sha256`: `12cf3c8a5f0b684add6c8301cc4ece4ea7cf1887b4c1c8c68f4bc2accbdd1131`.
  - `fp32_max_abs_score_diff_per_head`: `aasist = 0.0`, `nes2net = 0.0`; `deployed_max_abs_diff_vs_separate = 0.0`.
  - Both `default_trio_fp16` (`mean=737.61ms`, `p95=752.64ms`) and `shared_xlsr_trio_fp16` (`mean=731.18ms`, `p95=741.44ms`) achieved `fused_max_abs_diff = 0.0`, `passes_score_parity = true`, `error_count = 0` (`passes_release_gate = false` on CPU as expected).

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

**Before spending any Phase 2 Kaggle GPU hours (`<KAGGLE_ACCOUNT_ALT>`):**
1. Build full local `dev` bank (`12,000` rows, `--dev-split-json experiments/v15/dev_split.json --encodec-device mps`) + verified `train` bank (`25%` `9,398` roots or full `37,594` roots) on Secondary volume and verify via `src.v15.verify_codecs`.
2. Stage private datasets on `<KAGGLE_ACCOUNT_ALT>`:
   - `v14-frozen-trio-v15` (3 SHA-verified V14 checkpoints + `stage4_calibrator_frozen.json` + 50+ `>= 4.0s` dev FLACs & manifest) for Step 2a `deploy_bench` + `eval_dev`.
   - Verified dev codec bank (`dev_codec_000.tar.bin`, etc.) + train codec bank + `rir_bank.pt` / `musan_bank.pt` via `kaggle_ops_v15.stage_codec_bank_dataset`.
3. Launch **Step 2a (`<= 0.40 h`, `<KAGGLE_ACCOUNT_ALT>`)**: verify `.tar.bin` random `os.pread` reads work cleanly on Kaggle Linux, measure actual 2×T4 quota billing rate vs wall clock, benchmark T4 FP16 latency/VRAM across `default_trio_fp16` / `shared_xlsr_trio_fp16` / `duo_fp16`, and benchmark `--batch-size 64 --accum-steps 2` vs `--batch-size 32` (`--grad-ckpt --paired-pcl`, `--throughput-pilot-steps >= 2`).
4. **Decision gates needed after Step 2a:** Choose deploy configuration (`shared_xlsr_trio_fp16` vs `default_trio_fp16` vs `duo_fp16`), confirm Step 3 local batch size & `--max-wall-minutes`, and coordinate `--train-root-pool-table` + `--pilot-subset-frac` (`1.0` if 25% bank, `0.25` if 100% bank) identically on both `legacy_control` and `v15_treatment`.
