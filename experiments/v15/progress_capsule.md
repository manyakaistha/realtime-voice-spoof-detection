# V15 Experiment Progress Capsule

Updated: 2026-12-04T21:19:30+05:30

## Current Status
- **Phase:** Step 4 `12k` Dev Evaluation (`<KAGGLE_ACCOUNT_ALT>/v15-step4-dev-eval-12k`) **COMPLETE — `PASS_STEP4_DEV_EVAL`**. Moving to **Step 5 Calibration (`calibrate_v15` CPU) & T4 Runtime Replay (`deploy_bench`)**.
- **Step 4 12k Dev Eval (`<KAGGLE_ACCOUNT_ALT>/v15-step4-dev-eval-12k`, `wall=6.73m`, `charged=0.1124 h`):** `12,000` finite aligned rows (`scores_sha256` verified). Beat frozen V14 Nes2Net across slices (`overall min_dcf 0.13998 -> 0.13142`, `sel 0.06809 -> 0.06354`, `eer 4.950% -> 4.583%`, `clean 0.04373 -> 0.04087`, `C11_proxy 0.32467 -> 0.29824`, `mimi 0.37841 -> 0.33877`; `cal min_dcf 0.14067 -> 0.13213`, `sel 0.06738 -> 0.06208`, `mimi 0.36588 -> 0.30176`).
- **Step 4 Checkpoint (`v15-step4-nes2net-full`, `5cfj7uph`):** `best_epoch=4` (`sha256="fb3f63c478f3c2894e282f21653dc106859895f56beb7aa36553b67c5a1d5650"`).
- **Step 6 Audio Adapter & Pre-Staging:** Added audited `--audio-index` `.tar.bin` shard support + shard quality-feature support to `src/v15/eval_confirm.py` (`V15 STEP 5-6 SMOKE PASSED`); verified `24,000` F1 FLACs (`3.071 GB`) and extracted `8,000` frozen In-the-Wild `16 kHz mono FLAC`s (`0.642 GB`).
- **Live GPU Quotas (`2026-12-04T15:48:45Z`):**
  - **`<KAGGLE_ACCOUNT_ALT>`:** `used=40.33 h` (`145177.764 s`), `allowed=45.0 h`, **`remaining=4.67 h`** (`3.67 h` usable above `1.00 h` reserve), `reserved=0.0 h`, `pay_to_scale=true`.
  - **`<ACCOUNT_SLUG>`:** `used=39.17 h` (`141008.827 s`), `allowed=45.0 h`, **`remaining=5.83 h`** (`4.83 h` usable above `1.00 h` reserve), `reserved=0.0 h`, `pay_to_scale=true`.

## Completed Milestones
1. **Steps 0–2b:** Baseline V14 verification, `codec_bank_dev_12k` build/verify, `25pct` (`9,398` rows `C01–C10`) & `25pct-priority` (`9,398` rows `C04/C07/C08/C10`) pilot banks, local full `C01–C10` train bank `<EXTERNAL_VOLUME> volume/v15/codec_bank_train_full_c01_c10` (`37,594` rows = `18,797` BF + `18,797` spoof, `verify_report.json` `"status": "verified"`, `files_verified=10`, `0` `C11_proxy`), and local full priority train bank `<EXTERNAL_VOLUME> volume/v15/codec_bank_train_full_priority_c04_c07_c08_c10` (`37,594` rows = `18,797` BF + `18,797` spoof, `C04/C07/C08/C10` only, `verify_report.json` `"status": "verified"`, `files_verified=10`).
2. **Step 3 Initial Pilot (`5f27462`):**
   - `v15-step3-v15-treatment`: errored (`ERROR_C11_PROXY_IN_TRAIN_BANK`, `~0.015 h`).
   - `v15-step3-legacy-control` (`9fhkbgof`, `0.3799 h`), `v15-step3-v15-treatment-r2` (`tuxvvezg`, `0.3901 h`), `v15-step3-pilot-eval-12k` (`gqtn61bh`, `0.2016 h`): `NO_GO_PRECISION` (`macro4 -0.01054 [-0.02485, +0.00297]`).
3. **Code Fixes for Step 3 `rev1` & Step 4 Prep (`5e9bc19`, `1b8f770`, `8222a96`, `d77dbdc`, `2d3573d`):**
   - Excluded `C11_proxy` by default when `mode=="train"`, added `--families` subset filter, and added `WarmupModelEMA` (`min(decay, (1+n)/(10+n))`) via `--ema-warmup`.
   - Added `--save-val-checkpoints` (`epoch_XX.pt` persisted on rank 0 at each `val_epochs` step under active EMA).
   - Fixed mid-epoch `--max-wall-minutes` exit in `src/v15/train.py` (`d77dbdc`, `V15 TRAIN SMOKE PASSED`).
   - Relaxed `_align` in `src/v15/codec_bank.py` to pad `<= 0.5 ms` (`<= 8`-sample) narrowband resampling tail rounding while keeping `>= 9`-sample truncation fail-closed, overlapped DSP/EnCodec execution in `_build_split`, and verified `PASS V15 codec smoke` (`2d3573d`).
4. **Step 3 Revision 1 (`rev1`) Runs & Gate — BOTH `GO`:**
   - `<KAGGLE_ACCOUNT_ALT>/v15-step3-legacy-control-rev1` (`6mmfbqyi`): `wall=26.5617m`, `charged=0.4429 h`, `best_epoch=3` (`sel=0.11259`, `ep4 sel=0.11269`), `12k best`: `min_dcf=0.18297, sel=0.11042, eer=6.900%`; `12k ep4`: `min_dcf=0.18127, sel=0.11295, eer=6.883%`, `io_err=0`, `fir=[0,0,0,24]`. `best_ckpt_sha256="496fea711abc29bcee35ab67cec382890359b97032105e18426618c39d99199d"`, `last_ckpt_sha256="d59581c98097f91d797a3f0f18575f4baac5145f2ccb0111e84d226aa4be5bd3"`, `wandb_dir="<EXTERNAL_VOLUME> volume/v15/kaggle_downloads/step3/v15-step3-legacy-control-rev1/wandb/offline-run-20261204_010203-6mmfbqyi"`.
   - `<KAGGLE_ACCOUNT_ALT>/v15-step3-v15-treatment-rev1` (`6je84uta`): `wall=22.7714m`, `charged=0.3797 h` (`1.0004x`), `best_epoch=4` (`sel=0.09432`, `macro4=0.12725`, `clean=0.07099`), `12k best`: `min_dcf=0.16625, sel=0.09438, eer=6.300%, act_dcf=0.23495, cllr=0.35013`, `io_err=0`, `fir=[0,0,0,24]`. `best_ckpt_sha256="2db72ff73647f5b9bebb6f1f82ce17ac4772c212e57101ceaf23c98f31d0f46b"`, `last_ckpt_sha256="06e2a2585a13e89e232b91fe730b8063df4d997659e5e3841bd78fa4c67fc35f"`, `wandb_dir="<EXTERNAL_VOLUME> volume/v15/kaggle_downloads/step3/v15-step3-v15-treatment-rev1/wandb/offline-run-20261204_020812-6je84uta"`.
   - `<KAGGLE_ACCOUNT_ALT>/v15-step3-pilot-eval-rev1` (`2kk2xbgh`): `wall=14.8578m`, `charged=0.2478 h`, `12,000` dev rows, `peak_allocated=5.8337 GB dec`, `wandb_dir="<EXTERNAL_VOLUME> volume/v15/kaggle_downloads/step3/v15-step3-pilot-eval-rev1/wandb/offline-run-20261204_023709-2kk2xbgh"`.
   - Fail-closed `analyze_dev --mode pilot_gate` (`1,000` draws seed `1337`, `0` discarded):
     - Primary `best_vs_best` (`<EXTERNAL_VOLUME> volume/v15/kaggle_downloads/step3/step3_pilot_gate_rev1.json`): **`GO`**, `failed_checks=[]`, `errors=0`, `macro4 0.18460 -> 0.15857` (**`Δ=-0.02603 [-0.03801, -0.00941]`**), `clean 0.07403 -> 0.06247` (`Δ=-0.01157 [-0.01687, -0.00560]`, `p=1.0`), `C11_proxy 0.52203 -> 0.47577` (`Δ=-0.04626`), held `dac+mimi 0.22137 -> 0.20463` (`dac 0.04846 -> 0.05286`, `mimi 0.39427 -> 0.35639`).
     - Matched `ep4_vs_ep4` (`<EXTERNAL_VOLUME> volume/v15/kaggle_downloads/step3/step3_pilot_gate_rev1_ep4.json`): **`GO`**, `failed_checks=[]`, `errors=0`, `macro4 0.18611 -> 0.15857` (**`Δ=-0.02753 [-0.03603, -0.01008]`**), `clean -0.01327`.
5. **Dual Full-Bank Parity & Epoch-1 Mix Verification (`2026-12-04`):**
   - Exact root pool parity between `codec_bank_train_full_c01_c10` and `codec_bank_train_full_priority_c04_c07_c08_c10`: `37,594` unique `utt_id`s (`18,797` bona fide + `18,797` spoof), `train_root_pool_sha256="1f65df6b4012e3eb1fbd5c06b902f85a5a861dbcf1a6556070f46b06b8f40979"`, `excluded=['T_0000000502']`, `missing_roots=0`, `lookup_utts=37,594`, `0` `C11_proxy`/`dac`/`mimi`/`is_proxy`, `0` utterance/speaker overlap against `experiments/v15/dev_split.json` and `codec_bank_dev_12k`.
   - Epoch-1 `build_epoch_schedule` (`48,000` draws, `seed=2026`, `p_cached_codec=0.55`) realized cached codec shares via `V15TrainDataset`:
     - `bona_fide` (`13,290` cached draws): `C04 16.98%` (`2,257`), `C07 17.47%` (`2,322`), `C08 17.52%` (`2,328`), `C10 17.70%` (`2,352`); `C01 5.12%` (`680`), `C02 4.91%` (`653`), `C03 5.09%` (`676`), `C05 5.37%` (`714`), `C06 5.06%` (`673`), `C09 4.78%` (`635`).
     - `spoof` (`13,119` cached draws): `C04 17.75%` (`2,329`), `C07 17.52%` (`2,298`), `C08 17.65%` (`2,316`), `C10 17.71%` (`2,324`); `C01 4.82%` (`632`), `C02 4.77%` (`626`), `C03 4.61%` (`605`), `C05 5.37%` (`704`), `C06 5.01%` (`657`), `C09 4.79%` (`628`).

## Live GPU Quotas (`2026-12-04T02:57:09Z`)
- **`<KAGGLE_ACCOUNT_ALT>`:** `used=34.99 h` (`125953.183 s`), `allowed=45.0 h`, **`remaining=10.01 h`** (`9.01 h` usable above `1.00 h` reserve), `reserved=0.0 h`, `pay_to_scale=true`. Step 3 rev1 charged total: `1.0704 h`.
- **`<ACCOUNT_SLUG>`:** `used=39.17 h` (`141008.827 s`), `allowed=45.0 h`, **`remaining=5.83 h`** (`4.83 h` usable above `1.00 h` reserve), `reserved=0.0 h`, `pay_to_scale=true`.

## Kaggle Private Datasets (`<KAGGLE_ACCOUNT_ALT>`)
- **Ready:** `v15-frozen-trio-assets`, `v15-smoke-dev-bank`, `v15-train-index-and-banks`, `v15-dev-bank-12k`, `v15-legacy-cpu-cache`, `v15-legacy-gpu-cache`, `v15-train-bank-25pct` (v2), `v15-train-bank-25pct-priority` (v1), `v15-step3-pilot-ckpts` (v1), `v15-step3-pilot-ckpts-rev1` (v1), **`v15-train-bank-full` (v1, `isPrivate=true`, `status="ready"`, `pool_sha=1f65df6b4012e3eb1fbd5c06b902f85a5a861dbcf1a6556070f46b06b8f40979`)**, **`v15-train-bank-full-priority` (v1, `isPrivate=true`, `status="ready"`, `pool_sha=1f65df6b4012e3eb1fbd5c06b902f85a5a861dbcf1a6556070f46b06b8f40979`)**.

## Step 4 Projection & Locked Launch Spec
- **Corrected projection (Audit Finding #5):** `3` non-FIR epochs (`3 × 244.75s × 8`) + `5` FIR epochs (`5 × 283.40s × 8`) + `4` val epochs (`4 × 77.40s`) + startup (`86.11s`) = **`293.4m (4.89 h)` script time** (`~294.0m` with wrapper overhead; `~308m / 5.13 h` with 5% margin) vs `planned_cap_hours=5.80` (`348m` cap). Leaves `~4.2–5.1 h` on `<KAGGLE_ACCOUNT_ALT>` for Step 5 + Step 6 F1.
- **Locked `dataset_sources` (8 datasets, resolving Audit BLOCKER #1):**
  - `trungkinenguyn/asvspoof5-t`
  - `trungkinenguyn/asvspoof5-d`
  - `trungkinenguyn/asvspoof5-protocols`
  - `<KAGGLE_ACCOUNT_ALT>/v15-frozen-trio-assets`
  - `<KAGGLE_ACCOUNT_ALT>/v15-train-index-and-banks`
  - `<KAGGLE_ACCOUNT_ALT>/v15-dev-bank-12k`
  - `<KAGGLE_ACCOUNT_ALT>/v15-train-bank-full`
  - `<KAGGLE_ACCOUNT_ALT>/v15-train-bank-full-priority`
  (Explicitly NO `v14-legacy` caches and NO `kernel_sources`.)
- **Locked `src.v15.train` flags (`torchrun --nproc_per_node=2`, 2×T4, resolving Audit BLOCKER #2):**
  `--exp-id v15-step4-nes2net-full --arch nes2net_x --mode lora --lora-r 16 --arm-policy v15_treatment --schedule-seed 2026 --seed 2026 --epochs 8 --val-epochs 2,4,6,8 --batch-size 32 --eval-batch-size 48 --accum-steps 2 --grad-ckpt --paired-pcl --spoof-per-epoch 24000 --encodec-boost 2 --adv-fir-start-epoch 4 --adv-fir-prob 0.15 --p-cached-codec 0.55 --p-gpu-on-cached 0.40 --p-rir 0.40 --p-musan 0.45 --p-voip-bt 0.25 --p-compound-rir-musan-bt 0.22 --ema-warmup --save-val-checkpoints --save-resume-state --max-wall-minutes 335 --pilot-subset-frac 1.0 --train-codec-table v15-train-bank-full/train_codec_shards.parquet --train-codec-table v15-train-bank-full-priority/train_codec_shards.parquet --train-root-pool-table v15-train-bank-full/train_codec_shards.parquet --corrupt-root-list T_0000000502 --dev-split-json v15-frozen-trio-assets/dev_split.json --dev-table v15-dev-bank-12k/dev_clean_index.parquet --dev-channels-table v15-dev-bank-12k/dev_codec_shards.parquet --out-dir /kaggle/working/production`
- **Post-run collection (Audit LOW #7):** Call `download_and_verify_v15_outputs(..., include_ckpts=True)` so `epoch_{02,04,06,08}.pt`, `best_model.pt`, and `last_model.pt` are downloaded and SHA-verified.

## Takeover update 2026-12-04 (post-Step 5)
- **Live quota (verified, no jobs queued/running):** <KAGGLE_ACCOUNT_ALT> used 40.33 h, remaining 4.67 h; <ACCOUNT_SLUG> used 39.17 h, remaining 5.83 h; reserved 0 on both; reserve 1.0 h each.
- **Step 5 = NO_KEEP / INCONCLUSIVE.** H3 lock gives V15 Nes2Net weight 0.0 (= recalibrated V14 duo), pooled OOF minDCF 0.12000 vs frozen V14 0.11994. Held-codec-excluded refit: H2−V14 in-domain +0.0020 [−0.0013,+0.0055]; C02 1.5×/C09 1.25× vs 1.10× guard; router adds 0 actDCF. Lock marked SUPERSEDED; **18k, F1, external remain sealed and unscored.**
- **Why:** V15 Nes2Net improves alone (0.1400→0.1314) but 41/54 (76%) of its spoof fixes are already caught by the WavLM+AASIST duo (TPR@5%FPR duo 0.975). Gain is redundant in fusion. Script: `experiments/v15/analysis/step5_attribution.py`.
- **Next decision:** no Step-4-sized run fits (≤3.67 h / 4.83 h usable, and confirmation needs most of it). Proposal for a new authorization: apply the codec bank to the dominant member (WavLM-MHFA or XLS-R AASIST) rather than Nes2Net, after dev evidence that the duo's residual errors are codec-driven.
