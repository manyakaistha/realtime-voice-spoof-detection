# V15 Experiment Progress Capsule

Updated: 2026-12-04T08:30:40+05:30

## Current Status
- **Phase:** Step 3 (`rev1`) **COMPLETE — `GO`**. Executing Step 4 Preparation Plan (before launching Step 4 Kaggle training).
- **Pre-Step-4 Hold:** Mandatory Hydrogen (`mk-jio`) audit, full dual-bank parity verification, and `v15-train-bank-full` + `v15-train-bank-full-priority` uploads must complete and pass before pushing Step 4.

## Completed Milestones
1. **Steps 0–2b:** Baseline V14 verification, `codec_bank_dev_12k` build/verify, `25pct` (`9,398` rows `C01–C10`) & `25pct-priority` (`9,398` rows `C04/C07/C08/C10`) pilot banks, and local full `C01–C10` train bank `<EXTERNAL_VOLUME> volume/v15/codec_bank_train_full_c01_c10` (`37,594` rows = `18,797` BF + `18,797` spoof, `6.9 GiB`, `verify_report.json` `"status": "verified"`, `0` `C11_proxy`, `files_verified=10`).
2. **Step 3 Initial Pilot (`5f27462`):**
   - `v15-step3-v15-treatment`: errored (`ERROR_C11_PROXY_IN_TRAIN_BANK`, `~0.015 h`).
   - `v15-step3-legacy-control` (`9fhkbgof`, `0.3799 h`), `v15-step3-v15-treatment-r2` (`tuxvvezg`, `0.3901 h`), `v15-step3-pilot-eval-12k` (`gqtn61bh`, `0.2016 h`): `NO_GO_PRECISION` (`macro4 -0.01054 [-0.02485, +0.00297]`).
3. **Code Fixes for Step 3 `rev1` (`5e9bc19`, `1b8f770`):**
   - Excluded `C11_proxy` by default when `mode=="train"`.
   - Added `--families` codec subset filter for dual-bank priority sampling (`~1,117–1,189` realized draws/class on `C04/C07/C08/C10`).
   - Added `WarmupModelEMA` (`min(decay, (1+n)/(10+n))`) via `--ema-warmup`.
4. **Step 3 Revision 1 (`rev1`) Runs & Gate — BOTH `GO`:**
   - `<KAGGLE_ACCOUNT_ALT>/v15-step3-legacy-control-rev1` (`6mmfbqyi`): `wall=26.5617m`, `charged=0.4429 h`, `best_epoch=3` (`sel=0.11259`, `ep4 sel=0.11269`), `12k best`: `min_dcf=0.18297, sel=0.11042, eer=6.900%`; `12k ep4`: `min_dcf=0.18127, sel=0.11295, eer=6.883%`, `io_err=0`, `fir=[0,0,0,24]`. `best_ckpt_sha256="496fea711abc29bcee35ab67cec382890359b97032105e18426618c39d99199d"`, `last_ckpt_sha256="d59581c98097f91d797a3f0f18575f4baac5145f2ccb0111e84d226aa4be5bd3"`, `wandb_dir="<EXTERNAL_VOLUME> volume/v15/kaggle_downloads/step3/v15-step3-legacy-control-rev1/wandb/offline-run-20261204_010203-6mmfbqyi"`.
   - `<KAGGLE_ACCOUNT_ALT>/v15-step3-v15-treatment-rev1` (`6je84uta`): `wall=22.7714m`, `charged=0.3797 h` (`1.0004x`), `best_epoch=4` (`sel=0.09432`, `macro4=0.12725`, `clean=0.07099`), `12k best`: `min_dcf=0.16625, sel=0.09438, eer=6.300%, act_dcf=0.23495, cllr=0.35013`, `io_err=0`, `fir=[0,0,0,24]`. `best_ckpt_sha256="2db72ff73647f5b9bebb6f1f82ce17ac4772c212e57101ceaf23c98f31d0f46b"`, `last_ckpt_sha256="06e2a2585a13e89e232b91fe730b8063df4d997659e5e3841bd78fa4c67fc35f"`, `wandb_dir="<EXTERNAL_VOLUME> volume/v15/kaggle_downloads/step3/v15-step3-v15-treatment-rev1/wandb/offline-run-20261204_020812-6je84uta"`.
   - `<KAGGLE_ACCOUNT_ALT>/v15-step3-pilot-eval-rev1` (`2kk2xbgh`): `wall=14.8578m`, `charged=0.2478 h`, `12,000` dev rows, `peak_allocated=5.8337 GB dec`, `wandb_dir="<EXTERNAL_VOLUME> volume/v15/kaggle_downloads/step3/v15-step3-pilot-eval-rev1/wandb/offline-run-20261204_023709-2kk2xbgh"`.
   - Fail-closed `analyze_dev --mode pilot_gate` (`1,000` draws seed `1337`, `0` discarded):
     - Primary `best_vs_best` (`<EXTERNAL_VOLUME> volume/v15/kaggle_downloads/step3/step3_pilot_gate_rev1.json`): **`GO`**, `failed_checks=[]`, `errors=0`, `macro4 0.18460 -> 0.15857` (**`Δ=-0.02603 [-0.03801, -0.00941]`**), `clean 0.07403 -> 0.06247` (`Δ=-0.01157 [-0.01687, -0.00560]`, `p=1.0`), `C11_proxy 0.52203 -> 0.47577` (`Δ=-0.04626`), held `dac+mimi 0.22137 -> 0.20463` (`dac 0.04846 -> 0.05286`, `mimi 0.39427 -> 0.35639`).
     - Matched `ep4_vs_ep4` (`<EXTERNAL_VOLUME> volume/v15/kaggle_downloads/step3/step3_pilot_gate_rev1_ep4.json`): **`GO`**, `failed_checks=[]`, `errors=0`, `macro4 0.18611 -> 0.15857` (**`Δ=-0.02753 [-0.03603, -0.01008]`**), `clean -0.01327`.

## Live GPU Quotas (`2026-12-04T02:57:09Z`)
- **`<KAGGLE_ACCOUNT_ALT>`:** `used=34.99 h` (`125953.183 s`), `allowed=45.0 h`, **`remaining=10.01 h`** (`9.01 h` usable above `1.00 h` reserve), `reserved=0.0 h`, `pay_to_scale=true`. Step 3 rev1 charged total: `1.0704 h`.
- **`<ACCOUNT_SLUG>`:** `used=39.17 h` (`141008.827 s`), `allowed=45.0 h`, **`remaining=5.83 h`** (`4.83 h` usable above `1.00 h` reserve), `reserved=0.0 h`, `pay_to_scale=true`.

## Kaggle Private Datasets (`<KAGGLE_ACCOUNT_ALT>`)
- Ready: `v15-frozen-trio-assets`, `v15-smoke-dev-bank`, `v15-train-index-and-banks`, `v15-dev-bank-12k`, `v15-legacy-cpu-cache`, `v15-legacy-gpu-cache`, `v15-train-bank-25pct` (v2), `v15-train-bank-25pct-priority` (v1), `v15-step3-pilot-ckpts` (v1), `v15-step3-pilot-ckpts-rev1` (v1).
- Pending Step 4 datasets: `v15-train-bank-full` (verified locally at `<EXTERNAL_VOLUME> volume/v15/codec_bank_train_full_c01_c10`), `v15-train-bank-full-priority` (to build at `<EXTERNAL_VOLUME> volume/v15/codec_bank_train_full_priority_c04_c07_c08_c10`).

## Step 4 Projection & Next Gates
- **Projection from `v15-step3-v15-treatment-rev1`:** `train=271.4m + val_4ep=5.2m + startup=1.5m = 278.0m (4.63 h)` (conservative `~293.8m / 4.90 h` with wrapper overhead) vs `348m (5.80 h)` cap.
- **Step 4 planned config:** `8` epochs, `24k+24k/ep`, `val-epochs 2,4,6,8`, `--batch-size 32 --accum-steps 2 --grad-ckpt --paired-pcl`, `--ema-warmup`, `--save-val-checkpoints`, `--max-wall-minutes 335`, `--save-resume-state`.
- **Step 4 Prep Checklist:**
  1. Commit & push Step 3 `rev1` logs/ledger/capsule.
  2. Add `--save-val-checkpoints` (`epoch_XX.pt`) in `src/v15/train.py` + smoke test in `tests/v15_train_smoke.py`.
  3. Build full priority bank (`C04,C07,C08,C10`), upload `v15-train-bank-full`, and run read-only Hydrogen (`mk-jio`) Pre-Step-4 audit.
  4. Verify dual full banks + priority draw mix, upload `v15-train-bank-full-priority`, archive audit, and hand back before launching Step 4.
