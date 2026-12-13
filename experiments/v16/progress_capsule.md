# V16 Experiment Progress Capsule

Updated: 2026-12-13T02:29:00+00:00

## Mission & Anchor
- **Frozen V14 Baseline (cal panel, n=9,008 / 585 spk):** `minDCF 0.11867`, `EER 4.196%`, `actDCF 0.15484`, `Cllr 0.22112` (18k held-out: `minDCF 0.05255`, `EER 2.042%`).
- **Live Quotas:** `<ACCOUNT_SLUG>` `29.01 h` remaining, `<KAGGLE_ACCOUNT_ALT>` `30.12 h` remaining (`59.13 h` total; `>= 14.0 h` total / `>= 6.0 h` per account hard-reserved for Phase 4).
- **Sealed Panels (UNTOUCHED until Phase 4):** `eval_18k`, `F1_v15_confirm` (`24k`), `F2_reserve`, `external_itw_frozen_manifest` (`8k`), held-out dev `dac` & `mimi`.

## Completed Phases
- **Data & Preflight:** Built & verified `v16-train-bank-c11v2` (16k), `v16-train-bank-neural-codecs` (8k), `v16-ext-mlaad-en-vc` (17,755), and `v16-ext-dfadd-train` (23,200, 1.3 GB). Eliminated FUSE stat bottlenecks (`90b4fbf`, `22.7s` startup).
- **Wave 1 (`7626ab1`) & Wave 1 Calibration (`v16-w1-cal`, `n_boot=1000`):** `NO_KEEP_REPLAN_RECIPE` due to Wave 1 BF tail blowup (`clean_bf std` `0.81–1.40` vs V14/V15 `0.11–0.31`). `hyb_v16w_v14a_v16n::safe_router` proved `actDCF` (`0.14540` vs `0.15484`) and `A13` (`-7.68 pp`) gains once clean is restored.
- **Wave 2 Lightweight Branches:** `<ACCOUNT_SLUG>/v16-w2-wavlmbase-mhfa` (`1.15 h`, Ep6 `sel=0.14153`) and `<KAGGLE_ACCOUNT_ALT>/v16-w2-nonssl-cqt` (`1.13 h`, Ep6 `sel=0.35758`) downloaded & SHA-verified.
- **Local CPU Calibration Exploration:** Benchmarked `disagree_quality`, `disagree_only`, `spline_1d`, `pav_1d` against `bosaris_ridge`/`temp_prior_cal`/`safe_router`; none cleared the `>=0.005` `actDCF` + `Cllr` + `subgroup_110x` gate, so `src/v16/calibrate_v16.py` stays untouched.
- **V16-PCL Upgrade Wave — ALL 4 COMPLETE & VERIFIED (`7e60fa6`, 100% ASV5 + 4 verified codec banks, `bs=8`, `accum=4`, `grad_ckpt`, `epochs=8`, `--paired-kl-frac 1.0`, `pcl_kl=0.25`, `pcl_cos=0.25`, `ls=0.02`, `wd=0.02`):**
  - `<ACCOUNT_SLUG>/v16-pcl-xlsr-aasist-r2` (`280.4m` / `4.67 h`, Best Ep8 `sel=0.05742`, `clean=0.03556`, `cond_macro=0.09593`, `a13=0.31052`, `a15=0.17793`, `coded_bf_fa=0.00535`, `dac=0.00000`, `mimi=0.36491` [Ep6 `0.34737`]).
  - `<ACCOUNT_SLUG>/v16-pcl-wavlmlarge-mhfa` (`311.8m` / `5.20 h`, Best Ep6 `sel=0.07104`, `clean=0.05722`, `cond_macro=0.08844`, `coded_bf_fa=0.00000`, **`mimi=0.20702`**, `C11_proxy=0.19123`, `dac=0.01754`, `a15=0.15753`; Ep4 `a13=0.32830`).
  - `<KAGGLE_ACCOUNT_ALT>/v16-pcl-xlsr-nes2net` (`263.3m` / `4.39 h`, Best Ep6 `sel=0.05881`, `clean=0.03342`, `cond_macro=0.08845`, `a13=0.29761`, `a15=0.15812`, `mimi=0.34737`, `dac=0.00000`, `coded_bf_fa=0.00401`; Ep4 **`clean=0.02794 a13=0.28326`**).
  - `<KAGGLE_ACCOUNT_ALT>/v16-pcl-hubertlarge-nes2net` (`240.8m` / `4.01 h`, Best Ep6 `sel=0.08267` [vs W1 `0.11130`], `clean=0.06484`, `cond_macro=0.11268`, `a13=0.36208`, `dac=0.01754`, `coded_bf_fa=0.00401`; Ep8 `a13=0.35633`).

## Next
- Upload 10 verified V16-PCL / Wave-2 checkpoints to `<KAGGLE_ACCOUNT_ALT>/v16-pcl-ckpts` (shared with `<ACCOUNT_SLUG>`), push `<ACCOUNT_SLUG>/v16-pcl-dev-eval-12k`, run local `src.v16.calibrate_v16` across all deployable portfolios, and advance to Phase 4 (`deploy_bench` + `candidate_lock.json` + one-shot confirmation) once dev gates pass.
