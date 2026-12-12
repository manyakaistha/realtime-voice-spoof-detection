# V16 Experiment Progress Capsule

Updated: 2026-12-12T19:05:00+00:00

## Mission & Anchor
- **Frozen V14 Baseline (cal panel, n=9,008 / 585 spk):** `minDCF 0.11867`, `EER 4.196%`, `actDCF 0.15484`, `Cllr 0.22112` (18k held-out: `minDCF 0.05255`, `EER 2.042%`).
- **Live Quotas:** `<ACCOUNT_SLUG>` `38.46 h` remaining, `<KAGGLE_ACCOUNT_ALT>` `38.52 h` remaining (`76.98 h` total; `>= 14.0 h` total / `>= 6.0 h` per account hard-reserved for Phase 4).
- **Sealed Panels (UNTOUCHED until Phase 4):** `eval_18k`, `F1_v15_confirm` (`24k`), `F2_reserve`, `external_itw_frozen_manifest` (`8k`), held-out dev `dac` & `mimi`.

## Completed Phases
- **Data & Preflight:** Built & verified `v16-train-bank-c11v2` (16k), `v16-train-bank-neural-codecs` (8k), `v16-ext-mlaad-en-vc` (17,755), and `v16-ext-dfadd-train` (23,200, 1.3 GB). Eliminated FUSE stat bottlenecks (`90b4fbf`, `22.7s` startup).
- **Wave 1 (`7626ab1`, `v16-w1-xlsr-aasist`, `v16-w1-wavlmlarge-mhfa`, `v16-w1-xlsr-nes2net`, `v16-w1-hubertlarge-nes2net`):** All 4 trained cleanly (~2h each) & scored on 12k dev.
- **Wave 1 Calibration & Attribution (`v16-w1-cal`, `n_boot=1000`):**
  - Standalone `cal` (`n=9,008`) proved Wave 1 regressed clean (`clean_bf std` 5x–8x wider: `0.81–1.40` vs V14/V15 `0.11–0.31`) due to unmatched external corpora (spoof-only `asv19la`/`mlaad_en`, RMS-normalized `dfadd`) and disabled paired PCL (`kl=0, cos=0, ls=0, wd=1e-4`).
  - Even with weaker clean, `hyb_v16w_v14a_v16n::safe_router` improved `actDCF` `0.15484 -> 0.14540` (CI `[-0.0171, -0.0008]`), `Cllr` `0.22112 -> 0.20896`, and `A13` misses `-7.68 pp` (`620 -> 564` total errors).
- **Wave 2 Lightweight Branches:**
  - `<ACCOUNT_SLUG>/v16-w2-wavlmbase-mhfa` (`1.15 h`, Ep6 `sel=0.14153`, `clean=0.14505`, `a13=0.68332`, `mimi=0.41754`) downloaded & VERIFIED.
  - `<KAGGLE_ACCOUNT_ALT>/v16-w2-nonssl-cqt` (`1.13 h`, `67.62m`, Ep6 `sel=0.35758`, `clean=0.23182`, `cond_macro=0.51070`, `a13=0.78191`, `mimi=0.62632`) downloaded & SHA-verified (`VERIFIED`).
- **Local CPU Calibration Exploration:** Benchmarked `disagree_quality`, `disagree_only`, `spline_1d`, `pav_1d` against `bosaris_ridge`/`temp_prior_cal`/`safe_router` across 5 speaker-disjoint folds on `cal` (`n=9,008`); none cleared the `>=0.005` `actDCF` + lower `Cllr` + `subgroup_110x` gate, so `src/v16/calibrate_v16.py` stays clean and unmodified.
- **In-flight V16-PCL 4-Slot Wave (`7e60fa6`, 100% ASV5 + all 4 verified codec banks, `bs=8`, `accum=4`, `grad_ckpt`, `epochs=8`, `--paired-kl-frac 1.0`, `pcl_kl=0.25`, `pcl_cos=0.25`, `ls=0.02`, `wd=0.02`):**
  - `<ACCOUNT_SLUG>/v16-pcl-xlsr-aasist-r2` (`RUNNING` cleanly >25m, startup `53.2s`, Gate A `PASS` `281,544` rows, zero OOM)
  - `<ACCOUNT_SLUG>/v16-pcl-wavlmlarge-mhfa` (`QUEUED`)
  - `<KAGGLE_ACCOUNT_ALT>/v16-pcl-xlsr-nes2net` (`QUEUED`)
  - `<KAGGLE_ACCOUNT_ALT>/v16-pcl-hubertlarge-nes2net` (`QUEUED`)

## Next
- Collect all 4 `v16-pcl-*` runs as they complete, evaluate all V16-PCL + WavLM-Base+ + NonSSL checkpoints on 12k dev (`v16-pcl-dev-eval-12k`), run local `src.v16.calibrate_v16` across all deployable portfolios, and advance to Phase 4 (`deploy_bench` + `candidate_lock.json` + one-shot confirmation) once dev gates pass.
