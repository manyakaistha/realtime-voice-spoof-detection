# V16 Experiment Progress Capsule

Updated: 2026-12-13T06:46:00+00:00

## Mission & Anchor
- **Frozen V14 Baseline (cal panel, n=9,008 / 585 spk):** `minDCF 0.11867`, `EER 4.196%`, `actDCF 0.15484`, `Cllr 0.22112` (18k held-out: `minDCF 0.05255`, `EER 2.042%`).
- **Live Quotas:** `<ACCOUNT_SLUG>` `22.16 h` remaining, `<KAGGLE_ACCOUNT_ALT>` `24.76 h` remaining (`46.92 h` total; `>= 14.0 h` total / `>= 6.0 h` per account hard-reserved for Phase 4).
- **Sealed Panels (UNTOUCHED until Phase 4):** `eval_18k`, `F1_v15_confirm` (`24k`), `F2_reserve`, `external_itw_frozen_manifest` (`8k`), held-out dev `dac` & `mimi`.

## Completed Phases
- **Data & Preflight:** Built & verified `v16-train-bank-c11v2` (16k), `v16-train-bank-neural-codecs` (8k), `v16-ext-mlaad-en-vc` (17,755), and `v16-ext-dfadd-train` (23,200, 1.3 GB). Eliminated FUSE stat bottlenecks (`90b4fbf`, `22.7s` startup).
- **Wave 1 (`7626ab1`) & Wave 1 Calibration (`v16-w1-cal`):** `NO_KEEP_REPLAN_RECIPE` due to Wave 1 BF tail blowup (`clean_bf std` `0.81–1.40` vs V14/V15 `0.11–0.31`).
- **Wave 2 Lightweight Branches:** `<ACCOUNT_SLUG>/v16-w2-wavlmbase-mhfa` (`1.15 h`, Ep6 `sel=0.14153`) and `<KAGGLE_ACCOUNT_ALT>/v16-w2-nonssl-cqt` (`1.13 h`, Ep6 `sel=0.35758`) downloaded & SHA-verified.
- **V16-PCL Wave (`7e60fa6`) & Calibration (`v16-pcl-cal`, `NO_KEEP_REPLAN_W3`):** Collapsed `clean_bf std` to `0.04–0.09` and slashed `mimi` (`0.258->0.182` WavLM, `0.405->0.267` AASIST, `0.366->0.251` Nes2Net); best `sharedW_w14_w16p_a14:ridge` improved point `minDCF 0.11674`, `actDCF 0.15038`, `Cllr 0.21934`, `clean -0.0044`, `A13 -2.9pp`, blocked by `ls=0.02` logit clamping, missing `GpuAugmentPipeline`, and `v15_full` starvation.
- **Wave 3 (`c9cdf9b`, pure-logit `ls=0.0`, `wd=0.01`, `V16V14GpuAug` + `--jitter-silence`, `bank_weights=0.50/0.25/0.10/0.15`, `paired_kl=0.25/0.25`):**
  - `<KAGGLE_ACCOUNT_ALT>/v16-w3-xlsr-aasist-ft` (**COMPLETE & VERIFIED**, `138.1m` / `2.30 h`, init=`v14_w2_xlsr_aasist.pt`): **Best Ep3 `sel=0.04076`** (vs PCL `0.05742` & W1 `0.08427`!), `clean=0.01056`, `cond_macro=0.07424`, `a13=0.25600`, `a15=0.14991`, `dac=0.00000`, `C04=0.03333`, `C11_proxy=0.25965`; Ep1 `clean=0.00802 a13=0.24245`.
  - `<ACCOUNT_SLUG>/v16-w3-xlsr-aasist` (`RUNNING`, Ep4 `sel=0.05718 clean=0.03463 a13=0.33025`).
  - `<ACCOUNT_SLUG>/v16-w3-wavlmlarge-mhfa` (`RUNNING`, Ep4 `sel=0.07847 clean=0.07594`).
  - `<KAGGLE_ACCOUNT_ALT>/v16-w3-xlsr-nes2net` (`RUNNING`, Ep6 `sel=0.06168 clean=0.04519 a13=0.36429`, ETA `~07:45Z`).
  - `<KAGGLE_ACCOUNT_ALT>/v16-w3-wavlmlarge-mhfa-ft` (`PUSH_ACCEPTED`, init=`v14_w2_wavlmlarge_mhfa.pt`, `4 ep`).
  - `<KAGGLE_ACCOUNT_ALT>/v16-w3-xlsr-nes2net-ft` (pre-staged for rollover when `xlsr-nes2net` finishes).

## Next
- Check at `~07:51Z`: download & log `xlsr-nes2net` + roll over `xlsr-nes2net-ft`, then collect `wavlmlarge-mhfa`, `xlsr-aasist`, `wavlmlarge-mhfa-ft`, `xlsr-nes2net-ft` -> `v16-w3-dev-eval-12k` -> local `src.v16.calibrate_v16` -> Phase 4 (`deploy_bench` + `candidate_lock.json` + one-shot confirmation).
