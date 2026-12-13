# V16 Experiment Progress Capsule

Updated: 2026-12-13T22:56:00+00:00

## Mission & Anchor
- **Frozen V14 Baseline (cal panel, n=9,008 / 585 spk):** `minDCF 0.11867`, `EER 4.196%`, `actDCF 0.15484`, `Cllr 0.22112` (18k held-out: `minDCF 0.05255`, `EER 2.042%`).
- **Live Quotas:** `<ACCOUNT_SLUG>` `11.81 h` remaining (`v16-w3-dev-eval-ft` `RUNNING`), `<KAGGLE_ACCOUNT_ALT>` `13.77 h` remaining (`25.58 h` total; `>= 14.0 h` total / `>= 6.0 h` per account hard-reserved for Phase 4).
- **Sealed Panels (UNTOUCHED until Phase 4):** `eval_18k`, `F1_v15_confirm` (`24k`), `F2_reserve`, `external_itw_frozen_manifest` (`8k`), held-out dev `dac` & `mimi`.

## Completed Phases
- **Data & Preflight:** Built & verified `v16-train-bank-c11v2` (16k), `v16-train-bank-neural-codecs` (8k), `v16-ext-mlaad-en-vc` (17,755), and `v16-ext-dfadd-train` (23,200, 1.3 GB). Eliminated FUSE stat bottlenecks (`90b4fbf`, `22.7s` startup).
- **Wave 1 (`7626ab1`) & Wave 1 Calibration (`v16-w1-cal`):** `NO_KEEP_REPLAN_RECIPE` due to Wave 1 BF tail blowup (`clean_bf std` `0.81–1.40` vs V14/V15 `0.11–0.31`).
- **Wave 2 Lightweight Branches:** `<ACCOUNT_SLUG>/v16-w2-wavlmbase-mhfa` (`1.15 h`, Ep6 `sel=0.14153`) and `<KAGGLE_ACCOUNT_ALT>/v16-w2-nonssl-cqt` (`1.13 h`, Ep6 `sel=0.35758`) downloaded & SHA-verified.
- **V16-PCL Wave (`7e60fa6`) & Calibration (`v16-pcl-cal`, `NO_KEEP_REPLAN_W3`):** Collapsed `clean_bf std` to `0.04–0.09` and slashed `mimi` (`0.258->0.182` WavLM, `0.405->0.267` AASIST, `0.366->0.251` Nes2Net); best `sharedW_w14_w16p_a14:ridge` improved point `minDCF 0.11674`, `actDCF 0.15038`, `Cllr 0.21934`, `clean -0.0044`, `A13 -2.9pp`, blocked by `ls=0.02` logit clamping, missing `GpuAugmentPipeline`, and `v15_full` starvation.
- **Wave 3 (`c9cdf9b`, pure-logit `ls=0.0`, `wd=0.01`, `V16V14GpuAug` + `--jitter-silence`, `bank_weights=0.50/0.25/0.10/0.15`, `paired_kl=0.25/0.25`):**
  - `<KAGGLE_ACCOUNT_ALT>/v16-w3-xlsr-aasist-ft` (**COMPLETE & VERIFIED**, `138.1m` / `2.30 h`, init=`v14_w2_xlsr_aasist.pt`): **Best Ep3 `sel=0.04076`**, `clean=0.01056`, `cond_macro=0.07424`, `a13=0.25600`, `a15=0.14991`, `dac=0.00000`, `C04=0.03333`, `C11_proxy=0.25965`; Ep1 `clean=0.00802 a13=0.24245`.
  - `<KAGGLE_ACCOUNT_ALT>/v16-w3-xlsr-nes2net` (**COMPLETE & VERIFIED**, `244.2m` / `4.07 h`): Best Ep8 `sel=0.05921`, `clean=0.04505`, `cond_macro=0.08886`, `a15=0.14220` (Ep6 `0.12929`), `dac=0.00000`, `C03=0.08276`, `C04=0.03509`.
  - `<ACCOUNT_SLUG>/v16-w3-wavlmlarge-mhfa` (**COMPLETE & VERIFIED**, `295.6m` / `4.93 h`): Best Ep4 `sel=0.07847`, `clean=0.07594`, `cond_macro=0.10312`, `a15=0.14364`, `mimi=0.24211`, `C03=0.10172`; Ep6 `C04=0.07018`.
  - `<ACCOUNT_SLUG>/v16-w3-xlsr-aasist` (**COMPLETE & VERIFIED**, `317.8m` / `5.30 h`): Best Ep4 `sel=0.05718`, `clean=0.03463`, `cond_macro=0.09549`, `dac=0.00000`, `C03=0.08276`; Ep2 `clean=0.03035 a13=0.29401`; Ep8 `cond=0.08899 mimi=0.31579`.
  - `<KAGGLE_ACCOUNT_ALT>/v16-w3-xlsr-nes2net-ft` (**COMPLETE & VERIFIED**, `124.6m` / `2.09 h`, init=`v14_w3_xlsr_nes2net_hard.pt`): **Best Ep3 `sel=0.05640`**, `clean=0.02660`, `cond=0.09419`, `a13=0.29757`, `a15=0.13132`, `mimi=0.34561`, `dac=0.00000`, `C04=0.06842`; Ep1 `clean=0.02513`, `cond=0.09300`, `a13=0.28330`, `a15=0.11900`, `mimi=0.34386`.
  - `<KAGGLE_ACCOUNT_ALT>/v16-w3-wavlmlarge-mhfa-ft` (**COMPLETE & VERIFIED**, `172.6m` / `2.89 h`, init=`v14_w2_wavlmlarge_mhfa.pt`): **Best Ep1 `sel=0.06893`**, `clean=0.04906`, `cond=0.09662`, `a13=0.35370`, `a15=0.14013`, `mimi=0.29649`, `dac=0.03333`, `C03=0.10000`, `C04=0.10351`, `C11_proxy=0.17368`, `coded_fa=0.00401`; Ep2 `mimi=0.29298`.
  - `<ACCOUNT_SLUG>/v16-w3-wavlmlarge-pcl2w3-ft` (**COMPLETE & VERIFIED**, `162.3m` / `2.71 h`, init=`v16_pcl_wavlmlarge_mhfa_best.pt`): **Best Ep1 `sel=0.06619`**, `clean=0.05067`, `cond=0.09158`, `a13=0.33495`, `a15=0.15058`, `mimi=0.24035`, `dac=0.01754`, `C03=0.08276`, `C04=0.10351`, `C11_proxy=0.19298`, `coded_fa=0.00134`; Ep2 `overall=0.12393`, `cond=0.08892`, `a15=0.13132`, `C04=0.08772`, `C11p=0.17544`, `mimi=0.24386`.
  - `<KAGGLE_ACCOUNT_ALT>/v16-w3-dev-eval-12k` (**COMPLETE & VERIFIED**, `77.5m` / `1.29 h`, 14 checkpoints via `<KAGGLE_ACCOUNT_ALT>/v16-w3-ckpts`): Best standalone 12k overall `v16-w3-xlsr-aasist-ft-ep1=0.12525` (`cal=0.12607`, `clean=0.0109`, `A13=0.2153`, `mimi=0.2453`, `cBFFA=0.010`), `v16-w3-xlsr-nes2net-ft-ep1=0.12840` (`cal=0.12940`, `clean=0.0259`, `A13=0.2504`, `mimi=0.2676`), `v16-w3-wavlmlarge-pcl2w3-ft=0.13385` (`mimi=0.2047`, `C10=0.0224`, `cBFFA=0.001`).

## Next
- Running local Mac mini `src.v16.calibrate_v16` (`v16-w3-cal`) -> hand back to plan review (`enter_plan_mode`) before Phase 4 or Wave 4.
