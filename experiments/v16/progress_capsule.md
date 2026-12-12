# V16 Experiment Progress Capsule

Updated: 2026-12-12T10:08:26.334774+00:00

## Mission & Anchor
- **Frozen V14 Baseline (cal panel, n=9,008 / 585 spk):** `minDCF 0.11867`, `EER 4.196%`, `actDCF 0.15484`, `Cllr 0.22112` (18k held-out: `minDCF 0.05255`, `EER 2.042%`).
- **Live Quotas:** `<ACCOUNT_SLUG>` ~`39.49 h` remaining, `<KAGGLE_ACCOUNT_ALT>` ~`40.23 h` remaining (~`79.7 h` total; `>= 14.0 h` total / `>= 6.0 h` per account hard-reserved for Phase 4).
- **Sealed Panels (UNTOUCHED until Phase 4):** `eval_18k`, `F1_v15_confirm` (`24k`), `F2_reserve`, `external_itw_frozen_manifest` (`8k`), held-out dev `dac` & `mimi`.

## Completed Phases
- **Data & Preflight:** Built & verified `v16-train-bank-c11v2` (16k), `v16-train-bank-neural-codecs` (8k), `v16-ext-mlaad-en-vc` (17,755), and `v16-ext-dfadd-train` (23,200, 1.3 GB). Eliminated FUSE stat bottlenecks (`90b4fbf`, `22.7s` startup).
- **Wave 1 (`7626ab1`, `v16-w1-xlsr-aasist`, `v16-w1-wavlmlarge-mhfa`, `v16-w1-xlsr-nes2net`, `v16-w1-hubertlarge-nes2net`):** All 4 trained cleanly (~2h each) & scored on 12k dev.
- **Wave 1 Calibration & Attribution (`v16-w1-cal`, `n_boot=1000`):**
  - Standalone `cal` (`n=9,008`) showed Wave 1 regressed clean (`v14-w2-xlsr-aasist clean=0.00861, A13=0.19801` -> `v16-w1-xlsr-aasist clean=0.07185, A13=0.34333`) because V16 Wave 1 diluted clean ASV5 exposure to ~32% (`7.7k/class/ep`) across 6 epochs with `lr_lora=3e-5` (only 144k draws/class vs V14's ASV5-focused LLRD/long clean schedule).
  - Even with weaker clean, `hyb_v16w_v14a_v16n::safe_router` (`v16-w1-wavlmlarge-mhfa + v14-w2-xlsr-aasist + v16-w1-xlsr-nes2net`) improved `actDCF` `0.15484 -> 0.14540` (CI `[-0.0171, -0.0008]`), `Cllr` `0.22112 -> 0.20896`, and `A13` misses `-7.68 pp` (`620 -> 564` total errors), proving calibration & Wave-1 diversity worked where clean didn't bottleneck.
- **In-flight Wave 2 Pre-slots:** `<ACCOUNT_SLUG>/v16-w2-wavlmbase-mhfa` and `<KAGGLE_ACCOUNT_ALT>/v16-w2-nonssl-cqt` launched.

## Next
- Handing back to planning model to adjust recipe (restore ASV5 clean & A13 fidelity while preserving codec/router gains) for final Wave 2 / Wave 3 slots.
