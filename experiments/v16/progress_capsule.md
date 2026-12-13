# V16 Experiment Progress Capsule

Updated: 2026-12-13T03:35:00+00:00

## Mission & Anchor
- **Frozen V14 Baseline (cal panel, n=9,008 / 585 spk):** `minDCF 0.11867`, `EER 4.196%`, `actDCF 0.15484`, `Cllr 0.22112` (18k held-out: `minDCF 0.05255`, `EER 2.042%`).
- **Live Quotas:** `<ACCOUNT_SLUG>` `28.27 h` remaining, `<KAGGLE_ACCOUNT_ALT>` `30.12 h` remaining (`58.39 h` total; `>= 14.0 h` total / `>= 6.0 h` per account hard-reserved for Phase 4).
- **Sealed Panels (UNTOUCHED until Phase 4):** `eval_18k`, `F1_v15_confirm` (`24k`), `F2_reserve`, `external_itw_frozen_manifest` (`8k`), held-out dev `dac` & `mimi`.

## Completed Phases
- **Data & Preflight:** Built & verified `v16-train-bank-c11v2` (16k), `v16-train-bank-neural-codecs` (8k), `v16-ext-mlaad-en-vc` (17,755), and `v16-ext-dfadd-train` (23,200, 1.3 GB). Eliminated FUSE stat bottlenecks (`90b4fbf`, `22.7s` startup).
- **Wave 1 (`7626ab1`) & Wave 1 Calibration (`v16-w1-cal`, `n_boot=1000`):** `NO_KEEP_REPLAN_RECIPE` due to Wave 1 BF tail blowup (`clean_bf std` `0.81–1.40` vs V14/V15 `0.11–0.31`). `hyb_v16w_v14a_v16n::safe_router` proved `actDCF` (`0.14540` vs `0.15484`) and `A13` (`-7.68 pp`) gains once clean is restored.
- **Wave 2 Lightweight Branches:** `<ACCOUNT_SLUG>/v16-w2-wavlmbase-mhfa` (`1.15 h`, Ep6 `sel=0.14153`) and `<KAGGLE_ACCOUNT_ALT>/v16-w2-nonssl-cqt` (`1.13 h`, Ep6 `sel=0.35758`) downloaded & SHA-verified.
- **V16-PCL Wave (`7e60fa6`) & Calibration (`v16-pcl-cal`, `NO_KEEP_REPLAN_W3`):**
  - All 4 PCL runs (`xlsr-aasist-r2` `0.05742`, `wavlmlarge-mhfa` `0.07104`, `xlsr-nes2net` `0.05881`, `hubertlarge-nes2net` `0.08267`) completed & evaluated on 12k dev (`v16-pcl-dev-eval-12k`, `0.74 h`).
  - Collapsed `clean_bf std` down to `0.04–0.09` (tighter than V14 `0.11–0.31`) and slashed held-out `mimi` (`WavLM 0.258->0.182`, `AASIST 0.405->0.267`, `Nes2Net 0.366->0.251`). Best hybrid `sharedW_w14_w16p_a14:ridge` improved point `minDCF 0.11867->0.11674` (`[-0.0053, +0.0018]`), `actDCF 0.15484->0.15038`, `Cllr 0.22112->0.21934`, `clean -0.0044`, `A13 -2.9pp`, failing only `C03`, `C04`, `A15` (`+2.7pp`), and bootstrap CI UB.
  - **Root Causes Diagnosed for Wave 3:** (1) `--label-smoothing 0.02` + `--weight-decay 0.02` clamped logits to `±4.6` vs V14-W2 `-7.89..-8.34`; (2) `V16SingleTransformGpuAug` dropped V14-W2 `GpuAugmentPipeline` (LNL+SSI combo, SNR 5–25, compound RIR+MUSAN+BT, `p_gpu_on_cached`, `jitter_silence`); (3) `v15_full=0.30` starved `C01–C03/C05–C06/C09` to `1.65%` each (`C03`/`C04` breaches).

## Next: Wave 3 (`V16-W3`, ~19.2 h across 5 runs leaving ~39 h)
- Upgrade `src/v16/{data_loader.py,train.py}` with `V16V14GpuAug`, `--aug-mode v14_gpu`, `--jitter-silence`, `--bank-weights v15_full=0.50,v15_priority=0.25,c11v2=0.10,neural_codecs=0.15`, and `--init-checkpoint`, using `--label-smoothing 0.0 --weight-decay 0.01 --view-probs 0.0,0.55,0.45 --paired-kl-frac 1.0`.
- Run 3 from-scratch 8-ep models (`v16-w3-xlsr-aasist`, `v16-w3-wavlmlarge-mhfa`, `v16-w3-xlsr-nes2net`) + 2 low-LR 4-ep codec-adaptation FT models initialized from V14-W2 (`v16-w3-xlsr-aasist-ft`, `v16-w3-wavlmlarge-mhfa-ft`) -> `v16-w3-dev-eval-12k` -> `v16-w3-cal` -> Phase 4 (`deploy_bench` + `candidate_lock.json` + one-shot confirmation).
