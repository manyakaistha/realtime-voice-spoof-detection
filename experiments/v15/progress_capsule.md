# V15 Progress Capsule — Step 3 Matched Pilot COMPLETE (`NO_GO` Precision Gate)

- **Repo Root:** `<REPO_ROOT>`
- **Scratch / Artifact Root:** `<EXTERNAL_VOLUME> volume/v15`
- **Phase 1 & Step 2a:** **COMPLETE & VERIFIED** (`shared_xlsr_trio_fp16` adopted; `--batch-size 32 --accum-steps 2` passed at `1.0042×` 2×T4 billing)
- **Step 2 Status:** **COMPLETE (`PASS_CONTROLS`)** — `v15-step2-dev-controls-r2` (`gempfxh9`) scored all `12,000` dev rows across all `14` conditions & `6` partitions (`34.62 min` wall, `0.5772 h` charged); `analyze_dev --mode controls` finished.
- **Step 3 Status:** **COMPLETE — `NO_GO` (`failed_checks=['macro_ci_high_below_zero']`)**
  - Every point estimate, exposure parity check, and safety guard improved or passed (`C04/C07/C08/C10` macro `0.23677 -> 0.22623`, **`Δ = -0.01054`**, `clean Δ = -0.02700`, `C11_proxy Δ = -0.00705`, held-out `dac Δ = -0.02511`, `mimi Δ = -0.00837`), but the `1,000`-draw paired speaker 95% CI **`[-0.02485, +0.00297]`** crossed zero (`+0.00297`). Per §5 fail-closed gate, Step 4 is held pending planner decision.
- **Ledger:** [experiments.tsv](file://<REPO_ROOT>/experiments/v15/experiments.tsv)
- **Quota Log:** [quota_log.jsonl](file://<REPO_ROOT>/experiments/v15/quota_log.jsonl)

---

## 1. Frozen V14 Anchor & Sealed Eval Disjointness
- **V14 18k CPU Score Replay (`atol=1e-12`, [preregistration.json](file://<REPO_ROOT>/experiments/v15/preregistration.json)):**
  - `min_dcf`: **`0.05255`**, `EER`: **`2.04167%`**, `act_dcf_llr`: `0.08908`, `cllr`: `0.14176` across `18,000` utts (`737` speakers), all 4 families, all 12 codecs, `1000/1000` valid draws.
- **Sealed Fresh Slices (`0` overlap):** `F1_v15_confirm` (`24,000` roots, sha256 `9a3cef86810c61519be2679db5e5192c7e908ef96dcebcb9f83b17427ac8bbab`); `F2_reserve` (`24,000` roots, sha256 `55b5414720d3854d1be893caa0373d4dcd8f66a243e47e7f0a19094209739f32`).
- **Speaker-Grouped Dev Split ([dev_split.json](file://<REPO_ROOT>/experiments/v15/dev_split.json), sha256 `caedfa3b54bbe93ee520e918eb84c86a8bd053953462f7b81696b429d37933b6`):** `785` dev speakers (`196` `ckpt`, `589` `cal_0..cal_4`).
- **External Benchmark Metadata Freeze ([external_itw_frozen_manifest.csv](file://<REPO_ROOT>/experiments/v15/external_itw_frozen_manifest.csv), sha256 `c2bfe9a26a31e6e03e2a5bc6357634205a32010c6048e0fa80fede165f06370e`):** `8,000` clips (`4,000` BF / `4,000` spoof), `54` both-class speakers.

---

## 2. Live Kaggle Quota (`2026-12-04T00:37Z`) & Reserve Posture
- **`<KAGGLE_ACCOUNT_ALT>`:** `used = 33.92 h` (`122,100.061 s`), `allowed = 45.0 h`, **`remaining = 11.08 h`**, `reserved = 0.0 h`, `pay_to_scale = true` (`10.08 h` usable above `1.00 h` reserve).
  - Step 3 total across 4 runs (`v15-step3-legacy-control` `0.3799 h`, failed r1 `0.0150 h`, `v15-step3-v15-treatment-r2` `0.3901 h`, `v15-step3-pilot-eval-12k` `0.2016 h`) = **`0.9866 h`** (`0.5134 h` under Step 3's `1.50 h` planning cap).
- **`<ACCOUNT_SLUG>`:** `used = 39.17 h` (`141,008.827 s`), `allowed = 45.0 h`, **`remaining = 5.83 h`**, `reserved = 0.0 h`, `pay_to_scale = true` (`4.83 h` usable above `1.00 h` reserve; Step 6 planned `4.60 h`).

---

## 3. Step 3 Matched Pilot Results
- **Root-Cause Fix (`5e9bc19`):** `v15-step3-v15-treatment` r1 failed (`train.py:1088`) because `codec_bank.py` included `C11_proxy` by default in `--mode train` (`854/9,398` roots received only `C11_proxy` under `--n-views 1`). Fixed `codec_bank.py` (`include_c11_proxy` defaulting to `False` when `mode == "train"`) and `verify_codecs.py`, verified all unit smokes + `codec_bank_dev_12k`, rebuilt `codec_bank_train_25pct_c01_c10` (`9,398` rows, `0` `C11_proxy`, `0` missing treatment roots), and published `<KAGGLE_ACCOUNT_ALT>/v15-train-bank-25pct` v2 (`status="ready"`).
- **Exact Arm A vs Arm B Parity:**
  - Identical `train_root_pool_sha256 = "52f5149e553f1aa28a0a6952ee77b996108056dcc2bacb40c5cd3294af63ef85"` (`9,398` roots: `4,699` BF + `4,699` spoof).
  - Exact byte-identical deterministic `schedule_epoch_01..04.parquet`, identical `fir_triggered_steps = [0, 0, 0, 24]`, identical `planned_cached_rate` (`0.5307–0.5590`) and `realized_gpu_aug_rate` (`0.6627–0.6810`), `io_error_count = 0`, `completed_epochs = 4`, `best_epoch = 4`.
  - Realized cached codec exposure fixed: Arm A had `0.531–0.559` BF vs `0.092–0.101` spoof; Arm B r2 restored **`0.5457–0.5553`** spoof.
- **Per-Epoch Checkpoint Panel (`ckpt`, `196` spks) Progression (Arm A -> Arm B r2):**
  - **Ep 1:** `sel 0.53676 -> 0.50446`, `macro4 0.58777 -> 0.57083`, `clean 0.55174 -> 0.51270`.
  - **Ep 3 (pre-FIR):** `sel 0.18992 -> 0.16153` (`-0.02839`), **`macro4 0.29601 -> 0.26312` (`-0.03289`)**, `clean 0.15455 -> 0.11965` (`-0.03490`), `C04 -0.03158`, `C07 -0.01724`, `C08 -0.01896`, `C10 -0.06380`, `dac -0.03333`, `mimi -0.03334`.
  - **Ep 4 (post-FIR):** `sel 0.13880 -> 0.11701` (`-0.02179`), `macro4 0.20011 -> 0.19536` (`-0.00474`, `95% CI [-0.03611, +0.01586]`), `clean 0.10468 -> 0.07794`.
- **Full `12,000`-Row `pilot_gate` ([v15-step3-pilot-gate.json](file://<REPO_ROOT>/experiments/v15/runs/v15-step3-pilot-gate.json), `<KAGGLE_ACCOUNT_ALT>/v15-step3-pilot-eval-12k`, `gqtn61bh`, `12.09 min`, `0.2016 h`):**
  - `overall` `min_dcf`: `0.20368 -> 0.17782`, `EER`: `7.267% -> 6.433%`, `selection_min_dcf`: `0.13137 -> 0.11483`.
  - **Primary gate (`C04/C07/C08/C10` macro `minDCF`, `1,000` speaker draws, `0` discarded):** `0.23677 -> 0.22623` (**`Δ = -0.01054`**, **`95% CI [-0.02485, +0.00297]`** -> `macro_ci_high_below_zero = false`). (`ckpt` `Δ = -0.00474`, `cal` `Δ = -0.00769`).
  - **Per-condition paired (overall 12k):**
    - `C04` (`325` spks): `0.25238 -> 0.24892` (`Δ = -0.00346`, CI `[-0.02135, +0.01745]`)
    - `C07` (`330` spks): `0.26395 -> 0.24893` (`Δ = -0.01502`, CI `[-0.04425, +0.00483]`, `p=0.926`)
    - `C08` (`341` spks): `0.26524 -> 0.25451` (`Δ = -0.01073`, CI `[-0.05517, +0.02403]`)
    - `C10` (`345` spks): `0.16552 -> 0.15259` (`Δ = -0.01293`, CI `[-0.03913, +0.02045]`)
    - `clean` (`781` spks): `0.09983 -> 0.07283` (`Δ = -0.02700`, CI `[-0.03276, -0.01955]`, `p=1.000`, `clean_guard = true`)
    - `C11_proxy` (`335` spks): `0.57841 -> 0.57137` (`Δ = -0.00705`, `rir_guard = true`)
    - `dac` (`334` spks): `0.08590 -> 0.06079` (`Δ = -0.02511`, CI `[-0.04872, 0.00000]`)
    - `mimi` (`335` spks): `0.32335 -> 0.31498` (`Δ = -0.00837`, `held_out_macro_non_regression = true`, `0.20463 -> 0.18789`)

---

## 4. Background Local Asset Build Status
- `codec_bank_train_full_c01_c10` (`task-552`, CPU `C01–C10` full `18,797` pairs / `37,594` views) is running cleanly in `<EXTERNAL_VOLUME> volume/v15/codec_bank_train_full_c01_c10`.
- Next: Planner review of `NO_GO` (`macro_ci_high_below_zero = +0.00297` despite improvement across every metric/condition) before any Pre-Step-4 audit or Step 4 launch.
