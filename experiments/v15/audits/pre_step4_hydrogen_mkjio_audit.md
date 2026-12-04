# Pre-Step-4 V15 Audit (Hydrogen mk-jio)

- **Audited Commit:** `8222a96`
- **Model:** `antigravity` (`mk-jio`) / `gemini-4-hydrogen-high` (`thought_level: high`)
- **Child Thread:** [Pre-Step-4 V15 Audit (Hydrogen mk-jio)](t3-thread://v2/66a65353-a5f9-4bdd-85c2-d5f04c6a1d95/thread:delegated-task:command%3Amcp%3A73515825-186d-442d-be63-fa9ac22085d1%3Adelegate-task%3Af8d5a9f7-8cc2-47b1-a899-ea3d72c3d2e1)

---

Requested model gemini-4-hydrogen; the provider reported running gemini-4-hydrogen-high.

VERDICT: CONDITIONAL GO

Code at commit `8222a96`, the Step 3 `rev1` matched-pilot `GO` evidence, speaker/utterance disjointness, and `--save-val-checkpoints` / Step 5 compatibility all pass audit. Launching Step 4 is **blocked until three launch conditions are resolved**: (1) include `trungkinenguyn/asvspoof5-{t,d,protocols}` in `dataset_sources`, (2) add the missing `--train-codec-table` (×2), `--train-root-pool-table`, and `--corrupt-root-list T_0000000502` CLI flags (proposed flags alone will fail closed at startup), and (3) finish building, verifying, and uploading `v15-train-bank-full` and `v15-train-bank-full-priority` with identical `pool_sha`.

---

### 1. Plan, Code & Step 4 Flag Integrity (commit `8222a96`)
- **Git & module state:** `HEAD` is `8222a96` (`src/v15/train.py` +6/-1, `tests/v15_train_smoke.py` +35). `src/v15/` has a clean working tree. `git status -- src/v14` shows `src/v14/` is untracked in git with latest mtimes `Dec 2 18:04` (pre-dating V15), confirming zero V15-caused modifications. Note that `src/v15/losses_v15.py` and `src/v15/aug_v15.py` do not exist; V15 imports `V14Criterion` ([`src/v14/losses.py`](file://<REPO_ROOT>/src/v14/losses.py)) and `GpuAugmentPipeline` / `WorstCaseFIRAttacker` ([`src/v14/audio_ops.py`](file://<REPO_ROOT>/src/v14/audio_ops.py#L304-L538)), both packaged by [`build_v15_zip_bytes`](file://<REPO_ROOT>/src/v15/kaggle_ops_v15.py#L128-L147) (`275,714` zip bytes / `367,620` base64 bytes, well under the `1,000,000`-byte bootstrap limit at [`src/v15/kaggle_ops_v15.py:188`](file://<REPO_ROOT>/src/v15/kaggle_ops_v15.py#L188)).
- **Preregistered alignment ([`docs/v15_research_plan.md`](file://<REPO_ROOT>/docs/v15_research_plan.md) §5–§8):** Step 4 uses W3 Nes2Net-X LoRA (`r=16`), seed `2026`, `8` epochs, `24,000+24,000` draws/epoch, sparse validation panel `2,4,6,8` on `ckpt`, earliest-checkpoint tie-breaking on `(selection_min_dcf, pooled_min_dcf)` ([`src/v15/train.py:1271-1272`](file://<REPO_ROOT>/src/v15/train.py#L1271-L1272)), operational readout `0.85 * logit + 0.15 * mil_logit` ([`src/v15/config.py:24`](file://<REPO_ROOT>/src/v15/config.py#L24)), and `5.80 h` (`348m`) cap.
- **Verification tests run in this audit (`.venv/bin/python`):**
  - `tests/v15_train_smoke.py`: **PASS** (includes `test_warmup_ema` and `test_save_val_checkpoints`).
  - `tests/v15_step0_verify.py`: **PASS** (`8/8` tests). *(Side effect: running `preregister` updated timestamps/run IDs in `experiments/v15/preregistration.json`, `experiments/v15/runs/v15-step0-prereg.json`, and `experiments/v15/v15-step0-prereg/wandb/`; clean/restore before committing.)*
  - `tests/v15_analysis_smoke.py`: **PASS**.
  - `tests/v15_step5_6_smoke.py`: **PASS**.
  - `tests/v15_codec_smoke.py`: cancelled partway through `test_bank` to avoid CPU contention with the active `codec_bank_train_full_priority_c04_c07_c08_c10` build (passed `_run` retry, 47 real FLAC round-trips across C01–C10 + C11_proxy, EnCodec CPU/MPS parity, `dac`, `mimi`, and corrupt rejection prior to cancellation).

---

### 2. Step 3 `rev1` Matched Pilot Evidence (`GO` Verification)
- **Deliverable integrity:** Re-hashed every entry in `production/complete.json` on disk under `<EXTERNAL_VOLUME> volume/v15/kaggle_downloads/step3/`:
  - `v15-step3-legacy-control-rev1` (`6mmfbqyi`): `25/25` SHA-256 matches, `io_error_count=0`, `wall=26.5617m`, `charged=0.4429 h` (`1.0004x`), `best_epoch=3` (`sel_ckpt=0.11259`, `ep4=0.11269`), `12k best`: `min_dcf=0.18297`, `eer=6.900%`, `sel=0.11042`.
  - `v15-step3-v15-treatment-rev1` (`6je84uta`): `25/25` SHA-256 matches, `io_error_count=0`, `wall=22.7714m`, `charged=0.3797 h` (`1.0004x`), `best_epoch=4` (`sel_ckpt=0.09432`), `12k best`: `min_dcf=0.16625`, `eer=6.300%`, `act_dcf=0.23495`, `cllr=0.35013`, `sel=0.09438`.
  - `v15-step3-pilot-eval-rev1` (`2kk2xbgh`): `13/13` SHA-256 matches, `wall=14.8578m`, `charged=0.2478 h`, `peak_allocated_gb_dec=5.8337`.
- **Arm A vs Arm B schedule & priority sampling parity:**
  - Both arms share `train_root_pool_sha256="52f5149e553f1aa28a0a6952ee77b996108056dcc2bacb40c5cd3294af63ef85"` (`9,398` roots) and `376` optimizer steps (`94/ep`).
  - Verified exact row-by-row equality across all 4 `schedule_epoch_01..04.parquet` files (`6,000` rows/epoch) on `slot_idx`, `row_idx`, `utt_id`, `label`, `target_samples`, `crop_seed`, `jitter_seed`, `planned_use_cached`, `gpu_aug_seed`, `need_gpu_aug`, `gpu_aug_applied`, `fir_triggered` (`[0, 0, 0, 24]`), and `global_batch_idx`.
  - Dual-bank sampling in Arm B yielded `533–595` total draws/epoch (`~256–315` per class) on priority families `C04/C07/C08/C10` vs `147–185` (`~65–99` per class) on `C01/C02/C03/C05/C06/C09`, matching the theoretical `17.5%` vs `5.0%` mixture induced by uniform family selection across 1-view `C01–C10` + 1-view `C04/C07/C08/C10`.
- **`WarmupModelEMA`:** [`WarmupModelEMA`](file://<REPO_ROOT>/src/v15/train.py#L63-L84) computes `min(decay, (1 + n) / (10 + n))`, which reaches `0.997` at `n = 2,990` updates (~epoch 4 of Step 4's `6,000` total optimizer steps) and persists `num_updates`.
- **Fail-closed `pilot_gate` (`1,000` bootstrap draws, seed `1337`, `0` discarded):**
  - `step3_pilot_gate_rev1.json` (`best_vs_best`, identical to `primary_best_vs_best` in [`v15-step3-pilot-gate-rev1.json`](file://<REPO_ROOT>/experiments/v15/runs/v15-step3-pilot-gate-rev1.json)): `GO`, `failed_checks=[]`, `errors=[]`, `macro4: 0.18460 -> 0.15857` (`Δ=-0.02603`, `95% CI [-0.03801, -0.00941]`), `clean Δ=-0.01157 [-0.01687, -0.00560]`, `C11_proxy: 0.52203 -> 0.47577`, held-out `dac+mimi: 0.22137 -> 0.20463` (`dac 0.04846 -> 0.05286`, `mimi 0.39427 -> 0.35639`).
  - `step3_pilot_gate_rev1_ep4.json` (`ep4_vs_ep4`, identical to `matched_ep4_vs_ep4`): `GO`, `failed_checks=[]`, `errors=[]`, `macro4: 0.18611 -> 0.15857` (`Δ=-0.02753`, `95% CI [-0.03603, -0.01008]`), `clean Δ=-0.01327`.

---

### 3. Data Disjointness & Train Bank Safety
- **Full train bank (`<EXTERNAL_VOLUME> volume/v15/codec_bank_train_full_c01_c10`):**
  - `verify_report.json`: `"status": "verified"`, `files_verified=10`, `payloads_hashed=37,594`, `decoded=207`.
  - Direct parquet audit: `37,594` unique `utt_id`s (`18,797` bona fide = all BF in `ASVspoof5.train.tsv` + `18,797` spoof balanced across `A01–A08`, `400` speakers), `C01–C10` only (`3,758–3,760` per family), `0` `C11_proxy`/`dac`/`mimi`/`is_proxy`, `T_0000000502` absent, `pool_sha=1f65df6b4012e3eb1fbd5c06b902f85a5a861dbcf1a6556070f46b06b8f40979`.
- **Priority full bank (currently building, `PID 22125`):** `_select_sources` ([`src/v15/codec_bank.py:953-1012`](file://<REPO_ROOT>/src/v15/codec_bank.py#L953-L1012)) is independent of `families`, so with identical `--mode train --train-subset-frac 1.0 --seed 2026` it will select the exact same `37,594` roots unless a source I/O exclusion occurs; `verify_codecs` + `pool_sha` parity must be checked before upload.
- **Disjointness checks:**
  - `experiments/v15/dev_split.json`: `ckpt` = `2,400` utts (`196` speakers), `cal_0..cal_4` = `7,595` utts (`589` speakers), `0` utterance or speaker overlap across partitions/folds.
  - `codec_bank_train_full_c01_c10` vs `dev_split.json` / `codec_bank_dev_12k` (`6,000` unique utts, `781` speakers) / `ASVspoof5.dev.track_1.tsv` / `ASVspoof5.eval.track_1.tsv` (covering 18k, F1, F2): **`0` utterance overlap and `0` speaker overlap**.
- **Dual-bank loading in `train.py`:** Passing both banks via repeatable `--train-codec-table` ([`src/v15/train.py:634-660`](file://<REPO_ROOT>/src/v15/train.py#L634-L660)) merges both tables per `utt_id` into `V15TrainDataset.variants[uid][family][q]`. At `--pilot-subset-frac 1.0`, the nested-subset guard at [`src/v15/train.py:564-573`](file://<REPO_ROOT>/src/v15/train.py#L564-L573) is bypassed cleanly, and `select_train_roots` keeps all `37,594` roots selected by `--train-root-pool-table`.

---

### 4. Proposed Step 4 Configuration, Kaggle Inputs, `--save-val-checkpoints`, and Budgets
- **Augmentation fallback safety:** With `v15-train-index-and-banks` mounted and `--rir-bank` / `--musan-bank` omitted, `_discover_cache_files` ([`src/v15/train.py:551,1129`](file://<REPO_ROOT>/src/v15/train.py#L551)) auto-loads `rir_bank.pt` (`19.2 MB`) and `musan_bank.pt` (`192 MB`), confirmed by Step 3 `rev1` `config.yaml` (`aug_banks_loaded: {musan_bank: true, rir_bank: true}`). Even if absent, `GpuAugmentPipeline` safely no-ops ([`src/v14/audio_ops.py:383,398`](file://<REPO_ROOT>/src/v14/audio_ops.py#L383)).
- **`--save-val-checkpoints` & EMA:** At [`src/v15/train.py:1264-1293`](file://<REPO_ROOT>/src/v15/train.py#L1264-L1293), `ema.apply_to(model)` runs before `_validate` and saving `best_model.pt` / `epoch_XX.pt` / `last_model.pt`, and `finally: ema.restore(model)` cleanly restores raw training weights afterward before `save_resume(epoch)` at line `1314`. Each `epoch_XX.pt` carries `ema_applied: True`, `exp_id: "v15-step4-nes2net-full"`, `arch: "nes2net_x"`, `eval_mil_alpha: 0.15`, `short_policy: "xfa"`, and `model_state_dict`, matching [`eval_dev.py:189-211`](file://<REPO_ROOT>/src/v15/eval_dev.py#L189-L211), [`calibrate_v15.py:520-545`](file://<REPO_ROOT>/src/v15/calibrate_v15.py#L520-L545), and [`deploy_bench.py:180-193`](file://<REPO_ROOT>/src/v15/deploy_bench.py#L180-L193). `/kaggle/working` disk usage (~`31 MB × 6` checkpoints + ~`93 MB` `resume_state.pt` + parquets/wandb ≈ `<400 MB`) fits easily in Kaggle's `20 GiB` working limit, and `/kaggle/input` total (~`13.5 GiB` new banks + Step 3 base mounts) is smaller than Step 3 Arm A's `20 GiB` `v14_legacy_cache` mount.
- **Quota remaining (`<KAGGLE_ACCOUNT_ALT>` & `<ACCOUNT_SLUG>`):** At `<KAGGLE_ACCOUNT_ALT>` `10.01 h` remaining (`9.01 h` above `1.00 h` reserve), Step 4 (`~4.90–5.13 h`, cap `5.80 h`) leaves `~4.9–5.1 h` (`~3.9–4.1 h` above reserve) for Step 5 `eval_dev` (`~0.25–0.35 h`) + `deploy_bench` (`~0.10 h`, within `0.40 h` shared Step 2a/5 cap) + Step 6 F1 (`1.75 h` cap). `<ACCOUNT_SLUG>` (`5.83 h` remaining, `4.83 h` above `1.00 h` reserve vs `4.60 h` Step 6 caps) has only `0.23 h` margin for Step 6.

---

### Findings by Severity

#### BLOCKER
1. **Missing `trungkinenguyn/asvspoof5-{t,d,protocols}` in planned Kaggle `dataset_sources`**
   - **Location:** [`src/v15/train.py:363`](file://<REPO_ROOT>/src/v15/train.py#L363), [`src/v15/train.py:557`](file://<REPO_ROOT>/src/v15/train.py#L557), [`src/v14/data_prep.py:81-83`](file://<REPO_ROOT>/src/v14/data_prep.py#L81-L83).
   - **Evidence:** Step 3 `rev1` `plan.json` mounted all 3 `trungkinenguyn/asvspoof5-{t,d,protocols}` datasets alongside the `v15-*` datasets. The proposed Step 4 mount list omits them. Without `--train-table`, `discover_kaggle_roots` raises `FileNotFoundError: Missing required Kaggle input root 'protocols'`, and `v15-train-bank-full` contains `clean_rows: 0`, so `clean_w` requires `asvspoof5-t`.
   - **Fix:** Include `"trungkinenguyn/asvspoof5-t"`, `"trungkinenguyn/asvspoof5-d"`, and `"trungkinenguyn/asvspoof5-protocols"` in `dataset_sources` (8 datasets total).

2. **Missing required `--train-codec-table`, `--train-root-pool-table`, and `--corrupt-root-list` flags**
   - **Location:** [`src/v15/train.py:411-412`](file://<REPO_ROOT>/src/v15/train.py#L411-L412), [`src/v15/train.py:625-629`](file://<REPO_ROOT>/src/v15/train.py#L625-L629), [`src/v15/train.py:1109-1114`](file://<REPO_ROOT>/src/v15/train.py#L1109-L1114).
   - **Evidence:** With both `v15-train-bank-full` and `v15-train-bank-full-priority` mounted, omitting `--train-codec-table` triggers `_discover_named(..., "train_codec_shards.parquet")` which fails closed with `ValueError: Ambiguous input` (2 matches). Omitting `--train-root-pool-table` loads all `182,357` rows from `full_train_index.parquet`, causing `train.py:1110-1114` to crash with `ValueError: Treatment bank lacks verified coverage` (`144,763` missing roots).
   - **Fix:** Add `--train-codec-table v15-train-bank-full/train_codec_shards.parquet --train-codec-table v15-train-bank-full-priority/train_codec_shards.parquet --train-root-pool-table v15-train-bank-full/train_codec_shards.parquet --corrupt-root-list T_0000000502` (and explicitly pass `--dev-split-json v15-frozen-trio-assets/dev_split.json --dev-table v15-dev-bank-12k/dev_clean_index.parquet --dev-channels-table v15-dev-bank-12k/dev_codec_shards.parquet --out-dir /kaggle/working/production`).

3. **Full banks not yet finalized & uploaded**
   - **Evidence:** `v15-train-bank-full` upload (`PID 19985`) and `codec_bank_train_full_priority_c04_c07_c08_c10` build (`PID 22125`) are still running.
   - **Fix:** Complete both, verify `verify_report.json` `"status": "verified"`, confirm `pool_sha == 1f65df6b4012e3eb1fbd5c06b902f85a5a861dbcf1a6556070f46b06b8f40979` (`37,594` rows) on the priority bank, and verify both Kaggle datasets are `isPrivate=True, status="ready"`.

#### HIGH
4. **`--save-resume-state` overwrites clean epoch-boundary `resume_state.pt` with mid-epoch weights on `--max-wall-minutes` exit**
   - **Location:** [`src/v15/train.py:1252-1261`](file://<REPO_ROOT>/src/v15/train.py#L1252-L1261), [`src/v15/train.py:1313-1320`](file://<REPO_ROOT>/src/v15/train.py#L1313-L1320).
   - **Evidence:** Each completed epoch saves a clean `resume_state.pt` at line `1314`. If a subsequent epoch hits `wall_limit_hit` mid-epoch, `completed_epoch` stays at the prior epoch, yet line `1320` calls `save_resume(completed_epoch)` again—overwriting `resume_state.pt` with the partially-trained `model`, `optimizer`, `scheduler`, `scaler`, `ema`, and `global_step` labeled as `epoch = completed_epoch`.
   - **Fix:** Only call `save_resume(completed_epoch)` inside `if wall_limit_hit:` when `completed_epoch == 0` (i.e., if no epoch has finished yet); when `completed_epoch >= 1`, the clean boundary `resume_state.pt` from line `1314` is already on disk. *(Note: Step 4 is projected to finish in ~294–308m < 335m without hitting the wall limit, so fixing this is recommended if time-limit resume reliability is desired, though not strictly required for a single-shot ~5h completion.)*

#### MEDIUM
5. **Step 4 runtime projection (`278.0m`) undercounts FIR epochs (`~293.4m` nominal / `~294–308m` actual)**
   - **Location:** [`experiments/v15/progress_capsule.md:35`](file://<REPO_ROOT>/experiments/v15/progress_capsule.md#L35).
   - **Evidence:** Step 3 `rev1` treatment ran `244.75s` avg for epochs 1–3 (non-FIR) and `283.40s` for epoch 4 (FIR), `77.40s` avg per val epoch, `86.11s` startup (`1,332.04s` script / `1,366.28s` wall). Step 4 has `3` non-FIR + **`5` FIR epochs** (`8×` examples/epoch): `3*(244.75*8) + 5*(283.40*8) + 4*77.40 + 86.11 = 17,605.7s = 293.4m (4.89 h)` script time (`~294.0m` with wrapper overhead; `~308m / 5.13 h` with 5% margin). This still fits comfortably under `--max-wall-minutes 335` (`5.58 h`) and the `348m (5.80 h)` cap.
   - **Fix:** Update the capsule projection and set `planned_cap_hours=5.80` when calling `push_v15_job` (still leaves `~4.21–5.11 h` on `<KAGGLE_ACCOUNT_ALT>` for Step 5 + Step 6 F1).

6. **Audit side-effect in working tree from `v15_step0_verify.py`**
   - **Location:** [`experiments/v15/preregistration.json`](file://<REPO_ROOT>/experiments/v15/preregistration.json), [`experiments/v15/runs/v15-step0-prereg.json`](file://<REPO_ROOT>/experiments/v15/runs/v15-step0-prereg.json), `experiments/v15/v15-step0-prereg/wandb/`.
   - **Fix:** Restore/clean those `experiments/v15/` paths via git before committing Step 4 prep changes.

#### LOW
7. **Post-run checkpoint download requires `include_ckpts=True`**
   - **Location:** [`src/v15/kaggle_ops_v15.py:288`](file://<REPO_ROOT>/src/v15/kaggle_ops_v15.py#L288).
   - **Evidence:** `download_and_verify_v15_outputs` excludes `*.pt` by default (`include_ckpts=False`).
   - **Fix:** Pass `include_ckpts=True` when collecting Step 4 outputs so `epoch_{02,04,06,08}.pt`, `best_model.pt`, and `last_model.pt` are downloaded and SHA-verified.
