# V15 resume prompt: Step 2a onward to trained, confirmed V15 models

Use the `ml-experiment-loop` skill. Repo root: `<REPO_ROOT>`. Large artifacts: `<EXTERNAL_VOLUME> volume/v15/`.

The previous orchestrator thread ("Voice Deepfake Detector V15") hit a provider quota limit at 2026-12-03 19:00 UTC, partway through Step 2a. Its background task IDs (task-411/455/554/584/605) and delegate IDs are dead, so do not wait on them. Its original brief, the first user message of that thread, still governs. Its rules are restated below, so do not reread the thread.

**Objective:** run `docs/v15_research_plan.md` §5 from Step 2a through Step 6. The deliverable is:

- a trained V15 Nes2Net-X replacement checkpoint;
- a frozen candidate lock (hashes, fusion and calibration, threshold, deploy config);
- confirmation reports on 18k, F1 and In-the-Wild;
- everything logged in `experiments/v15/experiments.tsv` and offline W&B.

Keep going until that is done or a hard stop below applies. Then hand back:

- candidate and checkpoint hashes;
- metrics with their intervals;
- quota used and remaining;
- W&B dirs, audit findings and reproducible commands;
- or the exact failed gate.

## Read first, and only this

1. `experiments/v15/progress_capsule.md`: Phase 1 facts, hashes, quotas and gates.
2. `docs/v15_research_plan.md` §5, §6 and §8: steps, caps, kill criteria and acceptance rules. These are preregistered, so do not change them.
3. The last 3 rows of `experiments/v15/experiments.tsv` and `tail -5 experiments/v15/quota_log.jsonl`.

Do not re-derive Phase 1 results or browse V9–V14 code unless a step needs one specific function.

## State at handoff

Verified locally at 2026-12-04 00:37 IST. Kaggle state is as last reported by the old thread at about 00:29 IST, so re-read it live.

- **Git:** `6541314` (Phase 1) is committed and pushed.
- **Uncommitted, smoke-tested in the old thread:**
  - new: `src/v15/{analyze_dev,calibrate_v15,eval_confirm,compare_confirm}.py`, `tests/v15_analysis_smoke.py`, `tests/v15_step5_6_smoke.py`, `experiments/v15/runs/v15-step2a-deploy-bench.json`, this file;
  - modified: `src/v15/{codec_bank,deploy_bench,eval_dev,kaggle_ops_v15,train}.py`, `tests/v15_{codec,train}_smoke.py`, `experiments/v15/{experiments.tsv,quota_log.jsonl}`.
- **Step 2a deploy bench: DONE.** Job `<KAGGLE_ACCOUNT_ALT>/v15-step2a-deploy-bench` ran on a single T4. Billing was about 1.0× wall time (0.0965 h charged for 5.78 min wall).
  - `shared_xlsr_trio_fp16` **passes**: p95 179.63 ms, 1.4485 GB peak, score parity diff 0.0.
  - `default_trio_fp16` **fails VRAM**: 2.0484 GB.
  - `duo_fp16` passes.
  - Adopt `shared_xlsr_trio_fp16` as the deploy graph. It is the plan's first fallback, and its parity is proven.
- **Step 2a train pilot: STUCK in queue.** `<KAGGLE_ACCOUNT_ALT>/v15-step2a-train-pilot` has been `QUEUED` for more than 60 minutes with nothing charged.
  - Stage dir: `<EXTERNAL_VOLUME> volume/v15/kaggle_stages/v15-step2a-train-pilot/`. Its `plan.json` holds the exact `entry_args`, `dataset_sources`, `kernel_sources` and `use_ddp: true`.
  - Args: `legacy_control --throughput-pilot-steps 4 --batch-size 64 --accum-steps 2 --grad-ckpt --paired-pcl --max-wall-minutes 10`, using the smoke dev bank.
  - Its metadata differs from the deploy bench, which ran immediately: it adds `trungkinenguyn/asvspoof5-{t,d,protocols}` and kernel sources `<KAGGLE_ACCOUNT_ALT>/v14-cache-cpu-codecs-idx` and `v14-cache-gpu-encodec-vocos-v2`, and runs DDP. The `machine_shape` is the same (`NvidiaTeslaT4`, the same as V14's 2×T4 jobs).
- **12k dev codec bank: BUILDING locally.** PID 63186 runs:
  - `src.v15.codec_bank --mode dev --dev-split-json experiments/v15/dev_split.json --max-dev-rows 12000 --n-views 1 --include-held-neural --batch-pairs 128 --dsp-workers 6 --encodec-device mps && src.v15.verify_codecs`.
  - It writes atomically into `<EXTERNAL_VOLUME> volume/v15/.codec_bank_dev_12k-*/` and renames to `codec_bank_dev_12k/` at the end. It had done 1024 of 3000 pairs at 1082 s.
  - **Do not kill or restart it.** If the PID is gone and `codec_bank_dev_12k/verify_report.json` does not exist, rerun the same command with logs to a file.
- **<KAGGLE_ACCOUNT_ALT> private datasets ready:** `v15-frozen-trio-assets` and `v15-smoke-dev-bank`.
- **Known corrupt source root:** `T_0000000502`. Pass `--corrupt-root-list T_0000000502` to every Step 3 and Step 4 arm.
- **Quota, last read:** `<KAGGLE_ACCOUNT_ALT>` 12.76 h, `<ACCOUNT_SLUG>` 5.83 h. Keep 1.0 h in reserve on each account and never allow paid overage, because `pay_to_scale` is true on both.

## First actions, in order

### 1. Kill and relaunch the queued train pilot

1. Read the live status with the `<KAGGLE_ACCOUNT_ALT>` credentials, using `src/v14/kaggle_ops.py::kaggle_env` or `run_uvx_kaggle`.
   - If it is RUNNING or COMPLETE, do not kill it. Let it finish and go to step 3.
   - If it is QUEUED, kill it.
2. **How to kill.** The CLI (2.2.4) has no cancel command, but the SDK has one: `kagglesdk` `KernelsApiService.cancel_kernel_session(ApiCancelKernelSessionRequest(kernel_session_id=...))`. Get the session ID from the kernel-status or get-kernel response.
   - If you cannot obtain the session ID in a few minutes, fall back to `kaggle kernels delete -y <KAGGLE_ACCOUNT_ALT>/v15-step2a-train-pilot`.
   - Treat the kill as unverified until `kernels status` or `kernels list --mine` shows the kernel is cancelled or gone, **and** `verify_account_and_quota` shows `time_reserved_raw == 0` with no charge increase. Log that quota check.
3. **Relaunch through a fresh stage, not by hand-editing.** `push_v15_job` checks `train.py` and `kernel-metadata.json` against hashes in `plan.json`, and refuses existing launch markers or remote slugs. So:
   - call `kaggle_ops_v15.package_v15_kaggle_job` into a **new empty** dir, `<EXTERNAL_VOLUME> volume/v15/kaggle_stages/v15-step2a-train-pilot-r2/`, with slug `v15-step2a-train-pilot-r2` and title `V15 Step2a Train Pilot R2`, because the title must slugify to the slug;
   - copy `account`, `entry_module`, `entry_args`, `dataset_sources`, `kernel_sources`, `use_ddp` and `machine_shape` from the old `plan.json`;
   - push with `push_v15_job(stage, planned_cap_hours=0.2, event="step2a_train_pilot_r2_push")`.
4. Start **one** watcher, polling every 30 minutes or reacting to completion. Do not poll more often. If r2 is still QUEUED after 45 minutes:
   - record a Kaggle capacity limit in the capsule;
   - check whether the extra `kernel_sources` are what blocks it, and if they are not needed for a throughput pilot, drop them on a single r3;
   - otherwise keep doing local work and retry later. Never loop on kill and relaunch.
5. **Meanwhile:** rerun `tests/v15_train_smoke.py`, `tests/v15_codec_smoke.py`, `tests/v15_analysis_smoke.py` and `tests/v15_step5_6_smoke.py`. Then commit and push only the v15 paths listed above.
   - The repo has many unrelated dirty V9 and other files, so never use `git add -A`.
   - Never stage binaries (`.pt`, `.tar`, `.tar.bin`, `.shard`, `.parquet`, `.npz`, `wandb`).
6. **When the pilot completes:**
   - download its outputs with `download_and_verify_v15_outputs`;
   - record the 2×T4 charged-to-wall ratio and samples per second;
   - fix the Step 3 and Step 4 batch config and `--max-wall-minutes`;
   - re-forecast Steps 2–4 against live <KAGGLE_ACCOUNT_ALT> quota, and trim per §6 if billing is above 1.0×.

## Then run the roadmap

Each step needs:

- a ledger row and a `runs/<exp_id>.json`;
- a quota log entry before and after;
- an offline W&B dir (`WANDB_MODE=offline`, `/kaggle/working/wandb` on Kaggle, downloaded with the outputs).

Verify each pass predicate before starting the next step. Update `progress_capsule.md` at every gate with the best candidate, live jobs, quota and next decision, and keep it short. Commit and push at every gate.

- **Local banks (free).** Run CPU builds one at a time.
  - After the dev bank verifies, build the **full** train bank once with `codec_bank --mode train`: 37,594 roots, about 2.2 h, 7.45 GB. Then run `verify_codecs`.
  - Step 4 uses all of it. Step 3 uses `--pilot-subset-frac 0.25`, identically on both arms.
  - Recheck free disk space first.
  - Stage both banks as private <KAGGLE_ACCOUNT_ALT> datasets with `kaggle_ops_v15.stage_codec_bank_dataset`, which handles `.tar.bin` and SHA checks.
- **Short GPU work goes to the local Mac MPS GPU:** small dev scorings, parity checks and analysis. Kaggle is reserved for training and the big scoring jobs.
  - MPS FP32 training diverged at step 2 in Phase 1, so never train on MPS.
  - Check MPS-vs-T4 score parity on a small panel before trusting MPS scores for a gate.
- **Step 2: dev controls.** Runs on <KAGGLE_ACCOUNT_ALT>, with a 1.50 h cap shared between pre- and post-training scoring.
  - Score the 12k dev bank with the frozen trio via `eval_dev`.
  - Pass only if there is exactly one finite score per manifest row and readout.
- **Step 3: matched pilot.** Runs on <KAGGLE_ACCOUNT_ALT>, with a 1.50 h cap.
  - Arms: `legacy_control` vs `v15_treatment`, each starting from the W3 Nes2Net-X LoRA init.
  - Both arms use the same seed (2026), source and crop schedule, augmentation masks and FIR schedule.
  - 4 epochs, with 3,000 spoof and 3,000 bona fide draws per arm per epoch, on 2 ranks.
  - Check the FIR epoch. Analyze with `analyze_dev.py`.
  - **GO only if all of these hold:**
    - the C04/C07/C08/C10 macro improves with a paired 95% upper bound below zero;
    - clean ΔminDCF ≤ 0.0015;
    - RIR minDCF within 10% relative;
    - no regression in the DAC/Mimi macro point estimate.
- **Step 4: full training.** Runs on <KAGGLE_ACCOUNT_ALT>, with a 5.80 h cap.
  - One treatment run on all train roots: 8 epochs, 24k + 24k draws per epoch.
  - Set `--max-wall-minutes` under the cap and keep `--resume-from` ready.
  - Checkpoints at epochs 2, 4, 6 and 8. Select on the checkpoint panel per §8.
  - Kill the run if epoch 1 plus fixed costs forecasts a cap overrun.
- **Step 5: fusion and calibration.** Fits run on the Mac CPU.
  - Run `calibrate_v15.py`: global positive ridge, plus the optional quality-aware candidate only if it improves held-speaker actDCF and passes the group guards.
  - Runtime-verify the `shared_xlsr` graph with the new head on <KAGGLE_ACCOUNT_ALT>, within the 0.40 h cap shared with Step 2a.
  - Write the single candidate lock.
- **Step 6: confirm.** Account split per §6:
  - `<ACCOUNT_SLUG>`: V15 on 18k, V14 on F1, and V14 and V15 on the external panel.
  - `<KAGGLE_ACCOUNT_ALT>`: V15 on F1.
  - Run `eval_confirm.py`, then `compare_confirm.py`.
  - Apply §8 exactly: `paired_speaker_bootstrap` with 1,000 draws, seed 1337, and at least 950 valid draws; no EER increase; a 1.10× guard per family and per codec, with simultaneous intervals.
  - Use the 18k panel exactly once. F2 stays sealed. Open no test score before the lock exists.

## Hard stops (record the result, commit, then stop and report)

- **Step 3 is NO-GO.** Under the plan, lack of precision also counts as no-go. The user's brief allows the full replacement only if the matched pilot passes.
  - Do not launch Step 4.
  - Diagnose with dev evidence. Propose at most one revision justified by mechanism and budget, and run it only if it fits the remaining quota after confirmation needs.
  - Otherwise finish with the exact failed gate.
- A forecast would leave either account below its 1.0 h reserve, or could incur paid charges.
- Leakage or overlap, a missing required dev cell, or drift against the frozen V14 replay.
- The frozen candidate fails confirmation. Preserve the result. A later confirmation needs a newly authorized, untouched panel.

## Token discipline

- Run every long job (codec builds, Kaggle jobs, CPU and MPS evals) in the background, with logs written to files under `<EXTERNAL_VOLUME> volume/v15/`.
- Wait with your harness's background-wait or notification mechanism. Never use sleep loops or short polling timers.
  - For Kaggle, use either a 30-minute watcher or a completion-triggered one.
  - For short local jobs, use a completion-triggered watcher.
- Read logs with `tail -n 40` or `grep`, never in full. Keep Kaggle logs, W&B output and large JSON out of context, and extract only the fields you need.
- **Delegation:** Codex is out of quota.
  - Send code changes larger than about 50 lines to **one Claude Sonnet child at a time**. Give it the files to touch, an acceptance test and a no-commit rule.
  - Use Claude Opus only for a hard design or debugging problem.
  - Use AntiGravity Hydrogen (`gemini-4-hydrogen-high`) **only on the mk-jio account**. Run read-only audits of the exact code and config before Step 4 and before Step 6.
  - Verify every child's output yourself by running its test. You alone edit the ledger and the capsule.
- Status updates should be one or two lines: what finished, the key number, what runs next.
- Report every metric with its script, dataset or manifest hash, sample and speaker counts, run or draw count, and limiter. Mark it **INCONCLUSIVE** if the run is not verified clean.
