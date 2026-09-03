# Project Structure (As Executed)

This documents the **actual** final layout after the reorganization, superseding the
speculative `/src/{generation,datasets,models,training,evaluation}` split proposed in
`REPOSITORY_ARCHITECTURE_REPORT.md`. That plan assumed refactoring V5 into version-agnostic
modules; in practice V5 already had a clean modular library (`v5/`, built earlier), and the
Kaggle-paste monolith scripts serve a different, non-interchangeable purpose (self-contained
notebook cells). The structure below reflects that reality instead of forcing a merge.

## Top-Level Layout

```
.
├── README.md, pyproject.toml, uv.lock, .python-version, .gitignore   (project root files)
│
├── src/v5/                    Importable V5 library for local dev
│   ├── config.py                  All constants (paths, hyperparameters, architecture dims)
│   ├── model.py                   DeepfakeDetector + all submodules (no DA head — V5 doesn't use it)
│   ├── dataset.py                 AudioDataset, sampler, path resolution, tiling
│   ├── metrics.py                 EER, per-attack/per-generator breakdowns
│   ├── train.py                   Training loop, checkpointing on CE-EER
│   ├── build_dataset.py           Train/dev manifest builder (speaker-matched, Chatterbox specialist)
│   ├── build_eval_dataset.py      Held-out eval set builder
│   ├── evaluate.py                Checkpoint evaluator (real/TTS/clone accuracy)
│   ├── benchmark_inference.py     Device-agnostic (CUDA/MPS/CPU) latency benchmark
│   ├── requirements.txt
│   └── README.md                  File map + critical caveat about train/dev speaker sharing
│
├── kaggle/v5/                  Self-contained scripts meant to be pasted into ONE Kaggle notebook,
│   │                           in sequence. These are NOT importable modules — they rely on
│   │                           sharing globals across notebook cells (DeepfakeDetectorV4,
│   │                           OUTPUT_CHECKPOINT, etc. defined by one cell, used by the next).
│   ├── build_v5_dataset.py         Paste first: builds the dataset on the Kaggle instance
│   ├── model_trainer-v5.py         Paste second: defines the model + runs training
│   ├── build_v5_eval_dataset.py    Held-out eval builder (run after build_v5_dataset.py)
│   ├── evaluate_v5.py              Paste after model_trainer-v5.py's cell has executed
│   ├── benchmark_inference_v5.py   Paste after model_trainer-v5.py's cell has executed
│   ├── model_v5_architecture.py    Full training-time architecture, direct export
│   ├── model_v5_architecture-fixed.py   Inference-only cleaned export (for sharing)
│   └── test_500_clips_local.py     LOCAL-ONLY: exec's model_trainer-v5.py from disk (not
│                                    Kaggle-cell globals) to run a 500-clip latency+accuracy test
│
├── demo/                       Chatterbox-clone demo generation (not part of the detector itself)
│   ├── generate_demo_clone.py      General AI-disclosure narration, cloned voice
│   ├── generate_demo_scam.py       Disclosed simulated-scam-call narration, cloned voice
│   └── transcripts/
│       ├── general.txt
│       └── scam.txt
│   (output lands in demo_output/ at repo root, unchanged)
│
├── data_generation/            Corpus indexing & synthetic-audio generation, shared across
│   │                           model versions (not V5-specific)
│   ├── generate_chatterbox_dataset.py
│   ├── generate_chatterbox_dataset_minimal_dataset.py
│   ├── parallel_data_generator.py
│   ├── generate_manifest.py
│   ├── map_data.py
│   ├── pack_minimal_dataset.py
│   └── extract_codecfake_plus.sh
│
├── legacy/                     Superseded trainers/builders, kept for reference only
│   ├── v1/model_trainer-basic-v1.py
│   ├── v2/model_trainer-v2.py
│   ├── v3/{model_trainer-v3.py, build_v3_dataset.py, export_v3_dataset_for_kaggle.py,
│   │       epoch_manifests/}          (16-epoch curriculum manifests from the V3 dataset design)
│   ├── v4/{model_trainer-v4.py, build_v4_dataset.py, export_v4_dataset_for_kaggle.py}
│   └── misc/{model_trainer.py, legacy_corpus_indexers.py, "parallel_data_generator copy.py"}
│
├── archive/                     Confirmed-redundant files, held for reference (nothing deleted)
│   ├── v5_backup_duplicate/         Was "v5 copy/" — byte-identical to src/v5/ at time of archiving
│   └── model-v3_review/             Old V3 review notes (review1-3.md)
│
├── third_party/chatterbox/      Vendored upstream Chatterbox repo (its own README/LICENSE/.git) --
│                                 NOT the installed pip package (that lives in .venv/site-packages);
│                                 this is reference/example source only
│
├── deployment/                  Self-contained deployment package -- untouched by this reorg
│   ├── detector_service/            FastAPI service (main.py, model.py)
│   ├── best_detector_fixed_v5.pth   Production checkpoint
│   ├── best_telephony_detector.pth  Separate telephony-tuned checkpoint
│   └── .venv/                       Its own environment
│
├── data/                         Data layer
│   ├── raw/
│   │   ├── audio_deepfake_datasets  -> symlink to ../../audio_deepfake_datasets
│   │   │                              (the 425 GB original corpus stays physically at repo
│   │   │                               root, untouched -- never moved, per explicit instruction)
│   │   └── minimal_export/          Real-audio pool used by build_dataset.py (speaker-matched
│   │                                 real audio for every Chatterbox clone speaker)
│   ├── processed/
│   │   ├── v5_dataset/              Manifests + metadata from build_dataset.py
│   │   └── v5_eval_dataset/         Manifests + metadata from build_eval_dataset.py
│   └── exports/
│       ├── v5_kaggle_export/        Flat audio/ + manifests/ for Kaggle upload (train/dev)
│       └── v5_eval_kaggle_export/   Flat audio/ + manifests/ for the held-out eval set
│
├── models/pretrained/            External backbones (spkrec-ecapa-voxceleb, etc.)
│
├── docs/                         Planning docs + reference material
│   ├── REPOSITORY_ARCHITECTURE_REPORT.md   Original analysis (speculative /src split; superseded
│   │                                        by this file for the code layout, still accurate for
│   │                                        the redundancy audit and data-flow diagrams)
│   ├── MIGRATION_PLAYBOOK.md                Step-by-step guide the reorg followed (adapted live)
│   ├── STORAGE_AUDIT_SUMMARY.md             Disk usage numbers from the audit
│   ├── dataset_inventory.md
│   ├── tree.txt
│   └── LICENSE-ODC-BY.txt                   Open Data Commons Attribution License (was "content")
│
└── git_repo/                     A SEPARATE git repository (own .git, remote:
                                   github.com/XERO47/Realtime-Voice-Clone) -- left completely
                                   untouched; not part of this project's reorg scope
```

## Root-Level Compatibility Symlinks

These exist so every script that hardcodes a relative path like `"v5_kaggle_export/manifests/..."`
keeps working unchanged, as long as it's invoked with the project root as the working directory:

| Symlink (repo root) | Points to |
|---|---|
| `minimal_export` | `data/raw/minimal_export` |
| `v5_dataset` | `data/processed/v5_dataset` |
| `v5_eval_dataset` | `data/processed/v5_eval_dataset` |
| `v5_kaggle_export` | `data/exports/v5_kaggle_export` |
| `v5_eval_kaggle_export` | `data/exports/v5_eval_kaggle_export` |
| `pretrained_models` | `models/pretrained` |

`audio_deepfake_datasets/` is the one directory that was **not** moved — it stays a real
directory at repo root (425 GB, untouched), with a symlink added at `data/raw/audio_deepfake_datasets`
pointing back to it, so `data/raw/` is a complete, consistent namespace without physically
touching the original corpus.

## What Changed From the Original Plan

The initial `REPOSITORY_ARCHITECTURE_REPORT.md` proposed splitting V5 into version-agnostic
`src/{generation,datasets,models,training,evaluation}/` modules. That was reconsidered during
execution because:

1. **`src/v5/` already existed** as a clean, modular library (built in an earlier session) —
   re-splitting it into function-based folders would have fragmented a working, cohesive unit
   for no benefit.
2. **The Kaggle monolith scripts are not refactorable into shared modules** without breaking
   their design contract: they're meant to be pasted whole into notebook cells that share
   Python globals across executions, not imported as packages. Splitting `model_trainer-v5.py`
   into `src/training/v5_trainer.py` + `src/models/v5_architecture.py` would have broken every
   downstream script that does `exec(open("model_trainer-v5.py").read())` expecting one
   self-contained blob.

The chosen split — `src/v5/` (library) vs `kaggle/v5/` (notebook-paste bundle) vs `legacy/`
(v1-v4 history) — reflects what the code actually needs to keep working, not an idealized
generic template.

## Known Follow-Ups (Not Done, Flagged for Decision)

- **`git_repo/`** (16 MB, its own git history, remote `XERO47/Realtime-Voice-Clone`) — left
  untouched at root. Unclear if this is a colleague's reference checkout or leftover clutter;
  recommend the user decide (delete, keep, or move to `third_party/`) since it has its own
  git state that shouldn't be touched blindly.
- **`archive/v5_backup_duplicate/`** — confirmed byte-identical to `src/v5/` at archive time;
  safe to delete once the user is comfortable (per the zero-deletion policy, left in place).
- **`src/v5/spoof_detector.pth`** (10 MB) — a trainable-only checkpoint left over from an
  earlier session's smoke test of `train.py`. Harmless, not referenced by anything; flagged
  for the user's awareness rather than silently removed.
