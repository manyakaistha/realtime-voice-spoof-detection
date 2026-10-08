# Real-Time Voice Deepfake Detection

A voice deepfake / spoof detector: WavLM (frozen + LoRA) + log-Mel + a raw-waveform
SincConv branch, fused with bidirectional cross-attention and an AASIST graph-attention
backend, trained to separate bona fide speech from synthetic/cloned speech.

The current production line is **V5**, a Chatterbox-clone specialist. V1-V4 are kept
under `legacy/` as version history.

The ASVspoof5 generalization experiments are under `src/v6/`, `src/v7/`, and
[`src/v8/README.md`](src/v8/README.md). V8 is a new trainable candidate; it has
not yet been benchmarked on the held-out evaluation partition.

## Repository Layout

```
src/v5/            Clean, importable V5 library (model, dataset, metrics, train, evaluate)
                    -> see src/v5/README.md. Use this for local development.

kaggle/v5/          Self-contained, paste-into-one-notebook V5 scripts (model_trainer-v5.py,
                    build_v5_dataset.py, build_v5_eval_dataset.py, evaluate_v5.py, etc.)
                    -> use this set when running on Kaggle.

demo/               Chatterbox-clone demo generators (general disclosure clip + a disclosed
                    simulated-scam clip) used to show the detector catching cloned audio.

data_generation/    Corpus indexing & Chatterbox synthetic-dataset generation scripts,
                    shared across model versions.

legacy/             Superseded trainers/builders (v1-v4), kept for reference only.

archive/            Confirmed-redundant duplicates, held for reference (not deleted).

third_party/        Vendored reference source (Chatterbox upstream repo).

deployment/         Self-contained deployment package (FastAPI service + checkpoints).

data/               Data layer:
                      raw/        audio_deepfake_datasets (symlink; untouched, ~425 GB),
                                  minimal_export (real-audio pool used by V5)
                      processed/  v5_dataset, v5_eval_dataset (manifests + metadata)
                      exports/    v5_kaggle_export, v5_eval_kaggle_export (training data)

models/pretrained/  External backbones (speaker verification, etc.)

docs/               Planning docs, dataset inventory, license text.
```

## Compatibility Note

Root-level symlinks (`minimal_export`, `v5_dataset`, `v5_eval_dataset`,
`v5_kaggle_export`, `v5_eval_kaggle_export`, `pretrained_models`) point into `data/`
and `models/`. Every script that hardcodes these as relative paths (e.g.
`"v5_kaggle_export/manifests/train_manifest.csv"`) still works as long as it's run
**from the project root** — the symlinks resolve transparently.

## Quick Start

```bash
# Local development (importable library)
cd src/v5
python3 train.py                     # trains, checkpoints on CE-EER
python3 evaluate.py <checkpoint>     # real/TTS/clone accuracy breakdown

# Kaggle (paste these files into one notebook, in order)
kaggle/v5/build_v5_dataset.py
kaggle/v5/model_trainer-v5.py
kaggle/v5/evaluate_v5.py             # after model_trainer-v5.py's cell has run

# Demo generation (from project root)
python3 demo/generate_demo_clone.py
python3 demo/generate_demo_scam.py
```

See `docs/REPOSITORY_ARCHITECTURE_REPORT.md` for the full data-flow analysis and
`docs/MIGRATION_PLAYBOOK.md` for how this structure was reached.
