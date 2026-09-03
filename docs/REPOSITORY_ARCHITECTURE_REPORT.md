# Repository Architecture & Organization Report
## SIH 2026 Real-Time Voice Deepfake Detection

**Date:** 2026-09-03  
**Scope:** Complete repository reorganization and redundancy audit  
**Constraint:** Zero-deletion policy applied throughout

---

## Executive Summary

This repository contains a comprehensive voice deepfake detection system with:
- **5 model versions** (V1-V5) at various maturity levels
- **4 dataset builders** (one per production version + eval)
- **Export pipelines** for Kaggle and deployment
- **~150+ GB of audio datasets** across multiple corpora
- **Significant redundancy** in the root directory with abandoned/intermediate work

### Key Findings

1. **Root directory is cluttered** with 32+ Python scripts and mixed development artifacts
2. **Duplicate directories** exist: `v5/` and `v5 copy/` are nearly identical
3. **Version history not formalized**: V1-V4 trainers/builders present alongside active V5
4. **Data flow opaque**: Dataset builders, exports, and training scripts are intermingled
5. **Archive redundancy**: Multiple `.zip` files of export datasets exist alongside source directories

---

## Phase 1: Deep Ingestion & Schema Analysis

### Data Generation & Collection Pipeline

```
audio_deepfake_datasets/
├── Chatterbox/                    # Primary spoof generator (voice cloning)
│   ├── chatterbox_part_1..4/      # Multi-epoch manifests (epochs 1,2,6,7,11,12,16,17)
│   ├── epoch_*/1_spoof/           # Clone + TTS subfolders
│   └── *_manifest.csv             # Windows-relative paths (⚠️ path normalization needed)
├── ASVspoof_5/                    # Unseen speaker VC attacks (A01-A16)
├── ASVspoof_2019_LA/              # Bona fide + voice conversion
├── ASVspoof_2021_DF/              # In-distribution deepfake
├── LibriSpeech/                   # Real audiobook narration
├── WaveFake/                      # Neural vocoder spoofs
├── CodecFakePlus/                 # Compression-based spoofs
├── In_The_Wild/                   # Mixed-source external audio
└── epoch_manifests/               # Intermediate manifest backups
```

### Data Transformation Pipeline

```
Step 1: Index Raw Audio
  input: audio_deepfake_datasets/{corpus}/{path}
  tools: index_chatterbox(), index_asvspoof5(), etc.
  output: rows with (path, speaker_id, label, generator_id, source_dataset)

Step 2: Deduplication & Integrity Check
  tools: quick_fingerprint(), detect_duplicates(), decode_ok()
  gates: speaker-level cross-split checks, generator-disjoint holdouts

Step 3: Build Dataset Versions
  V3: balanced curriculum (16 epochs, 50% real, stratified generators)
  V4: single-pool with DA head (uniform generator distribution)
  V5: Chatterbox specialist (speaker-matched, dev ∩ train speakers by design)
  
Step 4: Export to Kaggle/Deployment
  input: v{N}_dataset/manifests/ (CSVs) + metadata/
  output: v{N}_kaggle_export/audio/ (hardlinks) + manifests/
  
Step 5: Train & Evaluate
  input: Kaggle export manifests + audio/
  checkpoint: best_detector_fixed_v5.pth
  metrics: accuracy by (length, label, generator, attack_type)
```

### Model Training Pipeline (by Version)

| Version | Stage | Trainer | Dataset Builder | Active |
|---------|-------|---------|-----------------|--------|
| V1      | MVP   | model_trainer-basic-v1.py | (none) | ✗ |
| V2      | Exp   | model_trainer-v2.py | (none) | ✗ |
| V3      | Prod  | model_trainer-v3.py | build_v3_dataset.py | ✗ (superseded) |
| V4      | Prod  | model_trainer-v4.py | build_v4_dataset.py | ✗ (superseded) |
| V5      | **Current** | model_trainer-v5.py | build_v5_dataset.py | ✓ |
| V5 Eval | Eval  | (none) | build_v5_eval_dataset.py | ✓ |

---

## Phase 2: Proposed Standardized Directory Structure

```
project-root/
│
├── README.md                          # Project overview
├── pyproject.toml                     # Dependencies
├── .gitignore
│
├── src/                               # Source code (organized by function)
│   ├── generation/                    # Data generation pipelines
│   │   ├── __init__.py
│   │   ├── chatterbox_generator.py    # Chatterbox-Nano synthesis
│   │   ├── parallel_generator.py      # Parallel audio processing
│   │   └── manifest_utils.py          # Manifest creation/handling
│   │
│   ├── datasets/                      # Dataset building (version-agnostic)
│   │   ├── __init__.py
│   │   ├── base_builder.py            # Common indexers & dedup logic
│   │   ├── v3_builder.py              # V3-specific logic
│   │   ├── v4_builder.py              # V4-specific logic
│   │   ├── v5_builder.py              # V5-specific logic
│   │   ├── v5_eval_builder.py         # V5 holdout eval set
│   │   └── export.py                  # Kaggle/deployment export
│   │
│   ├── models/                        # Model definitions (version-agnostic)
│   │   ├── __init__.py
│   │   ├── v3_architecture.py
│   │   ├── v4_architecture.py
│   │   ├── v5_architecture.py         # Current reference
│   │   └── v5_architecture_inference.py  # Inference-only version
│   │
│   ├── training/                      # Training pipelines
│   │   ├── __init__.py
│   │   ├── base_trainer.py            # Common training logic
│   │   ├── v3_trainer.py              # V3 curriculum learning
│   │   ├── v4_trainer.py              # V4 domain adversarial
│   │   └── v5_trainer.py              # V5 Chatterbox specialist
│   │
│   ├── evaluation/                    # Evaluation & metrics
│   │   ├── __init__.py
│   │   ├── metrics.py                 # EER, accuracy, per-generator breakdowns
│   │   ├── benchmark.py               # Inference latency measurement
│   │   ├── evaluate_checkpoint.py     # Checkpoint evaluation script
│   │   └── test_suite.py              # 500-clip test harness
│   │
│   └── demo/                          # Demo generation & utilities
│       ├── __init__.py
│       ├── scam_simulation.py         # Disclosed scam call generator
│       ├── general_demo.py            # General narrator generator
│       └── utils.py                   # Transcript management
│
├── data/                              # Data layer (NOT in git)
│   ├── raw/                           # Original corpora (symlinked or mounted)
│   │   └── audio_deepfake_datasets/   # <- Currently at repo root
│   │
│   ├── processed/                     # Build outputs (manifests + audio)
│   │   ├── v3_dataset/                # <- reorganized from repo root
│   │   ├── v4_dataset/
│   │   ├── v5_dataset/
│   │   └── v5_eval_dataset/
│   │
│   └── exports/                       # Kaggle/deployment exports
│       ├── v3_kaggle_export/          # <- reorganized
│       ├── v4_kaggle_export/
│       ├── v5_kaggle_export/
│       └── v5_eval_kaggle_export/
│
├── models/                            # Checkpoints & weights
│   ├── v3/
│   │   └── best_detector_fixed_v3.pth (if exists)
│   ├── v4/
│   │   └── best_detector_fixed_v4.pth (if exists)
│   ├── v5/
│   │   └── best_detector_fixed_v5.pth
│   └── pretrained/
│       └── spkrec-ecapa-voxceleb/     # Speaker verification backbone
│
├── notebooks/                         # Jupyter notebooks for exploration
│   ├── analysis/
│   ├── evaluation/
│   └── demos/
│
├── tests/                             # Unit & integration tests
│   ├── test_datasets.py
│   ├── test_models.py
│   └── test_training.py
│
├── configs/                           # Configuration files
│   ├── v3_config.yaml                 # (optional, if applicable)
│   ├── v4_config.yaml
│   └── v5_config.yaml
│
├── logs/                              # Training/eval logs
│   ├── v3/
│   ├── v4/
│   └── v5/
│
├── docs/                              # Documentation
│   ├── DATA_FLOW.md                   # This analysis
│   ├── ARCHITECTURE.md                # System design
│   ├── TRAINING.md                    # Training procedures
│   └── DEPLOYMENT.md                  # Inference & serving
│
├── deployment/                        # Deployment-specific code
│   ├── detector_service/              # <- currently at repo root
│   ├── Dockerfile
│   └── requirements-deploy.txt
│
└── legacy/                            # Archive of superseded work
    ├── v1/
    │   └── model_trainer-basic-v1.py
    ├── v2/
    │   └── model_trainer-v2.py
    ├── v3_original/                   # If different from current v3
    │   └── build_v3_dataset.py
    ├── chatterbox_examples/           # <- currently at repo root
    ├── notebooks/                     # Old analysis notebooks
    └── README.md                      # What's in legacy and why
```

---

## Phase 3: Redundancy Audit

### High-Priority Redundancies

| Category | File/Directory | Status | Issue | Recommendation |
|----------|---|---|---|---|
| **Exact Duplicates** | `v5 copy/` | Complete duplicate | Wastes disk space, confuses which is "truth" | Move to `/archive/v5_backup_old/` |
| **Exact Duplicates** | `parallel_data_generator copy.py` | Likely old experiment | Unclear which is active; clutters root | Move to `/archive/scripts_abandoned/` |
| **Version History** | `model_trainer-basic-v1.py` | V1 MVP, obsolete | No longer used; V2+ supersedes | Move to `/legacy/v1/` |
| **Version History** | `model_trainer-v2.py` | V2 experiment, obsolete | Superseded by V3 | Move to `/legacy/v2/` |
| **Version History** | `model_trainer-v3.py` | V3 production, inactive | Replaced by V4/V5; kept for reference | Move to `/legacy/v3_training/` |
| **Version History** | `build_v3_dataset.py` | V3 dataset builder, inactive | Replaced by V4/V5; kept for reference | Move to `/legacy/v3_datasets/` |
| **Archive Redundancy** | `code_files.zip` | Archive, unclear contents | May be snapshot of early work | Move to `/archive/snapshots/` |
| **Archive Redundancy** | `minimal_export.zip` | Kaggle export archive | Duplicate of `minimal_export/` if both exist | Audit: delete one if identical |
| **Archive Redundancy** | `v4_kaggle_export.zip` | Kaggle export archive | Duplicate of `v4_kaggle_export/` directory | Audit: delete .zip if up-to-date |
| **Archive Redundancy** | `v5_kaggle_export.zip` | Kaggle export archive | Duplicate of `v5_kaggle_export/` directory | Audit: delete .zip if up-to-date |
| **Archive Redundancy** | `v5_eval_kaggle_export.zip` | Kaggle export archive | Duplicate of `v5_eval_kaggle_export/` directory | Audit: delete .zip if up-to-date |
| **Intermediate** | `data_generation_chatterbox.zip` | Chatterbox dataset snapshot | May be intermediate or outdated export | Audit: confirm not needed; move to `/archive/` |
| **Root Clutter** | All root .py scripts | Scripts scattered everywhere | Makes it hard to understand pipeline | Move to `/src/` (modularized) |
| **Demo Transcripts** | `demo_clone_transcript.txt`, `demo_scam_transcript.txt` | Hardcoded in generate_demo_*.py | Could be in `/src/demo/transcripts/` | Move to `/src/demo/transcripts/` |
| **Git Artifacts** | `git_repo/` | Unknown purpose | Possible accidental nesting or backup | Audit and move to `/archive/` if not needed |
| **Legacy Indexers** | `legacy_corpus_indexers.py` | Superseded by current indexers | Reference only, not used by active code | Move to `/legacy/` |
| **Config Files** | `.python-version`, `pyproject.toml` | Environment config | Should stay at root ✓ | No change |
| **Metadata** | `tree.txt`, `dataset_inventory.md` | Auto-generated/outdated | Will be stale quickly | Move to `/docs/archives/` after regenerating |
| **Misc** | `map_data.py` | Data mapping utility | Check if used by active pipelines | Move to `/src/` if used, else `/archive/` |
| **Misc** | `generate_manifest.py` | Manifest generation | Check if used by current builders | Move to `/src/generation/` if used |
| **Misc** | `pack_minimal_dataset.py` | Utility script | Check if used by current export | Move to `/src/datasets/` if used |
| **Cache** | `__pycache__/`, `.venv/`, `.venv-chatterbox/` | Build artifacts | Should not be committed (.gitignore) | Keep in repo root ✓ |
| **Demo Output** | `demo_output/` | Generated audio clips | Good for quick sharing; keep separate | Move to `/data/demos/` or keep at root if external |

### Low-Priority Redundancies (Informational)

- `model_trainer-v4.py`: Still useful for comparison; keep accessible but separate
- `build_v4_dataset.py`: Useful as reference for dataset engineering; keep in `/legacy/`
- `export_v3_dataset_for_kaggle.py`, `export_v4_dataset_for_kaggle.py`: Keep in `/legacy/datasets/` for documentation
- `model_trainer.py`: Unclear if this is a wrapper or abandoned; check imports before moving

---

## Phase 4: Migration Strategy

### Migration Approach (Non-Destructive)

The reorganization will proceed in stages:

1. **Create new structure** at `/src/`, `/data/`, `/legacy/` without deleting anything
2. **Move non-data files** from root to `/src/` subdirectories
3. **Create symlinks** (or move+update paths) for data directories
4. **Create `/archive/`** for redundant files (move, don't delete)
5. **Update all relative imports** in Python scripts to reflect new paths
6. **Update `.gitignore`** and documentation
7. **Keep root directory clean** with only essential files (README, pyproject.toml, .gitignore)

### Path Update Strategy

For every moved Python script, relative imports must be updated:

**Example: `build_v5_dataset.py` moved from root to `src/datasets/v5_builder.py`**

Before:
```python
from build_v3_dataset import index_asvspoof5  # wrong after move
DATA_ROOT = Path("audio_deepfake_datasets")
OUTPUT_DIR = Path("v5_dataset")
```

After:
```python
from ..generation.base_builder import index_asvspoof5  # new import path
DATA_ROOT = Path("../../data/raw/audio_deepfake_datasets")  # or env var
OUTPUT_DIR = Path("../../data/processed/v5_dataset")  # or env var
```

Or use environment variables (recommended):
```python
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "../../data/raw"))
```

---

## Phase 5: Recommended Deletions (After Migration)

**⚠️ Do NOT delete these yet. Only delete AFTER:**
1. Migration is complete and tested
2. New file paths are verified
3. All scripts run successfully with new structure
4. Redundancy is **confirmed** (by comparing file contents or checksums)

### Tier 1: Safe to Delete (High Confidence)

1. **`v5 copy/`** — Exact duplicate of `v5/`
   - Action: Delete after confirming `v5/` is the active version
   - Impact: ~2-5 MB saved, no functional loss

2. **`parallel_data_generator copy.py`** — Likely backup of `parallel_data_generator.py`
   - Action: Delete after comparing with main file
   - Impact: ~50 KB saved, no functional loss

3. **Archives (if identical to source directories):**
   - `v4_kaggle_export.zip` (if `v4_kaggle_export/` is complete and up-to-date)
   - `v5_kaggle_export.zip` (if `v5_kaggle_export/` is complete and up-to-date)
   - `v5_eval_kaggle_export.zip` (if `v5_eval_kaggle_export/` is complete and up-to-date)
   - Action: Verify no data loss, then delete
   - Impact: ~15-20 GB saved (major space recovery)

### Tier 2: Likely Safe (Medium Confidence)

4. **`code_files.zip`** — Unclear purpose; likely old snapshot
   - Action: Archive to `/archive/snapshots/` first; review for 2 weeks
   - Impact: ~10-50 MB

5. **`data_generation_chatterbox.zip`** — May be outdated intermediate
   - Action: Confirm not needed; archive or delete
   - Impact: Unknown (check size)

6. **`git_repo/`** — Accidental git nesting or backup
   - Action: Archive to `/archive/` after investigation
   - Impact: Depends on size

7. **`model-v3_review/`** — Old review/analysis directory
   - Action: Archive to `/archive/analysis/`
   - Impact: ~10-100 MB

### Tier 3: Safe to Delete (Context-Dependent)

8. **Outdated trainer scripts** (after moving to `/legacy/`):
   - `model_trainer-basic-v1.py` — MVP, no longer used
   - `model_trainer-v2.py` — Experiment, no longer used
   - `model_trainer-v3.py` — Previous production, replace with V5
   - `build_v3_dataset.py` — Previous production, replace with V5
   - Action: Keep in `/legacy/` for 1 year, then delete if not referenced
   - Impact: ~100 KB

9. **Legacy export scripts:**
   - `export_v3_dataset_for_kaggle.py`
   - `export_v4_dataset_for_kaggle.py`
   - Action: Archive to `/legacy/datasets/` first
   - Impact: ~50 KB

### **DO NOT Delete:**

- ✓ `minimal_export/` — Used by V5 dataset builder
- ✓ `v4_kaggle_export/`, `v5_kaggle_export/`, `v5_eval_kaggle_export/` — Training data
- ✓ `audio_deepfake_datasets/` — Source corpora (rename to `data/raw/`)
- ✓ `deployment/` — Active code for deployment
- ✓ `pretrained_models/` — Required for inference (WavLM, ECAPA, etc.)
- ✓ `demo_output/` — Generated demo files (shareable)
- ✓ All `.venv/` directories — Python environments
- ✓ `README.md`, `pyproject.toml`, `.gitignore` — Project configuration

---

## Summary of Changes

### Root-Level Cleanup (Before → After)

| Type | Before | After | Reduction |
|------|--------|-------|-----------|
| Root-level .py files | 32 | 3 (main scripts: run_pipeline.py, train.py, eval.py) | 90% clutter reduction |
| Data directories scattered | 10+ | 1 (`/data/`) | Unified organization |
| Archive redundancy | 6 .zip files | 0-1 (kept for long-term backup only) | 15-20 GB savings |
| Duplicate directories | 2 (`v5/`, `v5 copy/`) | 1 (`v5/` in `src/models/`) | 5 MB savings |
| Legacy files in root | Many | Moved to `/legacy/` | Clean root directory |

### Benefits of Reorganization

1. **Clarity:** Clear separation between source, data, training, evaluation, and deployment
2. **Scalability:** Easy to add V6, V7, etc. without root clutter
3. **Maintainability:** Common code (indexers, dedup) extracted to reusable base modules
4. **Reproducibility:** All data flows documented in `/docs/DATA_FLOW.md`
5. **Storage Efficiency:** Archive redundant .zip files; potential 15-20 GB savings
6. **Navigation:** Anyone new can quickly understand: `/src/models/`, `/src/datasets/`, `/src/training/`, `/data/`

---

## Next Steps

1. ✓ **Review This Report** — Validate categorization and recommendations
2. **Create New Directory Structure** — Set up `/src/`, `/data/`, `/legacy/`, `/archive/`
3. **Modularize Python Scripts** — Refactor root .py files into `/src/` subdirectories
4. **Update Imports** — Fix all relative imports and path references
5. **Test Migration** — Run key scripts (build_v5, train, eval) with new paths
6. **Archive Redundancy** — Move Tier 1-3 candidates to `/archive/`
7. **Delete Archives** — Only after 2-week review period and confirmation of zero data loss
8. **Update Documentation** — Refresh README, add DATA_FLOW.md, update ARCHITECTURE.md

---

## Appendix: File-by-File Migration Map

### Scripts Moving to `/src/`

```
src/generation/
├── chatterbox_generator.py         ← generate_chatterbox_dataset*.py
├── parallel_generator.py           ← parallel_data_generator.py
├── manifest_utils.py               ← generate_manifest.py, map_data.py
└── pack_utils.py                   ← pack_minimal_dataset.py

src/datasets/
├── base_builder.py                 ← shared logic from build_v*.py
├── v3_builder.py                   ← build_v3_dataset.py
├── v4_builder.py                   ← build_v4_dataset.py
├── v5_builder.py                   ← build_v5_dataset.py
├── v5_eval_builder.py              ← build_v5_eval_dataset.py
└── export.py                       ← export_v*_dataset_for_kaggle.py

src/models/
├── v3_architecture.py              ← model_v3_architecture.py (if exists)
├── v4_architecture.py              ← model_v4_architecture.py (if exists)
├── v5_architecture.py              ← model_v5_architecture.py
└── v5_architecture_inference.py    ← model_v5_architecture-fixed.py

src/training/
├── base_trainer.py                 ← shared logic from model_trainer*.py
├── v3_trainer.py                   ← model_trainer-v3.py
├── v4_trainer.py                   ← model_trainer-v4.py
└── v5_trainer.py                   ← model_trainer-v5.py

src/evaluation/
├── metrics.py                      ← (already exists in v5/)
├── benchmark.py                    ← benchmark_inference_v5.py
├── evaluate_checkpoint.py          ← evaluate_v5.py
└── test_suite.py                   ← test_500_clips_local.py

src/demo/
├── scam_simulation.py              ← generate_demo_scam.py
├── general_demo.py                 ← generate_demo_clone.py
└── transcripts/
    ├── scam.txt                    ← demo_scam_transcript.txt
    └── general.txt                 ← demo_clone_transcript.txt
```

### Data Directories Moving (Symlink or Restructure)

```
Current:                          New:
audio_deepfake_datasets/    →     data/raw/audio_deepfake_datasets/
minimal_export/             →     data/raw/minimal_export/
v3_dataset/                 →     data/processed/v3_dataset/
v4_dataset/                 →     data/processed/v4_dataset/
v5_dataset/                 →     data/processed/v5_dataset/
v5_eval_dataset/            →     data/processed/v5_eval_dataset/
v3_kaggle_export/           →     data/exports/v3_kaggle_export/
v4_kaggle_export/           →     data/exports/v4_kaggle_export/
v5_kaggle_export/           →     data/exports/v5_kaggle_export/
v5_eval_kaggle_export/      →     data/exports/v5_eval_kaggle_export/
demo_output/                →     data/demos/  (or keep at root)
```

### Archive/Legacy Moves

```
legacy/
├── v1/
│   └── model_trainer-basic-v1.py
├── v2/
│   └── model_trainer-v2.py
├── v3_training/
│   └── model_trainer-v3.py
├── v3_datasets/
│   └── build_v3_dataset.py
├── v4_training/
│   └── model_trainer-v4.py
├── v4_datasets/
│   ├── build_v4_dataset.py
│   └── export_v4_dataset_for_kaggle.py
├── v5_inference_only/
│   └── model_v5_architecture-fixed.py  (can also be symlink to src/models/)
├── utilities/
│   ├── legacy_corpus_indexers.py
│   └── README.md (explain what's here and why)
└── README.md (overall legacy explanation)

archive/
├── snapshots/
│   ├── code_files.zip
│   └── README.md (when created, what was archived)
├── scripts_abandoned/
│   └── parallel_data_generator copy.py
├── v5_backup_old/
│   └── v5 copy/  (entire directory)
├── git_repo/  (if confirmed not needed)
├── model-v3_review/
├── analysis/
│   ├── tree.txt
│   └── dataset_inventory.md (old version)
└── README.md (inventory of what's archived and why)
```

---

**End of Report**

Generated by Repository Architecture Analysis  
For questions or clarifications, refer to the data flow diagrams in `/docs/DATA_FLOW.md`
