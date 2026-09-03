# Repository Reorganization: Migration Playbook
## Step-by-Step Execution Guide

**Duration:** 2-4 hours (manual path updates) + validation  
**Risk Level:** Low (no deletions, all moves are reversible)  
**Prerequisites:** Backup of repo (git snapshot) recommended

---

## Phase 1: Create New Directory Structure

### Step 1.1: Create Root Subdirectories

```bash
#!/bin/bash
cd <EXTERNAL_VOLUME> APFS/PERSONAL_PROGRAMMING_PROJECTS/SIH_2026_real_time_voice_deepfake_detection

# Create source code directory structure
mkdir -p src/{generation,datasets,models,training,evaluation,demo}

# Create data directory structure (symlinks, to be configured)
mkdir -p data/{raw,processed,exports,demos}

# Create supporting directories
mkdir -p legacy/{v1,v2,v3_training,v3_datasets,v4_training,v4_datasets,v5_inference_only,utilities}
mkdir -p archive/{snapshots,scripts_abandoned,v5_backup_old,analysis}
mkdir -p models/{v3,v4,v5,pretrained}
mkdir -p notebooks/{analysis,evaluation,demos}
mkdir -p tests
mkdir -p logs/{v3,v4,v5}
mkdir -p docs/archives
mkdir -p configs

echo "✓ Directory structure created successfully"
```

### Step 1.2: Copy (Don't Move Yet) Demo Files

Demo scripts and transcripts are frequently used; keep them accessible in `/src/demo/`:

```bash
# Create demo directory with transcripts
mkdir -p src/demo/transcripts

# Copy transcript files
cp demo_clone_transcript.txt src/demo/transcripts/general.txt
cp demo_scam_transcript.txt src/demo/transcripts/scam.txt

# Update transcripts permissions to read-only
chmod 444 src/demo/transcripts/*.txt

echo "✓ Demo transcripts organized in src/demo/transcripts/"
```

---

## Phase 2: Move Data Directories (Symlink or Physical Move)

### Option A: Symlinks (Recommended for Large Datasets)

If your data directories are on a different mount or you want to preserve original locations:

```bash
# Move data to data/ while keeping old symlinks in root for compatibility
cd <EXTERNAL_VOLUME> APFS/PERSONAL_PROGRAMMING_PROJECTS/SIH_2026_real_time_voice_deepfake_detection

# Create symlink mapping (do this AFTER backing up)
ln -s ../data/raw/audio_deepfake_datasets audio_deepfake_datasets
ln -s ../data/processed/v5_dataset v5_dataset
ln -s ../data/processed/v5_eval_dataset v5_eval_dataset
ln -s ../data/exports/v5_kaggle_export v5_kaggle_export
ln -s ../data/exports/v5_eval_kaggle_export v5_eval_kaggle_export
# ... etc for other directories
```

### Option B: Physical Move (If Space Allows)

```bash
# Move raw data
mv audio_deepfake_datasets data/raw/
mv minimal_export data/raw/

# Move processed datasets
mv v3_dataset data/processed/ 2>/dev/null || true
mv v4_dataset data/processed/ 2>/dev/null || true
mv v5_dataset data/processed/
mv v5_eval_dataset data/processed/

# Move Kaggle exports
mv v3_kaggle_export data/exports/ 2>/dev/null || true
mv v4_kaggle_export data/exports/ 2>/dev/null || true
mv v5_kaggle_export data/exports/
mv v5_eval_kaggle_export data/exports/

# Symlink from root for backward compatibility (temporary)
cd <EXTERNAL_VOLUME> APFS/PERSONAL_PROGRAMMING_PROJECTS/SIH_2026_real_time_voice_deepfake_detection
ln -s data/raw/audio_deepfake_datasets audio_deepfake_datasets
# ... etc

echo "✓ Data directories reorganized to /data/"
```

---

## Phase 3: Move and Refactor Python Scripts

### Step 3.1: Data Generation Scripts

```bash
# Move generation scripts to src/generation/
mv generate_chatterbox_dataset.py src/generation/chatterbox_generator.py
mv generate_chatterbox_dataset_minimal_dataset.py src/generation/
mv parallel_data_generator.py src/generation/parallel_generator.py
mv generate_manifest.py src/generation/manifest_utils.py
mv map_data.py src/generation/
mv pack_minimal_dataset.py src/generation/pack_utils.py

# Archive the copy
mv "parallel_data_generator copy.py" archive/scripts_abandoned/

echo "✓ Generation scripts moved to src/generation/"
```

### Step 3.2: Dataset Building Scripts

```bash
# Move dataset builders to src/datasets/
# Keep them in active version directory for now (refactoring is deeper work)
mv build_v3_dataset.py legacy/v3_datasets/
mv build_v4_dataset.py legacy/v4_datasets/
mv build_v5_dataset.py src/datasets/v5_builder.py
mv build_v5_eval_dataset.py src/datasets/v5_eval_builder.py

# Move export scripts
mv export_v3_dataset_for_kaggle.py legacy/v3_datasets/
mv export_v4_dataset_for_kaggle.py legacy/v4_datasets/
# V5 export (if exists) goes to src/datasets/

echo "✓ Dataset builders moved to src/datasets/ and legacy/"
```

### Step 3.3: Model Architecture Files

```bash
# Move model definitions to src/models/
mv model_v5_architecture.py src/models/v5_architecture.py
mv model_v5_architecture-fixed.py src/models/v5_architecture_inference.py

# Archive older model architectures if they exist
# mv model_v3_architecture.py legacy/v3_training/ (if exists)
# mv model_v4_architecture.py legacy/v4_training/ (if exists)

echo "✓ Model architectures moved to src/models/"
```

### Step 3.4: Training Scripts

```bash
# Move trainers to legacy/versioned directories
mv model_trainer-basic-v1.py legacy/v1/
mv model_trainer-v2.py legacy/v2/
mv model_trainer-v3.py legacy/v3_training/
mv model_trainer-v4.py legacy/v4_training/
mv model_trainer-v5.py src/training/v5_trainer.py

# Keep model_trainer.py in src (may be a wrapper)
# Audit first: grep -l "def main\|if __name__" model_trainer.py
# If it's a dispatcher, keep at root; if outdated, move to legacy

echo "✓ Training scripts moved to src/training/ and legacy/"
```

### Step 3.5: Evaluation & Benchmarking Scripts

```bash
# Move evaluation scripts
mv benchmark_inference_v5.py src/evaluation/benchmark.py
mv evaluate_v5.py src/evaluation/evaluate_checkpoint.py
mv test_500_clips_local.py src/evaluation/test_suite.py

echo "✓ Evaluation scripts moved to src/evaluation/"
```

### Step 3.6: Demo Generation Scripts

```bash
# Move demo generators
mv generate_demo_clone.py src/demo/general_demo.py
mv generate_demo_scam.py src/demo/scam_simulation.py

echo "✓ Demo scripts moved to src/demo/"
```

### Step 3.7: Utilities & Legacy

```bash
# Move utilities to legacy
mv legacy_corpus_indexers.py legacy/utilities/

# Backup for investigation
mkdir -p archive/git_repo_backup
mv git_repo archive/git_repo_backup/ 2>/dev/null || true
mv model-v3_review archive/analysis/

echo "✓ Utilities and misc files organized"
```

---

## Phase 4: Update Python Imports & Paths

### Step 4.1: Update Paths in `src/datasets/v5_builder.py`

**Before:**
```python
from pathlib import Path

DATA_ROOT = Path("audio_deepfake_datasets")
OUTPUT_DIR = Path("v5_dataset")
MANIFEST_DIR = Path("v5_dataset/manifests")
```

**After:**
```python
from pathlib import Path
import os

# Support both old relative paths and new structure
# Prioritize environment variables for data location
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data/raw/audio_deepfake_datasets"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "data/processed/v5_dataset"))
MANIFEST_DIR = OUTPUT_DIR / "manifests"

# For backward compatibility, also check root directory
if not DATA_ROOT.exists() and Path("audio_deepfake_datasets").exists():
    DATA_ROOT = Path("audio_deepfake_datasets")
if not OUTPUT_DIR.exists() and Path("v5_dataset").exists():
    OUTPUT_DIR = Path("v5_dataset")
```

### Step 4.2: Update Imports in `src/evaluation/test_suite.py`

**Before:**
```python
from pathlib import Path
MANIFEST = "v5_eval_kaggle_export/manifests/eval_manifest.csv"
```

**After:**
```python
from pathlib import Path
import os

# Use environment variable or default path
DATA_EXPORTS = Path(os.environ.get("DATA_EXPORTS", "data/exports"))
MANIFEST = DATA_EXPORTS / "v5_eval_kaggle_export/manifests/eval_manifest.csv"

# Fallback to old path for compatibility
if not MANIFEST.exists():
    MANIFEST = Path("v5_eval_kaggle_export/manifests/eval_manifest.csv")
```

### Step 4.3: Template for Path Updates in All Scripts

For **every script you moved**, apply this pattern:

```python
# Old import style (direct path reference)
from pathlib import Path
MODEL_PATH = "v5_kaggle_export/audio/file.flac"

# New import style (env-aware + fallback)
from pathlib import Path
import os

# Try environment variable first, then new structure, then fallback to old
MODEL_PATH = Path(
    os.environ.get(
        "DATA_EXPORTS",
        "data/exports"
    )
) / "v5_kaggle_export/audio/file.flac"

# Check old location if new path doesn't exist
if not MODEL_PATH.exists():
    MODEL_PATH = Path("v5_kaggle_export/audio/file.flac")
```

### Step 4.4: Create a `.env` File for Path Overrides

Create `configs/.env` (or `.env` at root) to centralize path configuration:

```bash
# configs/.env
export DATA_ROOT="data/raw/audio_deepfake_datasets"
export DATA_PROCESSED="data/processed"
export DATA_EXPORTS="data/exports"
export DATA_DEMOS="data/demos"
export OUTPUT_CHECKPOINT="models/v5/best_detector_fixed_v5.pth"
export VAL_MANIFEST="data/exports/v5_eval_kaggle_export/manifests/eval_manifest.csv"
```

Then source it in your scripts or shell:

```bash
source configs/.env
python src/training/v5_trainer.py
```

---

## Phase 5: Test & Validate

### Step 5.1: Quick Import Tests

```bash
cd <EXTERNAL_VOLUME> APFS/PERSONAL_PROGRAMMING_PROJECTS/SIH_2026_real_time_voice_deepfake_detection

# Test imports from new locations
python3 -c "import sys; sys.path.insert(0, 'src'); from evaluation.benchmark import benchmark_model; print('✓ Imports work')"

# Test data path discovery
python3 << 'EOF'
from pathlib import Path
import os

# Test paths
paths_to_check = [
    Path("data/raw/audio_deepfake_datasets"),
    Path("data/processed/v5_dataset"),
    Path("data/exports/v5_kaggle_export"),
]

for p in paths_to_check:
    exists = p.exists()
    symbol = "✓" if exists else "✗"
    print(f"{symbol} {p}")
EOF
```

### Step 5.2: Test Key Scripts

```bash
# Test V5 dataset builder
python3 src/datasets/v5_builder.py --dry-run 2>&1 | head -20

# Test V5 trainer
python3 src/training/v5_trainer.py --help 2>&1 | head -20

# Test evaluation
python3 src/evaluation/test_suite.py --help 2>&1 | head -20
```

### Step 5.3: Validate All Symlinks (if Used)

```bash
# Check all symlinks are valid
find . -maxdepth 1 -type l -exec ls -l {} \; | awk '{print $11, "→", $9}'

# Expected output:
# data/raw/audio_deepfake_datasets → audio_deepfake_datasets
# data/processed/v5_dataset → v5_dataset
# ... etc
```

---

## Phase 6: Archive Redundancy

### Step 6.1: Move Duplicate Directories

```bash
# Move v5 copy (only after confirming v5/ is the truth)
if [ -d "v5 copy" ]; then
    mv "v5 copy" archive/v5_backup_old/
    echo "✓ v5 copy archived"
fi
```

### Step 6.2: Archive Dated Export .Zips

```bash
# Archive Kaggle export zips (only if directories exist and are up-to-date)
ls -lh *.zip 2>/dev/null | grep -i "export\|kaggle"

# For each matching .zip, verify the directory exists and is recent:
# Then:
if [ -f "v5_kaggle_export.zip" ] && [ -d "data/exports/v5_kaggle_export" ]; then
    mv v5_kaggle_export.zip archive/snapshots/
    echo "✓ v5_kaggle_export.zip archived (directory backup in data/)"
fi
```

### Step 6.3: Archive Snapshot Zips

```bash
# Archive one-off snapshots (after 2-week hold)
mkdir -p archive/snapshots/review_hold
mv code_files.zip archive/snapshots/review_hold/ 2>/dev/null || true
mv data_generation_chatterbox.zip archive/snapshots/review_hold/ 2>/dev/null || true

echo "Archives placed in: archive/snapshots/review_hold/"
echo "Safe to delete after 2026-09-17 (2 weeks from now)"
```

---

## Phase 7: Cleanup & Documentation

### Step 7.1: Update `.gitignore`

Add new directories to ignore:

```bash
cat >> .gitignore << 'EOF'

# Reorganized data directories (keep code in git, not data)
data/raw/**/*.flac
data/raw/**/*.wav
data/processed/**/*.csv
data/exports/**/*.flac
data/exports/**/*.wav
models/**/*.pth
logs/**/*.log

# Development
notebooks/.ipynb_checkpoints/
EOF
```

### Step 7.2: Create README for New Structure

Create `docs/PROJECT_STRUCTURE.md`:

```markdown
# Project Structure Guide

## Directory Overview

- **src/** — All source code organized by function
  - `generation/` — Data generation & preprocessing
  - `datasets/` — Dataset building & export
  - `models/` — Model architectures
  - `training/` — Training pipelines
  - `evaluation/` — Evaluation & metrics
  - `demo/` — Demo generation

- **data/** — Data (NOT in git)
  - `raw/` — Original audio corpora
  - `processed/` — Built datasets (manifests + metadata)
  - `exports/` — Kaggle/deployment exports
  - `demos/` — Generated demo audio

- **models/** — Checkpoints & weights
  - `v5/` — V5 model checkpoints
  - `pretrained/` — External backbones (WavLM, etc.)

- **legacy/** — Previous versions (reference only)
  - `v1/`, `v2/`, etc. — Old trainers & builders

- **archive/** — Redundant files (for review before deletion)

## Running the Pipeline

```bash
# Set environment variables
source configs/.env

# Build dataset
python src/datasets/v5_builder.py

# Train model
python src/training/v5_trainer.py

# Evaluate
python src/evaluation/test_suite.py
```
```

### Step 7.3: Create Archive Inventory

Create `archive/README.md`:

```markdown
# Archive Inventory

This directory contains redundant files and superseded versions.

## What's Here & Why

### Snapshots (Safe to Delete After Review)
- `v5_backup_old/` — Duplicate of v5/ (kept for safety; delete after 2026-09-17)
- `snapshots/` — Old .zip archives (.zip copies of active directories)

### Superseded Versions (Keep for Reference)
- (populated by migration script)

## Deletion Checklist

- [ ] Compare v5_backup_old with v5/
- [ ] Verify v5_kaggle_export.zip vs. data/exports/v5_kaggle_export/
- [ ] Check when last accessed (via 'stat')
- [ ] Delete after 2-week review period (2026-09-17)
```

---

## Phase 8: Post-Migration Verification

### Checklist Before Final Cleanup

- [ ] All root .py scripts moved to `/src/`
- [ ] All data directories moved/symlinked to `/data/`
- [ ] All import paths updated with fallback logic
- [ ] Tested key pipelines: builder → trainer → evaluator
- [ ] No broken symlinks: `find . -type l -! -exec test -e {} \;`
- [ ] Environment variables documented in `configs/.env`
- [ ] Archive inventory created (`archive/README.md`)
- [ ] Project structure documented (`docs/PROJECT_STRUCTURE.md`)
- [ ] Root directory contains only: `.env`, `README.md`, `pyproject.toml`, `.gitignore`, `configs/`, `src/`, `data/`, `models/`, `legacy/`, `archive/`, `notebooks/`, `tests/`, `docs/`, `logs/`

### Command: Final Audit

```bash
#!/bin/bash
cd <EXTERNAL_VOLUME> APFS/PERSONAL_PROGRAMMING_PROJECTS/SIH_2026_real_time_voice_deepfake_detection

echo "=== ROOT DIRECTORY FINAL STATE ==="
ls -1 | grep -v '^\.git' | grep -v '^\.venv'

echo ""
echo "=== PYTHON FILES IN ROOT (should be 0 or minimal) ==="
ls -1 *.py 2>/dev/null || echo "  (none — good!)"

echo ""
echo "=== DATA DIRECTORY STRUCTURE ==="
find data -type d | head -15

echo ""
echo "=== SRC CODE STRUCTURE ==="
find src -type d | head -15

echo ""
echo "=== ARCHIVE CONTENTS ==="
du -sh archive/* 2>/dev/null

echo ""
echo "✓ Reorganization complete!"
```

---

## Rollback Plan (If Needed)

If anything breaks during migration:

```bash
# Git provides the safety net
git status                          # See what changed
git diff                            # Review changes
git checkout -- .                   # Revert all file moves
git clean -fd                       # Remove new directories (be careful!)

# Then try again more carefully, or adjust the approach
```

---

## Questions & Troubleshooting

**Q: Should I delete the archive immediately?**  
A: No. Keep for 2 weeks, test thoroughly, then delete.

**Q: What if scripts reference `<EXTERNAL_VOLUME>` absolute paths?**  
A: Replace with relative paths (e.g., `Path("data/raw/..."`). Use environment variables for external mounts.

**Q: Can I partially complete this migration?**  
A: Yes. Phases are independent. Start with Phase 1-2 (structure), skip Phase 6 (archiving) if unsure.

**Q: How long will this take?**  
A: 2-4 hours of manual work + validation.

---

**End of Playbook**  
For specific questions on any step, refer back to `REPOSITORY_ARCHITECTURE_REPORT.md`.
