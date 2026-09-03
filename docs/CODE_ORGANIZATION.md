# Code Organization Guide

This is the standing rule set for where files go in this repo. It exists because the repo
spent a long time as flat, undifferentiated root clutter — 32+ scripts, mixed versions, and
duplicate data all in one directory. The reorg (see `PROJECT_STRUCTURE.md`) fixed that once.
This document exists so it doesn't happen again.

**The test for any new file: "if someone reads only the directory name, do they know what
this is and whether they should touch it?"** If the answer requires opening the file, it's
in the wrong place.

---

## The Core Split: Four Questions

Before creating a file, answer these in order. The first one that applies decides the location.

### 1. Is it data, a checkpoint, or a generated artifact?

**→ `data/` or a model-checkpoint location. Never the repo root, never `src/`.**

| Kind | Location | Why |
|---|---|---|
| Original/source corpora | `data/raw/` | Never modified in place; treated as read-only |
| Built manifests + metadata (pre-export) | `data/processed/` | Output of a `build_dataset.py`-style script |
| Flattened audio + manifests for upload | `data/exports/` | Output of an export/flatten step, meant to leave the repo (Kaggle, etc.) |
| Trained weights | `models/<version>/` or `deployment/` if actively served | Never in `src/` — code and weights have different lifecycles |
| Generated demo/test output (audio, plots, reports) | A `*_output/` folder next to the script that made it, or `data/` if it's large | Regeneratable; never hand-edited |

**Rule:** if a file is the *output* of running a script, it is data, not code, no matter what
extension it has (`.csv`, `.json`, `.pth`, `.wav` — all data). It goes in `data/`, `models/`,
or a clearly-named output folder, and it goes in `.gitignore`.

### 2. Is it tied to exactly one model version, and is that version still current?

**→ Current version: lives with its purpose (see the code-kind rules below).**
**→ Superseded version: `legacy/v{N}/`.**

A script is "tied to a version" if it hardcodes that version's architecture, manifest schema,
or training recipe. `src/v5/model.py` is V5-specific by design — that's fine, it lives in
`src/v5/`. The moment V6 development starts, **V5 does not move**. It stays live until V6 is
the confirmed production version, then the whole `src/v5/` (or `kaggle/v5/`) directory moves
to `legacy/v5/` as one unit — never split apart, never partially archived.

**Rule:** version directories are archived whole, on the day they're superseded, not before
and not piecemeal. Don't pre-emptively archive a script just because it "might" be replaced.

### 3. Is it reusable across versions, or specific to one?

**→ Reusable across versions: `data_generation/` (or a future shared-utilities location).**
**→ Specific to one version: inside that version's own directory.**

Corpus indexers, the Chatterbox synthesis pipeline, manifest utilities — none of these change
when the *model* architecture changes. They produce raw material that any version's dataset
builder consumes. That's why they live in their own top-level `data_generation/`, independent
of `src/v5/`, `legacy/v3/`, etc.

**Rule:** before adding a new version-specific copy of a generation script, check whether the
existing one in `data_generation/` can just be parameterized instead. Duplication here is
exactly the smell the original reorg was cleaning up (`generate_chatterbox_dataset.py` vs
`generate_chatterbox_dataset_minimal_dataset.py` already show early signs of this — don't add
a third variant without first asking whether the second one should just take a flag).

### 4. Is it meant to be pasted into a notebook, or imported as a module?

**This is the one this repo actually got wrong once, so it gets its own section below.**

---

## The Kaggle-vs-Library Distinction

This repo carries **two parallel implementations of the same model version on purpose**:

- **`src/v5/`** — a real Python package. Files import from each other
  (`from model import DeepfakeDetector`). Meant to be run locally, tested, edited function by
  function. This is where you make surgical changes.
- **`kaggle/v5/`** — standalone scripts with no local imports between them. Each one is
  designed to be copy-pasted into a Kaggle notebook cell, where it shares Python's global
  namespace with the *previous* cell (`model_trainer-v5.py` defines `DeepfakeDetectorV4`;
  `evaluate_v5.py` expects that name to already exist in the interpreter, not import it).

**These are not the same code with a different file layout. They cannot be merged**, and
refactoring one into "clean modules" that the other imports will break the Kaggle-paste
workflow, because Kaggle cells don't do local package imports across pasted files reliably.

**Rule for new code in this category:**
- If it's meant to run *inside a Kaggle notebook alongside other pasted cells*, it goes in
  `kaggle/v{N}/`, stays self-contained (no `from .sibling import X`), and any reference to a
  sibling script's filename must be resolved via `Path(__file__).resolve().parent / "..."`,
  never a bare string — the bare-string version breaks the moment the file's invoked from a
  different working directory (this bit the repo once already, in
  `test_500_clips_local.py`'s `open("model_trainer-v5.py")` call).
- If it's meant to be imported and unit-tested locally, it goes in `src/v{N}/` and uses normal
  Python imports.
- If you're not sure which one you're writing, ask: "will this ever run as a notebook cell
  pasted after another cell, sharing that cell's global variables?" Yes → `kaggle/`. No → `src/`.

---

## Directory-by-Directory Reference

```
src/v{N}/            Importable library for the CURRENT production version only.
                      One directory per active version at most — if two versions are both
                      "current" at once, that's a sign one of them should have moved to legacy/.

kaggle/v{N}/          Notebook-paste bundle for the CURRENT production version.
                      Mirrors src/v{N}/'s functionality but is not code-shared with it.

demo/                 Anything that generates a demonstration artifact (audio, video, report)
                      for showing the model/system to someone. Not part of the detector itself.
                      Subfolder demo/transcripts/ (or demo/inputs/, demo/fixtures/, etc.) for
                      any small input files a demo script needs — never inline the transcript
                      as a string literal in the script; keep script and content separable.

data_generation/      Corpus indexing and synthetic-data generation, shared across ALL model
                      versions. If a script only makes sense for one version's schema, it does
                      NOT belong here — it belongs in that version's own directory instead.

legacy/v{N}/          A frozen, complete snapshot of a superseded version's code (trainer +
                      dataset builder + export script, whatever that version had). Never edited.
                      Never partially populated — moving a version to legacy/ means ALL of its
                      files move together in the same commit.

archive/              Confirmed-redundant duplicates or one-off artifacts kept only as a safety
                      net before deletion. Nothing here should be relied on by any active script.
                      Review periodically; this is the one place things are expected to
                      eventually be deleted from.

third_party/          Vendored copies of external repos kept for reference (not pip-installed
                      packages — those live in .venv and are never vendored here). If you can
                      `pip install` it, it doesn't go in third_party/.

deployment/            Self-contained, independently deployable unit. Has its own dependency
                      management if needed, its own checkpoints, its own entry point. Treat it
                      as a black box from the rest of the repo's perspective — nothing outside
                      deployment/ should import from inside it, and it should not import from
                      src/ or kaggle/ either (copy or symlink what it needs at deploy time,
                      don't create a live code dependency on a directory that reorganizes).

data/raw/              Read-only inputs. Never write here from a script — if a script's output
                      would land in data/raw/, that script is a corpus downloader/collector,
                      not a builder, and should be flagged as one explicitly.
data/processed/        Intermediate, structured outputs (manifests, metadata, indices) — not
                      meant to leave the repo, but too large/generated to commit to git.
data/exports/          Final, flattened outputs meant to be uploaded elsewhere (Kaggle, a
                      training cluster, a colleague). Once uploaded, these can be deleted
                      locally without losing anything — they're always rebuildable from
                      data/raw/ + the builder scripts, given enough time.

models/pretrained/     Third-party model weights (backbones, embeddings) fetched from external
                      sources, not trained by this project.
models/v{N}/           (if introduced) Checkpoints this project trained for version N, when
                      deployment/ isn't the right place (e.g., not yet in production).

docs/                  Anything whose primary purpose is being read by a human, not executed.
                      Planning docs, architecture reports, this file, dataset inventories.
```

---

## Naming Conventions

- **Version suffixes are explicit and consistent**: `v3`, `v4`, `v5` — never `V3`, `ver3`,
  `_v3_final`, `_v3_FINAL_v2`. If a version needs a sub-designation (e.g., "the fixed inference
  export"), that's a separate word, not a version-number mutation:
  `model_v5_architecture-fixed.py`, not `model_v5.1_architecture.py`.
- **No `copy` in a filename, ever.** A file called `x copy.py` or `x_copy.py` means one of two
  things happened: (a) someone made a backup and forgot to either delete it or diverge it
  meaningfully — resolve this immediately, don't commit it; or (b) it actually is a divergent
  variant, in which case it needs a real name describing what's different, not "copy."
- **No parenthetical disambiguators in tracked filenames** (`file (1).pth`, `export (2).zip`).
  These come from OS-level "keep both" downloads/duplicates and should be resolved to a single
  canonical name before the file is added to the repo.
- **Scripts describe what they produce, not how they were written**: `build_dataset.py`,
  not `new_dataset_builder_v2_final.py`.

---

## Path Conventions (the lesson this repo already learned once)

Two valid patterns exist in this repo. Pick the right one and don't mix them:

1. **CWD-relative, for scripts meant to be invoked from the project root.** Most of
   `src/v5/config.py`'s manifest paths work this way (`"v5_kaggle_export/manifests/..."`).
   This is fine *as long as every doc/comment says "run from the project root"* and the script
   never gets exec'd or imported from a different working directory.

2. **`__file__`-relative, for anything that references a sibling file by name.** Any time a
   script does `open("other_script.py")` or loads a fixture/transcript that lives next to it,
   resolve it as `Path(__file__).resolve().parent / "other_script.py"`. This is what
   `test_500_clips_local.py` and both `demo/generate_demo_*.py` scripts use — it means the
   file can be run or moved without silently breaking on a bare filename lookup.

**Rule: never reference a sibling file in the same directory as a bare string.** It will work
during development (when CWD happens to match) and break the first time someone runs the
script from a different location, or moves the directory. This already happened once in this
repo and cost a debugging cycle to catch.

---

## What Goes Wrong Without This (Anti-Patterns Already Cleaned Up Once)

Don't reintroduce these:

- **A `v5 copy/` sitting next to `v5/`** because someone wanted a safety net before an edit.
  Use git for that. If there's no git commit yet, make one — that's what commits are for.
- **Exported `.zip` archives living alongside the directory they're a zip of.** Pick one. If
  the directory is the working copy, the zip is either stale or redundant the moment it's made.
- **A generic `model_trainer.py`, `map_data.py`, `pack_dataset.py`** with no version or purpose
  in the name, sitting at the repo root, that nobody quite remembers whether it's still used.
  Name it for what it does, put it where this document says it goes, and if it turns out
  nothing calls it, move it to `legacy/misc/` or `archive/` rather than leaving it ambiguous.
- **Checkpoints committed inside a code directory** (`src/v5/spoof_detector.pth` is a real,
  currently-existing example of this — a leftover test artifact that should have gone in
  `.gitignore`'s `*.pth` rule and a `models/` or output folder, not next to `model.py`).
- **A raw-data directory receiving a write from a "builder" script.** If it ever does, that
  script has silently become a collector, and the read-only assumption behind `data/raw/` is
  now false for anyone else who assumes it's safe to treat as immutable.

---

## When a New Version (V6+) Starts

1. Create `src/v6/` and `kaggle/v6/` fresh — do not fork them from `v5/` by copy-paste inside
   the same directory. Copy `src/v5/` to `src/v6/` as a starting point if the architecture is
   similar, but immediately drop the V5-specific naming (`DeepfakeDetectorV4` inside `v5/`
   files is already a historical artifact from V4→V5 reuse — don't propagate that pattern
   again into V6).
2. Both V5 and V6 can coexist in `src/` and `kaggle/` while V6 is being validated. That's not
   a violation of the "one current version" rule — it's a deliberate overlap during the
   transition.
3. The moment V6 is confirmed as production (checkpoint deployed, V5 no longer being trained),
   move `src/v5/` and `kaggle/v5/` to `legacy/v5/` **in the same commit**, and update
   `deployment/` to point at the V6 checkpoint.
4. Update this file's examples from `v5` to whatever is current, if the specifics drift enough
   to matter. This document should describe the rules, which don't change with version number,
   but its examples should stay recognizable.

---

## Quick Reference: "Where Does My New File Go?"

```
Is it data / a checkpoint / generated output?
├── Yes → data/{raw,processed,exports}/ or models/ or a *_output/ folder. Add to .gitignore.
└── No, it's code or a doc.
    │
    Is it meant to be read by a human, not run?
    ├── Yes → docs/
    └── No, it's a script.
        │
        Does it only make sense for one specific model version's architecture/schema?
        ├── Yes, and that version is current → src/v{N}/ or kaggle/v{N}/ (see below)
        ├── Yes, and that version is superseded → legacy/v{N}/ (don't create new files here
        │                                          except when archiving a whole version)
        └── No, it's reusable across versions → data_generation/ (or demo/ if it's a
                                                  demonstration script, not model code)
            │
            [only if version-specific and current:]
            Will this run pasted into a Kaggle notebook cell, sharing globals with
            another pasted cell?
            ├── Yes → kaggle/v{N}/, self-contained, __file__-relative sibling references
            └── No, it's imported as a module → src/v{N}/, normal Python imports
```
