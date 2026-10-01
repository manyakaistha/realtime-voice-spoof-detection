# Incidents & Operational Scar Tissue Index

This directory documents historical architectural failures, forensic autopsies, negative invariants ("Never / Do Not"), and resolved production incidents.

## Navigation & Document Routing

| Document | Key Topics Covered | Target Readers / Usage |
|---|---|---|
| [v3_forensic_audit.md](file://<REPO_ROOT>/references/incidents/v3_forensic_audit.md) | In-depth autopsy of the V3 failure mode: 98.99% attack classification accuracy vs 24% VC EER oscillation, the flawed speaker-consistency assumption, phase destruction via MaxPool, curriculum catastrophic forgetting. | System architects, ML researchers, and engineers designing loss functions or fusion layers. |
| [negative_invariants.md](file://<REPO_ROOT>/references/incidents/negative_invariants.md) | Exhaustive catalog of 12 frozen negative invariants ("Never / Do Not") with explicit mathematical, physical, and runtime causes. | All engineers and AI agents modifying dataset pipelines, models, or inference endpoints. |
| [operational_scar_tissue.md](file://<REPO_ROOT>/references/incidents/operational_scar_tissue.md) | Chronological incident register formatted as `Symptom -> Cause -> Fix -> Defensive Rule` (MPS float64 crash, Kaggle imports, non-finite loss spikes, headless W&B, checkpoint bloat, codec collapse). | On-call engineers, DevOps, and developers encountering unexpected training or runtime crashes. |

## Quick Rule Summary
1. **Never repeat V3's mistakes**: Do not train auxiliary classifiers to predict generator identity; do not max-pool raw waveforms; do not assume speaker consistency separates modern deepfakes from real speech.
2. **Consult negative invariants first**: Before proposing architectural changes, verify that the proposal does not violate any rule in `negative_invariants.md`.
3. **Record every incident**: Any unexpected silent failure, numerical instability, or platform quirk must be appended to `operational_scar_tissue.md`.
