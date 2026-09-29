# Data Domain Reference Index

This directory documents the data architecture, protocol contracts, schema definitions, and ingestion safeguards for the deepfake detection system.

## Navigation & Document Routing

| Document | Key Topics Covered | Target Readers / Usage |
|---|---|---|
| [asvspoof5_protocol.md](file://<REPO_ROOT>/references/data/asvspoof5_protocol.md) | ASVspoof 5 corpus layout, partition contracts (train/dev/eval), full attack taxonomy (A01–A32), 11 eval codecs (C01–C11), acoustic condition leakage invariant. | Anyone working with dataset ingestion or training protocols. |
| [capping_and_splits.md](file://<REPO_ROOT>/references/data/capping_and_splits.md) | Capping quotas (142 GiB -> 11 GiB), speaker round-robin stratification (`speaker_stratified_take`), 5 frozen audit hard gates, 2-tier SHA-256 deduplication. | Engineers building or updating datasets, auditing leakage. |
| [manifests_and_schemas.md](file://<REPO_ROOT>/references/data/manifests_and_schemas.md) | 10-column manifest CSV schema contract, dynamic path resolution (`resolve_path_column`), flat export naming (`flatten_name`), multi-window eval slicing. | Developers building loaders or inspecting export manifests. |
| [synthetic_generation.md](file://<REPO_ROOT>/references/data/synthetic_generation.md) | Chatterbox-Nano generation pipeline, Common Voice transcript streaming, MPS float64 crash fix, sentence chunking rules, minimal dataset tools. | Engineers working on synthetic data generation or demo audio. |

## Quick Rule Summary
1. **Never use `acoustic_condition` as a feature**: It is `-` for 100% of bona fide audio and `AC1/2/3` for 100% of spoof audio in ASVspoof 5.
2. **Never break partition disjointness**: Train, dev, and eval must share zero speakers, zero attacks, zero filenames, and zero duplicate SHA-256 hashes.
3. **Paths must resolve portably**: Manifests must load on local workstations and Kaggle (`/kaggle/input/...`) via `resolve_path_column()`.
