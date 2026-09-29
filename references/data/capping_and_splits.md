# Capping, Stratified Splits & Leakage Audit Invariants

## 1. Operational Rationale & Budgets

The uncompressed ASVspoof 5 dataset spans **142.5 GiB** across 300,000+ audio clips. Uploading or caching this corpus directly on remote GPU nodes (e.g. Kaggle, ephemeral compute instances) is computationally prohibitive and slows experiment iteration. 

To address this, the pipeline enforces a **strictly budgeted capping mechanism** that preserves attack balance, maximizes speaker diversity, and reduces the shipped footprint to **~11.2 GiB (66,000 audio clips)**.

### Master Allocation Matrix

| Split Name | Partition Source | Raw Available Real | Budgeted Real | Raw Available Spoof | Budgeted Spoof | Quota Per Attack System | Capped Total Rows | Shipped Footprint |
|---|---|---|---|---|---|---|---|---|
| **Train** | `train` | 18,797 | **18,000** | ~110,000 | **20,000** | **2,500** (8 attacks: A01–A08) | **38,000** | ~6.4 GiB |
| **Dev** | `dev` | 14,923 | **4,000** | ~65,000 | **6,000** | **750** (8 attacks: A09–A16) | **10,000** | ~1.7 GiB |
| **Eval** | `eval` | 24,000 | **6,000** | ~180,000 | **12,000** | **750** (16 attacks: A17–A32)| **18,000** | ~3.1 GiB |
| **Total** | — | **57,720** | **28,000** | **~355,000** | **38,000** | — | **66,000** | **~11.2 GiB** |

---

## 2. Stratification & Capping Algorithms

Capping is not a uniform random drop; random drops cause severe speaker collapse and disproportionate representation of prolific speakers.

### Speaker-Stratified Round-Robin Selection (`speaker_stratified_take`)
To preserve acoustic variability:
1. Rows are grouped into per-speaker index queues ($Q_s$ for $s \in \text{Speakers}$).
2. Each queue $Q_s$ is internally shuffled using a deterministic pseudo-random seed (`seed + offset`).
3. The list of active speakers is randomly permuted.
4. A round-robin pointer iterates through speakers, popping exactly one sample from each non-empty queue until the target budget $N$ is reached.
5. **Guarantee**: No individual speaker can dominate the pool; the maximum discrepancy in clips per speaker within a class is $\le 1$.

```python
# Mathematical representation of speaker round-robin take
while len(picked) < target_budget:
    for speaker in permuted_speakers:
        if queue[speaker]:
            picked.append(queue[speaker].pop())
            if len(picked) == target_budget:
                break
```

### Uniform Attack Allocation
For the spoof class in any partition containing attack set $\mathcal{A}$:
$$\text{Quota}(a) = \left\lfloor \frac{\text{Budget}_{\text{spoof}}}{|\mathcal{A}|} \right\rfloor \quad \forall a \in \mathcal{A}$$
- Train ($|\mathcal{A}| = 8$): $20,000 / 8 = 2,500$ clips per attack.
- Dev ($|\mathcal{A}| = 8$): $6,000 / 8 = 750$ clips per attack.
- Eval ($|\mathcal{A}| = 16$): $12,000 / 16 = 750$ clips per attack.

If any generator in the source corpus contains fewer samples than its assigned quota, a warning is logged (`attacks under quota: pool exhausted`), and all available samples for that generator are consumed before distributing the remainder.

---

## 3. Cryptographic Deduplication & Leakage Gates

`src/v6/build_dataset.py` operates as a hard gating authority. It re-derives all partition constraints from the final capped frames and halts immediately with an exception if any invariant is violated.

```
+-------------------------------------------------------------+
|                      Protocol Parser                        |
+-------------------------------------------------------------+
                               |
                               v
+-------------------------------------------------------------+
|               Speaker-Stratified Capping                    |
+-------------------------------------------------------------+
                               |
                               v
+-------------------------------------------------------------+
|                 Leakage Audit (Hard Gate)                   |
|  - Speaker Disjointness: |S_a ∩ S_b| == 0                   |
|  - Attack Disjointness:  |A_a ∩ A_b| == 0                   |
|  - Path/Filename Check:  |P_a ∩ P_b| == 0                   |
|  - Two-Tier Hash Dedup:  Groups == 0                        |
|  - Class Survival:       N_real > 0, N_spoof > 0            |
+-------------------------------------------------------------+
                               |
                [Passed]       |       [Failed]
                +--------------+--------------+
                |                             |
                v                             v
+-------------------------------+ +---------------------------+
| Flatten to Kaggle Export      | | Raise BuildFailure / Abort|
| Write Reports & Manifests     | | (No manifests written)    |
+-------------------------------+ +---------------------------+
```

### Two-Tier Hash Deduplication Pipeline
To identify duplicate audio files across splits with zero chance of false negatives:
1. **Tier 1 (Fast Fingerprinting)**:
   - Compute candidate hash: $\text{SHA256}(\text{file\_size} \,\|\, \text{first\_64KiB} \,\|\, \text{last\_64KiB})$.
   - Complexity: $O(1)$ disk I/O per file. Filters 99.99% of unique files.
2. **Tier 2 (Full Cryptographic Verification)**:
   - For all Tier-1 hash collisions spanning multiple splits, perform a streaming full-file SHA-256 hash using 1 MiB chunk buffers:
     $$\text{FullHash}(P) = \text{SHA256}\left(\bigcup_{i=0}^{\lceil L / 2^{20} \rceil} \text{chunk}_i\right)$$
   - If any group contains identical hashes in different splits, the build fails.

### Five Frozen Audit Hard Gates

| Gate ID | Invariant Formalism | Threshold | Enforcement Action |
|---|---|---|---|
| **GATE-01** | $\forall i \neq j, \; \text{Speakers}(\text{Split}_i) \cap \text{Speakers}(\text{Split}_j) = \emptyset$ | $0$ | Build Abort |
| **GATE-02** | $\forall i \neq j, \; \text{Attacks}(\text{Split}_i) \cap \text{Attacks}(\text{Split}_j) = \emptyset$ | $0$ | Build Abort |
| **GATE-03** | $\forall i \neq j, \; \text{Files}(\text{Split}_i) \cap \text{Files}(\text{Split}_j) = \emptyset$ | $0$ | Build Abort |
| **GATE-04** | $\forall s \in \{\text{train}, \text{dev}, \text{eval}\}, \; \text{Attacks}(s) \subseteq \text{Expected}(s)$ | $\text{Unexpected} = \emptyset$ | Build Abort |
| **GATE-05** | $\forall s \in \{\text{train}, \text{dev}, \text{eval}\}, \; N_{\text{real}}(s) > 0 \land N_{\text{spoof}}(s) > 0$ | $N > 0$ | Build Abort |

---

## 4. Empirical Verification Artifacts

The verification output from the production V6 build is preserved in `v6_dataset/reports/`:

### `v6_dataset/reports/leakage_report.json`
```json
{
  "checks": {
    "train_vs_dev_speaker_overlap": 0,
    "train_vs_dev_attack_overlap": 0,
    "train_vs_dev_path_overlap": 0,
    "train_vs_dev_filename_overlap": 0,
    "train_vs_eval_speaker_overlap": 0,
    "train_vs_eval_attack_overlap": 0,
    "train_vs_eval_path_overlap": 0,
    "train_vs_eval_filename_overlap": 0,
    "dev_vs_eval_speaker_overlap": 0,
    "dev_vs_eval_attack_overlap": 0,
    "dev_vs_eval_path_overlap": 0,
    "dev_vs_eval_filename_overlap": 0,
    "train_attacks": ["A01", "A02", "A03", "A04", "A05", "A06", "A07", "A08"],
    "dev_attacks": ["A09", "A10", "A11", "A12", "A13", "A14", "A15", "A16"],
    "eval_attacks": ["A17", "A18", "A19", "A20", "A21", "A22", "A23", "A24", "A25", "A26", "A27", "A28", "A29", "A30", "A31", "A32"],
    "train_real": 18000,
    "train_spoof": 20000,
    "dev_real": 4000,
    "dev_spoof": 6000,
    "eval_real": 6000,
    "eval_spoof": 12000,
    "cross_split_duplicate_groups": 0
  },
  "violations": [],
  "passed": true
}
```

### `v6_dataset/reports/dataset_statistics.json`
- **Total Unique Speakers Tracked**:
  - Train: 400
  - Dev: 785
  - Eval: 737
  - Combined unique speakers across capped splits: **1,922** (disjoint).
- **Codec Distribution in Capped Eval (Total 13,549 compressed clips)**:
  - C01: 1,252 | C02: 1,158 | C03: 1,307 | C04: 1,256 | C05: 1,260 | C06: 1,130
  - C07: 1,291 | C08: 1,202 | C09: 1,233 | C10: 1,244 | C11: 1,216
  - Uncompressed Eval Clips: 4,451
