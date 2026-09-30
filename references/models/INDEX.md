# Models Domain Reference Index

This directory documents the neural network architecture, domain-adversarial gradient reversal mechanism, training optimization schedule, and multi-version evolution history.

## Navigation & Document Routing

| Document | Key Topics Covered | Target Readers / Usage |
|---|---|---|
| [architecture_multistream.md](file://<REPO_ROOT>/references/models/architecture_multistream.md) | Multi-stream front-end topology, Bidirectional Cross-Attention (W2M and M2W streams), AASIST heterogeneous graph attention (T/S/Master nodes), Top-K graph pooling, binary classifier. | Anyone implementing, debugging, or analyzing model forward passes. |
| [domain_adversarial_grl.md](file://<REPO_ROOT>/references/models/domain_adversarial_grl.md) | Domain Adversarial Head rationale, Gradient Reversal Layer autograd function, per-step dynamic $\alpha$ ramp schedule, loss masking on real speech, `da/attack_acc` diagnostic. | Engineers training or fine-tuning models for unseen attack generalization. |
| [training_and_optimization.md](file://<REPO_ROOT>/references/models/training_and_optimization.md) | 5-tier learning rates (LoRA 1e-5 to Classifier 1e-4), decoupled weight decay on $\ge 2\text{D}$ tensors, AMP scaling & non-finite loss skips, ~38 MB lightweight checkpoint contract. | Training engineers, hyperparameter tuners, and cluster operators. |
| [evolution_v1_to_v6.md](file://<REPO_ROOT>/references/models/evolution_v1_to_v6.md) | Historical genealogy from V1 to V6, comparative architecture matrix, forensic analysis of V3 failures (speaker consistency flaw, MaxPool phase destruction), V5 vs V6 divergence. | Systems architects, researchers, and technical leads reviewing design choices. |

## Quick Rule Summary
1. **Never step GRL $\alpha$ per epoch**: Must be stepped per optimizer step to avoid crushing early representations with 93% adversarial force.
2. **Never apply weight decay to 1D parameters**: Biases and normalization scale/shifts must have `weight_decay = 0.0`.
3. **Save only trainable state**: Strip frozen WavLM backbone weights from checkpoints to maintain the ~38.4 MB contract.
4. **Monitor `da/attack_acc`**: It must trend downward toward chance ($12.5\%$). High generator accuracy indicates memorization failure.
