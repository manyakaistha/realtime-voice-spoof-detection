# Training Policies, Optimization & Checkpoint Contracts

## 1. Hyperparameter Specification Matrix

The table below defines the authoritative hyperparameter contract for the V6 training loop (`src/v6/train.py`).

| Hyperparameter | Value | Description & Constraints |
|---|---|---|
| `NUM_EPOCHS` | `12` | Total training epochs over the capped manifest. |
| `BATCH_SIZE` | `16` | Micro-batch size per forward pass. |
| `GRAD_ACCUM_STEPS` | `2` | Gradient accumulation steps. |
| **Effective Batch Size** | **`32`** | Total samples per optimizer step ($16 \times 2$). |
| `NUM_WORKERS` | `4` | DataLoader background IPC worker processes. |
| `USE_AMP` | `True` | Automated Mixed Precision via `torch.amp`. |
| `EARLY_STOP_PATIENCE`| `4` | Maximum non-improving validation epochs before termination. |
| `CLIP_NORM` | `1.0` | Maximum gradient $L_2$ norm threshold (`clip_grad_norm_`). |
| `WEIGHT_DECAY` | `1e-4` | $L_2$ weight decay applied strictly to $\ge 2\text{D}$ parameter tensors. |
| `WARMUP_RATIO` | `0.05` | Fraction of total steps allocated to linear learning rate warmup ($5\%$). |

---

## 2. Parameter Groups & Multi-Tier Learning Rates (`build_optimizer`)

Because the architecture fuses a massive pretrained foundation model with custom lightweight graph layers, applying a uniform learning rate leads to either fine-tuning collapse (destroying WavLM) or underfitting in the graph backend.

`build_optimizer` partitions all trainable parameters into 5 distinct rate groups:

```
[All Trainable Parameters]
            |
            +---> LoRA Adapters (q_proj, v_proj) ------------> LR = 1e-5 (Preserve SSL)
            +---> WavLM Layer Norm & Softmax Weights --------> LR = 3e-5
            +---> Mel & SincNet Front-End Branches -----------> LR = 5e-5
            +---> AASIST Graph Backend & Classifier ----------> LR = 1e-4
            +---> Domain-Adversarial Head (GRL) --------------> LR = 1e-4
```

### Weight Decay Split Invariant (`split_decay`)
Weight decay is decoupled from 1D normalization and bias parameters:
- **Tensors with $\text{ndim} > 1$** (convolution kernels, linear projections): `weight_decay = 1e-4`.
- **Tensors with $\text{ndim} \le 1$** (biases, LayerNorm scale/shift, GroupNorm weights): `weight_decay = 0.0`.
- *Rationale*: Applying weight decay to scale/shift parameters destabilizes normalization layers and degrades training convergence.

---

## 3. Learning Rate Scheduler (`LambdaLR`)

The scheduler combines linear warmup with half-cycle cosine decay:
$$\text{warmup\_steps} = \lfloor 0.05 \times \text{total\_steps} \rfloor$$

$$\eta(t) = \begin{cases} 
\frac{t}{\text{warmup\_steps}} & \text{if } t < \text{warmup\_steps} \\
\max\left(\frac{10^{-6}}{\text{LR}_{\text{classifier}}}, \; 0.5 \cdot \left(1 + \cos\left(\pi \frac{t - \text{warmup\_steps}}{\text{total\_steps} - \text{warmup\_steps}}\right)\right)\right) & \text{if } t \ge \text{warmup\_steps}
\end{cases}$$
- Minimum learning rate floor: $1.0 \times 10^{-6}$.

---

## 4. Mixed Precision, Scaling & Exception Handling

The training loop utilizes PyTorch AMP with native `torch.amp.GradScaler`:

1. **Forward Autocast**:
   ```python
   with torch.amp.autocast('cuda', enabled=USE_AMP):
       outputs = model(audio)
       loss, parts = compute_losses(outputs, labels, da_targets, ce_criterion)
       loss = loss / GRAD_ACCUM_STEPS
   ```
2. **Non-Finite Loss Guard**:
   If `torch.isfinite(loss)` evaluates to `False` (due to audio corruptions or transient underflows), the batch is dropped, `n_skipped` is incremented, and the optimizer step is bypassed.
3. **Scaled Backward & Unscaling**:
   ```python
   scaler.scale(loss).backward()
   if accum_count % GRAD_ACCUM_STEPS == 0:
       scaler.unscale_(optimizer)
       torch.nn.utils.clip_grad_norm_(clip_params, max_norm=1.0)
       scaler.step(optimizer)
       scaler.update()
       scheduler.step()
       optimizer.zero_grad(set_to_none=True)
   ```

---

## 5. Lightweight Checkpoint Architecture (`collect_trainable_state`)

> [!TIP]
> **STORAGE EFFICIENCY CONTRACT**: The frozen WavLM backbone weighs **~360 MB**. Saving the full model state dictionary per epoch consumes excessive disk space and slows checkpoint uploads to W&B / Kaggle.

`src/v6/train.py` implements selective parameter filtering:
- Only parameters with `requires_grad == True` and buffers belonging to trainable submodules are saved.
- **Checkpoint Footprint**: Reduced from **~420 MB down to ~38.4 MB** ($> 90\%$ size reduction).
- At deployment time, `deployment/detector_service/model.py` loads the 38 MB delta and dynamically binds it to a freshly instantiated (or locally cached) WavLM backbone.

### Complete Checkpoint Payload Schema
```python
checkpoint = {
    "epoch": epoch,
    "model_config": {
        "wavlm_pretrained": "microsoft/wavlm-base-plus",
        "lora_r": 8, "lora_alpha": 16,
        "lora_target_modules": ["q_proj", "v_proj"],
        "lora_layers": [6, 7, 8, 9, 10, 11],
        "cross_attn_heads": 8, "gat_hidden": 128,
        "embedding_dim": 160, "raw_dim": 64, "mel_dim": 64,
        "n_attacks": 8, "da_lambda": 0.2,
        "sample_rate": 16000, "clip_samples": 64000,
        "label_map": {0: "bonafide_real", 1: "spoofed_fake"},
    },
    "model_state_dict": collect_trainable_state(model),  # ~38.4 MB
    "ce_optimal_threshold": float,                       # Operating threshold from dev EER
    "dev_eer": float,                                   # Primary selection metric
    "dev_per_attack_eer": dict,                         # {A09: eer, ..., A16: eer}
    "dev_per_family_eer": dict,                         # {TTS: eer, VC: eer, ...}
    "selection_metric": "pooled dev EER (ASVspoof5 A09-A16, unseen)",
    "corpus": "ASVspoof5 only",
    "train_attacks": ["A01", "A02", "A03", "A04", "A05", "A06", "A07", "A08"],
    "codec_augmentation": "real-codec (ffmpeg)" | "DSP approximation",
    "optimizer_state_dict": optimizer.state_dict(),
    "scheduler_state_dict": scheduler.state_dict(),
    "scaler_state_dict": scaler.state_dict(),
}
```
