# Dependency-Free LoRA Runtime & Checkpoint Merging

## 1. Rationale: Removing Heavy Dependencies in Serving

In training environments, Hugging Face `peft` is standard for parameter-efficient fine-tuning. However, introducing `peft` into production serving environments introduces operational risks:
1. **Packaging Bloat**: `peft` pulls in optional accelerators, PyTorch version constraints, and dynamic import hooks.
2. **Serialization Fragility**: Deserializing `peft` models across different library minor versions frequently fails due to module naming changes or configuration deprecations.
3. **Inference Overhead**: `peft` wrapper layers introduce Python dispatch overhead during real-time streaming passes.

To achieve maximum reliability, `deployment/detector_service/model.py` implements a **dependency-free native LoRA runtime** in pure PyTorch.

---

## 2. Mathematical & Module Design (`LoraLinear`)

`LoraLinear` matches the exact parameter namespace and mathematical forward pass of PEFT's `get_peft_model()`.

```
                   Input Tensor: x [B, T, D_in]
                                |
             +------------------+------------------+
             |                                     |
             v                                     v
     [Base Linear Layer]                 [LoRA Adapter Path]
   W_base: [D_out, D_in]             lora_A.default: [r, D_in]
             |                                     |
             |                                     v
             |                           lora_B.default: [D_out, r]
             |                                     |
             |                                     v
             |                           Scaling: (alpha / r)
             |                                     |
             +------------------+------------------+
                                |
                                v
                   Summation: W_base + (B * A) * scaling
                                |
                                v
                  Output Tensor: y [B, T, D_out]
```

### Module Code Implementation
```python
class LoraLinear(nn.Module):
    def __init__(self, source: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base_layer = nn.Linear(source.in_features, source.out_features, bias=source.bias is not None)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(source.in_features, rank, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(rank, source.out_features, bias=False)})
        self.scaling = alpha / rank

    @property
    def weight(self) -> Tensor:
        update = self.lora_B["default"].weight @ self.lora_A["default"].weight
        return self.base_layer.weight + update * self.scaling

    @property
    def bias(self) -> Tensor | None:
        return self.base_layer.bias

    def forward(self, inputs: Tensor) -> Tensor:
        return F.linear(inputs, self.weight, self.bias)
```

### Namespace Compatibility Contract
By using `ModuleDict({"default": ...})`, the parameter keys exactly match the Hugging Face PEFT dictionary structure:
- `wavlm.base_model.model.encoder.layers.{i}.attention.q_proj.lora_A.default.weight`
- `wavlm.base_model.model.encoder.layers.{i}.attention.q_proj.lora_B.default.weight`
- `wavlm.base_model.model.encoder.layers.{i}.attention.v_proj.lora_A.default.weight`
- `wavlm.base_model.model.encoder.layers.{i}.attention.v_proj.lora_B.default.weight`

Weights saved by `src/v6/train.py` via official PEFT load seamlessly into the deployment runtime without any dictionary key remapping or tensor conversions.

---

## 3. Two-Tier Checkpoint Loading & Merging Engine

Production checkpoints (`best_detector_v6.pth`) follow the **trainable delta contract**: they do not contain the ~360 MB frozen WavLM foundation model weights. The serving runtime reassembles the complete model dynamically upon `runtime.load()`.

```text
+------------------------------------+      +-----------------------------------+
| Trainable Delta Checkpoint         |      | Pretrained Backbone Checkpoint    |
| (CHECKPOINT_PATH, ~38.4 MB)        |      | (BACKBONE_CHECKPOINT_PATH)        |
| - LoRA adapters (A, B)             |      | - Frozen WavLM transformer blocks |
| - LogMel conv downsampler          |      | - Feature extractor conv stem     |
| - SincConv & RawResidualBlocks     |      +-----------------------------------+
| - BiCrossAttn & AASIST backend     |                        |
| - Binary classifier head           |                        v
+------------------------------------+         [Backbone State Filter]
                  |                         (extracts "wavlm_branch.wavlm...")
                  v                                           |
           [Merged State Dictionary] <------------------------+
                  |
                  v
       [TelephonyDetector.load_state_dict(strict=False)]
                  |
                  +---> Hard Missing Check (mel_transform ignored)
                  +---> Dead Weight Filter (da_head.* discarded)
```

### Loading Implementation Details (`DetectorRuntime.load`)
1. **Delta Deserialization**:
   ```python
   checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
   trained_state = checkpoint["model_state_dict"]
   ```
2. **Backbone Splicing**:
   If `BACKBONE_CHECKPOINT_PATH` exists on disk:
   ```python
   backbone_checkpoint = torch.load(BACKBONE_CHECKPOINT_PATH, map_location="cpu", weights_only=True)
   backbone_state = {
       k: v for k, v in backbone_checkpoint["model_state_dict"].items()
       if k.startswith("wavlm_branch.wavlm.base_model.model.")
   }
   merged_state = {**backbone_state, **trained_state}
   ```
   If no local backbone file is present, `WavLMModel.from_pretrained("microsoft/wavlm-base-plus")` downloads or reads from the local Hugging Face transformer cache.
3. **Missing Keys Whitelist**:
   ```python
   missing, unexpected = model.load_state_dict(merged_state, strict=False)
   hard_missing = [key for key in missing if "mel_transform" not in key]
   if hard_missing:
       raise RuntimeError(f"Checkpoint is missing required weights: {hard_missing}")
   ```
   *Rationale*: Torchaudio MelSpectrogram filterbank buffers are generated programmatically on initialization and do not need to be serialized in model weights.
4. **Dead Weight Pruning**:
   Any keys matching `da_head.*` in `unexpected` (from V6 domain-adversarial runs) are ignored. The attack discriminator is strictly an auxiliary training regularizer and has zero presence in deployment inference.
