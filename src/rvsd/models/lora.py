"""LoRA wrapper whose ``weight`` property includes the adapter delta.

``WavLMAttention`` hands ``q_proj.weight`` / ``v_proj.weight`` straight to
``F.multi_head_attention_forward``, which bypasses ``forward()`` of a standard PEFT ``LoraLinear``.
Exposing the merged weight as a property keeps both access paths on the adapted projection.
"""
from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch import nn

DEFAULT_LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "out_proj",
    "intermediate_dense",
    "output_dense",
)


class AttnLoraLinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False
        in_f = int(base_layer.in_features)
        out_f = int(base_layer.out_features)
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        self.in_features = in_f
        self.out_features = out_f
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Linear(in_f, self.r, bias=False)
        self.lora_B = nn.Linear(self.r, out_f, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    @property
    def weight(self) -> torch.Tensor:
        delta = (self.lora_B.weight @ self.lora_A.weight) * self.scaling
        return self.base_layer.weight + delta.to(dtype=self.base_layer.weight.dtype)

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base_layer.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        lora_out = self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scaling
        return base_out + lora_out.to(dtype=base_out.dtype)


def _resolve_encoder_layers(backbone: nn.Module):
    if hasattr(backbone, "encoder") and hasattr(backbone.encoder, "layers"):
        return backbone.encoder.layers
    if hasattr(backbone, "wav2vec2") and hasattr(backbone.wav2vec2.encoder, "layers"):
        return backbone.wav2vec2.encoder.layers
    raise ValueError(f"Cannot find encoder.layers in {type(backbone).__name__}")


def inject_all_layer_lora(
    backbone: nn.Module,
    *,
    target_names: Iterable[str] = DEFAULT_LORA_TARGETS,
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
) -> list[str]:
    """Freeze ``backbone`` and replace every matching ``nn.Linear`` in its encoder layers."""
    for p in backbone.parameters():
        p.requires_grad = False
    enc_layers = _resolve_encoder_layers(backbone)
    target_set = set(target_names)
    replaced: list[str] = []
    for idx in range(len(enc_layers)):
        layer = enc_layers[idx]
        for parent_name, parent_mod in layer.named_modules():
            for child_name, child in list(parent_mod.named_children()):
                if child_name in target_set and isinstance(child, nn.Linear):
                    setattr(parent_mod, child_name, AttnLoraLinear(child, r=r, alpha=alpha, dropout=dropout))
                    replaced.append(f"encoder.layers.{idx}.{parent_name}.{child_name}".replace("..", "."))
    if not replaced:
        raise RuntimeError(f"No linear modules matched targets={sorted(target_set)}")
    return replaced
