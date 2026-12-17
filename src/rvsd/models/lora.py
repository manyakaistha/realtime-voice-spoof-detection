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
        self._merged = False
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    @torch.no_grad()
    def merge(self) -> AttnLoraLinear:
        """Fold the LoRA delta into ``base_layer.weight`` in FP32 and mark merged."""
        if self._merged:
            return self
        delta = (self.lora_B.weight.detach().float() @ self.lora_A.weight.detach().float()) * self.scaling
        merged = self.base_layer.weight.detach().float() + delta
        self.base_layer.weight.data.copy_(merged.to(dtype=self.base_layer.weight.dtype))
        self._merged = True
        return self

    @torch.no_grad()
    def unmerge(self) -> AttnLoraLinear:
        """Subtract the LoRA delta from ``base_layer.weight`` in FP32 to restore ``W_0``."""
        if not self._merged:
            return self
        delta = (self.lora_B.weight.detach().float() @ self.lora_A.weight.detach().float()) * self.scaling
        restored = self.base_layer.weight.detach().float() - delta
        self.base_layer.weight.data.copy_(restored.to(dtype=self.base_layer.weight.dtype))
        self._merged = False
        return self

    def train(self, mode: bool = True) -> AttnLoraLinear:
        if mode and self._merged:
            self.unmerge()
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        if self._merged:
            self.unmerge()
        return super()._load_from_state_dict(*args, **kwargs)

    @property
    def weight(self) -> torch.Tensor:
        if self._merged:
            return self.base_layer.weight
        delta = (self.lora_B.weight @ self.lora_A.weight) * self.scaling
        if delta.dtype != self.base_layer.weight.dtype:
            delta = delta.to(dtype=self.base_layer.weight.dtype)
        return self.base_layer.weight + delta

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base_layer.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._merged:
            return self.base_layer(x)
        base_out = self.base_layer(x)
        inp = self.lora_dropout(x) if self.training else x
        lora_out = self.lora_B(self.lora_A(inp)) * self.scaling
        if lora_out.dtype != base_out.dtype:
            lora_out = lora_out.to(dtype=base_out.dtype)
        return base_out + lora_out


def merge_lora(module: nn.Module) -> nn.Module:
    """Merge every :class:`AttnLoraLinear` adapter inside ``module``."""
    for child in module.modules():
        if isinstance(child, AttnLoraLinear):
            child.merge()
    return module


def unmerge_lora(module: nn.Module) -> nn.Module:
    """Unmerge every :class:`AttnLoraLinear` adapter inside ``module``."""
    for child in module.modules():
        if isinstance(child, AttnLoraLinear):
            child.unmerge()
    return module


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
