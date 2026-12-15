"""Two LoRA MHFA-Disp detectors sharing one frozen WavLM-Large backbone.

Both detectors adapt the same pretrained weights with different LoRA slots, per-layer LayerNorms and
heads. Holding one copy of the base halves resident memory; the backbone is run once per slot with the
selector switched, so outputs match two independent detectors up to floating-point reordering.
"""
from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass

import torch
from torch import nn

from ..audio.windowing import normalize_wave_fp32
from .backbones import SSLDetector, collect_hidden_states, resolve_backbone_name
from .lora import AttnLoraLinear

WAVLM_BACKBONE = "microsoft/wavlm-large"


@dataclass
class _ActiveSlot:
    name: str


class _LoRASlot(nn.Module):
    def __init__(self, source: AttnLoraLinear):
        super().__init__()
        self.lora_A = source.lora_A
        self.lora_B = source.lora_B
        self.dropout = source.lora_dropout
        self.scaling = source.scaling

    def forward(self, value):
        return self.lora_B(self.lora_A(self.dropout(value))) * self.scaling


class DualSlotAttnLoraLinear(nn.Module):
    """One frozen projection and two named LoRA slots, with ``AttnLoraLinear`` forward/weight semantics."""

    def __init__(self, slot_a: str, left: AttnLoraLinear, slot_b: str, right: AttnLoraLinear, selector: _ActiveSlot):
        super().__init__()
        self.base_layer = left.base_layer
        self.base_layer.requires_grad_(False)
        self.slots = nn.ModuleDict({slot_a: _LoRASlot(left), slot_b: _LoRASlot(right)})
        self._selector = selector
        self.in_features = self.base_layer.in_features
        self.out_features = self.base_layer.out_features

    @property
    def active_slot(self) -> str:
        return self._selector.name

    @property
    def weight(self):
        adapter = self.slots[self.active_slot]
        delta = (adapter.lora_B.weight @ adapter.lora_A.weight) * adapter.scaling
        return self.base_layer.weight + delta.to(dtype=self.base_layer.weight.dtype)

    @property
    def bias(self):
        return self.base_layer.bias

    def forward(self, x):
        base = self.base_layer(x)
        return base + self.slots[self.active_slot](x).to(dtype=base.dtype)


def frozen_backbone_sha256(backbone: nn.Module) -> str:
    """Hash tensor names, dtypes, shapes and bytes of the frozen weights (LoRA tensors excluded)."""
    digest = hashlib.sha256()
    for key, tensor in sorted(backbone.state_dict().items()):
        if any(part in {"lora_A", "lora_B", "slots"} for part in key.split(".")):
            continue
        header = json.dumps((key, str(tensor.dtype), list(tensor.shape)), separators=(",", ":")).encode()
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        digest.update(memoryview(data))
    return digest.hexdigest()


class SharedWavLMDualHead(nn.Module):
    """Takes ownership of two ``mhfa_disp`` detectors and keeps one backbone plus both adapted heads."""

    def __init__(
        self,
        left: SSLDetector,
        right: SSLDetector,
        *,
        slot_names: tuple[str, str] = ("wavlm_0", "wavlm_1"),
        expected_base_sha256: str | None = None,
        check_backbone_name: bool = True,
    ):
        super().__init__()
        slot_0, slot_1 = slot_names
        if (left.arch, right.arch) != ("mhfa_disp", "mhfa_disp"):
            raise ValueError(f"Shared WavLM requires two mhfa_disp detectors, got {(left.arch, right.arch)}")
        if check_backbone_name and any(
            resolve_backbone_name(d.backbone_name) != WAVLM_BACKBONE for d in (left, right)
        ):
            raise ValueError(f"Shared WavLM requires {WAVLM_BACKBONE} backbones")
        left_bb, right_bb = left.ssl.backbone, right.ssl.backbone
        if type(left_bb) is not type(right_bb) or left_bb.config.to_dict() != right_bb.config.to_dict():
            raise ValueError("Shared WavLM requires identical backbone configurations")
        left_hash, right_hash = frozen_backbone_sha256(left_bb), frozen_backbone_sha256(right_bb)
        if left_hash != right_hash or (expected_base_sha256 is not None and left_hash != expected_base_sha256):
            raise ValueError(
                f"Frozen WavLM SHA-256 mismatch: {left_hash}, {right_hash}, expected={expected_base_sha256}"
            )
        self.base_sha256 = left_hash
        left_lora = {n: m for n, m in left_bb.named_modules() if isinstance(m, AttnLoraLinear)}
        right_lora = {n: m for n, m in right_bb.named_modules() if isinstance(m, AttnLoraLinear)}
        if not left_lora or left_lora.keys() != right_lora.keys():
            raise ValueError("WavLM checkpoints have different adapted projections")
        self._selector = _ActiveSlot(slot_0)
        self._forward_lock = threading.Lock()
        for name, layer in left_lora.items():
            parent, _, attr = name.rpartition(".")
            setattr(
                left_bb.get_submodule(parent), attr,
                DualSlotAttnLoraLinear(slot_0, layer, slot_1, right_lora[name], self._selector),
            )
        self.ssl = left.ssl
        self.norms = nn.ModuleDict({slot_0: left.ssl.per_layer_ln, slot_1: right.ssl.per_layer_ln})
        self.heads = nn.ModuleDict({slot_0: left.head, slot_1: right.head})
        self.slot_names = (slot_0, slot_1)
        self.eval()

    def forward(self, wave, wave_mask=None):
        normalized = normalize_wave_fp32(wave, wave_mask)
        kwargs = {"output_hidden_states": True}
        if wave_mask is not None:
            kwargs["attention_mask"] = wave_mask.long()
        outputs = {}
        with self._forward_lock:
            try:
                for slot in self.slot_names:
                    self._selector.name = slot
                    try:
                        out = self.ssl.backbone(normalized, **kwargs)
                    except TypeError:
                        out = self.ssl.backbone(
                            normalized, **{k: v for k, v in kwargs.items() if k != "attention_mask"}
                        )
                    states = self.norms[slot](collect_hidden_states(out))
                    outputs[slot] = self.heads[slot](states, self.ssl.downsample_mask(wave_mask, states.shape[2]))
            finally:
                self._selector.name = self.slot_names[0]
        return outputs
