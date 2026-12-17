"""Two LoRA detectors sharing one frozen SSL backbone (WavLM-Large, XLS-R-300M, etc.).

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
import torch.nn.functional as F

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
        inp = self.dropout(value) if self.training else value
        return self.lora_B(self.lora_A(inp)) * self.scaling


class DualSlotAttnLoraLinear(nn.Module):
    """One frozen projection and two named LoRA slots, with ``AttnLoraLinear`` forward/weight semantics."""

    def __init__(
        self,
        slot_a: str,
        left: AttnLoraLinear,
        slot_b: str,
        right: AttnLoraLinear,
        selector: _ActiveSlot,
        *,
        cache_merged: bool = False,
    ):
        super().__init__()
        self.base_layer = left.base_layer
        self.base_layer.requires_grad_(False)
        self.slots = nn.ModuleDict({slot_a: _LoRASlot(left), slot_b: _LoRASlot(right)})
        self._selector = selector
        self.in_features = self.base_layer.in_features
        self.out_features = self.base_layer.out_features
        self._cache_merged = bool(cache_merged)
        self._cached_slot: str | None = None
        self._cached_weight: torch.Tensor | None = None

    def _invalidate_cache(self) -> None:
        self._cached_slot = None
        self._cached_weight = None

    def train(self, mode: bool = True) -> DualSlotAttnLoraLinear:
        if mode:
            self._invalidate_cache()
        return super().train(mode)

    def _apply(self, fn, recurse: bool = True):
        self._invalidate_cache()
        return super()._apply(fn, recurse=recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self._invalidate_cache()
        return super()._load_from_state_dict(*args, **kwargs)

    @property
    def active_slot(self) -> str:
        return self._selector.name

    def _compute_slot_weight(self, slot_name: str) -> torch.Tensor:
        adapter = self.slots[slot_name]
        delta = (adapter.lora_B.weight @ adapter.lora_A.weight) * adapter.scaling
        base_w = self.base_layer.weight
        if delta.dtype != base_w.dtype:
            delta = delta.to(dtype=base_w.dtype)
        return base_w + delta

    @property
    def weight(self):
        slot_name = self._selector.name
        if self._cache_merged and not self.training:
            if self._cached_slot != slot_name or self._cached_weight is None:
                with torch.no_grad():
                    self._cached_weight = self._compute_slot_weight(slot_name)
                self._cached_slot = slot_name
            return self._cached_weight
        return self._compute_slot_weight(slot_name)

    @property
    def bias(self):
        return self.base_layer.bias

    def forward(self, x):
        if self._cache_merged and not self.training:
            w = self.weight
            if w.dtype != x.dtype and not torch.is_autocast_enabled():
                w = w.to(dtype=x.dtype)
            b = self.base_layer.bias
            return F.linear(x, w, b)
        base = self.base_layer(x)
        lora_out = self.slots[self._selector.name](x)
        if lora_out.dtype != base.dtype:
            lora_out = lora_out.to(dtype=base.dtype)
        return base + lora_out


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


class SharedBackboneDualHead(nn.Module):
    """Takes ownership of two SSL detectors sharing the same frozen backbone, keeping one base plus both heads."""

    def __init__(
        self,
        left: SSLDetector,
        right: SSLDetector,
        *,
        slot_names: tuple[str, str] = ("slot_0", "slot_1"),
        expected_base_sha256: str | None = None,
        allowed_arches: tuple[str, ...] | None = None,
        expected_backbone_name: str | None = None,
        cache_merged: bool = False,
    ):
        super().__init__()
        slot_0, slot_1 = slot_names
        if allowed_arches is not None and (left.arch not in allowed_arches or right.arch not in allowed_arches):
            if allowed_arches == ("mhfa_disp",):
                raise ValueError(f"Shared WavLM requires two mhfa_disp detectors, got {(left.arch, right.arch)}")
            raise ValueError(f"SharedBackboneDualHead requires arches in {allowed_arches}, got {(left.arch, right.arch)}")
        if expected_backbone_name is not None:
            expected_resolved = resolve_backbone_name(expected_backbone_name)
            if any(resolve_backbone_name(d.backbone_name) != expected_resolved for d in (left, right)):
                raise ValueError(f"Shared backbone requires {expected_resolved} backbones")
        elif resolve_backbone_name(left.backbone_name) != resolve_backbone_name(right.backbone_name):
            raise ValueError(
                f"Shared backbone requires matching backbone names, got {(left.backbone_name, right.backbone_name)}"
            )
        left.unmerge_lora()
        right.unmerge_lora()
        left_bb, right_bb = left.ssl.backbone, right.ssl.backbone
        if type(left_bb) is not type(right_bb) or left_bb.config.to_dict() != right_bb.config.to_dict():
            raise ValueError("Shared backbone requires identical backbone configurations")
        left_hash, right_hash = frozen_backbone_sha256(left_bb), frozen_backbone_sha256(right_bb)
        if left_hash != right_hash or (expected_base_sha256 is not None and left_hash != expected_base_sha256):
            raise ValueError(
                f"Frozen backbone SHA-256 mismatch: {left_hash}, {right_hash}, expected={expected_base_sha256}"
            )
        self.base_sha256 = left_hash
        left_lora = {n: m for n, m in left_bb.named_modules() if isinstance(m, AttnLoraLinear)}
        right_lora = {n: m for n, m in right_bb.named_modules() if isinstance(m, AttnLoraLinear)}
        if not left_lora or left_lora.keys() != right_lora.keys():
            raise ValueError("Backbone checkpoints have different adapted projections")
        self._selector = _ActiveSlot(slot_0)
        self._forward_lock = threading.Lock()
        for name, layer in left_lora.items():
            parent, _, attr = name.rpartition(".")
            setattr(
                left_bb.get_submodule(parent),
                attr,
                DualSlotAttnLoraLinear(
                    slot_0, layer, slot_1, right_lora[name], self._selector, cache_merged=cache_merged
                ),
            )
        self.ssl = left.ssl
        self.norms = nn.ModuleDict({slot_0: left.ssl.per_layer_ln, slot_1: right.ssl.per_layer_ln})
        self.heads = nn.ModuleDict({slot_0: left.head, slot_1: right.head})
        self.slot_names = (slot_0, slot_1)
        self.eval()

    def forward(self, wave, wave_mask=None):
        if self.ssl.backbone.training:
            self.ssl.backbone.eval()
        effective_mask = wave_mask
        if effective_mask is not None and bool(effective_mask.all()):
            effective_mask = None
        normalized = normalize_wave_fp32(wave, effective_mask)
        kwargs: dict = {"output_hidden_states": True}
        if effective_mask is not None:
            kwargs["attention_mask"] = effective_mask.long()
        outputs = {}
        frame_mask = None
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
                    if effective_mask is not None and frame_mask is None:
                        frame_mask = self.ssl.downsample_mask(effective_mask, states.shape[2])
                    outputs[slot] = self.heads[slot](states, frame_mask)
            finally:
                self._selector.name = self.slot_names[0]
        return outputs


class SharedWavLMDualHead(SharedBackboneDualHead):
    """Takes ownership of two ``mhfa_disp`` detectors and keeps one WavLM-Large backbone plus both heads."""

    def __init__(
        self,
        left: SSLDetector,
        right: SSLDetector,
        *,
        slot_names: tuple[str, str] = ("wavlm_0", "wavlm_1"),
        expected_base_sha256: str | None = None,
        check_backbone_name: bool = True,
        cache_merged: bool = False,
    ):
        super().__init__(
            left,
            right,
            slot_names=slot_names,
            expected_base_sha256=expected_base_sha256,
            allowed_arches=("mhfa_disp",),
            expected_backbone_name=WAVLM_BACKBONE if check_backbone_name else None,
            cache_merged=cache_merged,
        )
