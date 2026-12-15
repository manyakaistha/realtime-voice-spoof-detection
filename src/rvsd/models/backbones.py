"""SSL backbone adapter (HF model + LoRA + per-layer LayerNorm) and the unified detector."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ..audio.windowing import normalize_wave_fp32
from ..constants import BACKBONE_ALIASES, SUPPORTED_ARCHS
from .lora import DEFAULT_LORA_TARGETS, inject_all_layer_lora
from .mhfa import MHFADispBackend
from .nes2net import FixedNes2NetXBackend
from .sls_aasist import SLSAASISTBackend


def resolve_backbone_name(name: str) -> str:
    return BACKBONE_ALIASES.get(name, name)


def load_hf_backbone(pretrained: str, attn_impl: str = "sdpa") -> nn.Module:
    from transformers import AutoModel

    resolved = resolve_backbone_name(pretrained)
    try:
        return AutoModel.from_pretrained(resolved, attn_implementation=attn_impl)
    except (TypeError, ValueError):
        return AutoModel.from_pretrained(resolved)


def collect_hidden_states(out) -> tuple[torch.Tensor, ...]:
    """Hidden states with the final entry pinned to ``last_hidden_state``.

    The checkpoints were trained when ``hidden_states[-1]`` of the stable-layer-norm encoders (WavLM-Large,
    XLS-R) was the output of the final encoder LayerNorm. Newer ``transformers`` releases return the
    pre-norm activation there instead, which changes the scale of the last state by roughly 200x. The final
    LayerNorm output is always ``last_hidden_state``, so use it explicitly.
    """
    hidden = tuple(out.hidden_states)
    return hidden[:-1] + (out.last_hidden_state,)


class PerLayerNormStack(nn.Module):
    """One LayerNorm per hidden state; avoids the cross-layer RMS collapse of raw SSL layers."""

    def __init__(self, num_layers: int, hidden_size: int) -> None:
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in range(num_layers)])

    def forward(self, hidden_states) -> torch.Tensor:
        with torch.autocast("cuda", enabled=False):
            return torch.stack([ln(h.float()) for ln, h in zip(self.norms, hidden_states)], dim=1)  # [B, L, T, D]


class SSLBackboneAdapter(nn.Module):
    """Frozen SSL backbone with LoRA on every attention and FFN projection, followed by per-layer LN.

    Pass ``backbone`` to supply an already-constructed module (used by tests with tiny random configs);
    otherwise ``pretrained`` is resolved through the Hugging Face hub or local cache.
    """

    def __init__(
        self,
        pretrained: str = "microsoft/wavlm-large",
        *,
        backbone: nn.Module | None = None,
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        attn_impl: str = "sdpa",
    ) -> None:
        super().__init__()
        self.pretrained = resolve_backbone_name(pretrained)
        self.backbone = backbone if backbone is not None else load_hf_backbone(self.pretrained, attn_impl)
        self.hidden_size = int(self.backbone.config.hidden_size)
        self.num_hidden_layers = int(self.backbone.config.num_hidden_layers)
        self.num_states = self.num_hidden_layers + 1
        self.per_layer_ln = PerLayerNormStack(self.num_states, self.hidden_size)
        inject_all_layer_lora(
            self.backbone, target_names=DEFAULT_LORA_TARGETS, r=lora_r, alpha=lora_alpha, dropout=lora_dropout
        )

    def downsample_mask(self, wave_mask: torch.Tensor | None, target_frames: int) -> torch.Tensor | None:
        if wave_mask is None:
            return None
        if hasattr(self.backbone, "_get_feature_vector_attention_mask"):
            try:
                return self.backbone._get_feature_vector_attention_mask(target_frames, wave_mask)
            except Exception:
                pass
        pooled = nn.functional.adaptive_avg_pool1d(wave_mask.float().unsqueeze(1), target_frames).squeeze(1)
        return pooled > 0.5

    def forward(
        self, wave: torch.Tensor, wave_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        self.backbone.eval()
        norm_wave = normalize_wave_fp32(wave, wave_mask)
        kwargs: dict[str, Any] = {"output_hidden_states": True}
        if wave_mask is not None:
            kwargs["attention_mask"] = wave_mask.long()
        try:
            out = self.backbone(norm_wave, **kwargs)
        except TypeError:
            kwargs.pop("attention_mask", None)
            out = self.backbone(norm_wave, **kwargs)
        states = self.per_layer_ln(collect_hidden_states(out))
        return states, self.downsample_mask(wave_mask, states.shape[2])


class SSLDetector(nn.Module):
    """SSL backbone followed by an FP32 backend (``mhfa_disp``, ``sls_aasist`` or ``nes2net_x``)."""

    def __init__(
        self,
        *,
        arch: str,
        backbone_name: str = "microsoft/wavlm-large",
        backbone: nn.Module | None = None,
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        dropout: float = 0.2,
        attn_impl: str = "sdpa",
    ) -> None:
        super().__init__()
        if arch not in SUPPORTED_ARCHS:
            raise ValueError(f"Unsupported arch {arch!r}; expected one of {SUPPORTED_ARCHS}")
        self.arch = arch
        self.backbone_name = resolve_backbone_name(backbone_name)
        self.mode = "lora"
        self.ssl = SSLBackboneAdapter(
            backbone_name, backbone=backbone, lora_r=lora_r, lora_alpha=lora_alpha,
            lora_dropout=lora_dropout, attn_impl=attn_impl,
        )
        h, n = self.ssl.hidden_size, self.ssl.num_states
        if arch == "mhfa_disp":
            self.head = MHFADispBackend(h, n, dropout=dropout)
        elif arch == "sls_aasist":
            self.head = SLSAASISTBackend(h, n, dropout=dropout)
        else:
            self.head = FixedNes2NetXBackend(h, n, dropout=dropout)

    def forward(self, wave: torch.Tensor, wave_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        states, frame_mask = self.ssl(wave, wave_mask)
        return self.head(states, frame_mask)


def build_detector(*, arch: str, backbone_name: str, lora_r: int = 16, backbone: nn.Module | None = None,
                   **kwargs: Any) -> SSLDetector:
    return SSLDetector(arch=arch, backbone_name=backbone_name, backbone=backbone, lora_r=lora_r, **kwargs)
