"""Fixed Nes2Net-X backend: multi-scale Res2Net-X with mask-aware ASP and Frame-MIL.

Scale 0 is never dropped, channel mixing happens before the scale split, every normalisation is
GroupNorm (no BatchNorm), scales carry multi-scale dilations, and the whole path runs in FP32.
"""
from __future__ import annotations

import math

import torch
from torch import nn

_BASE_DILATIONS = (1, 2, 4, 1, 2, 4, 8)


def _masked_log_mean_exp(scores: torch.Tensor, mask: torch.Tensor | None, tau: float = 0.5) -> torch.Tensor:
    if mask is None:
        n = scores.shape[-1]
        return tau * torch.logsumexp(scores / tau, dim=-1) - tau * math.log(max(1, n))
    m = mask.bool()
    masked = scores.masked_fill(~m, -1e4)
    denom = m.sum(dim=-1).clamp_min(1).to(scores.dtype).log()
    return tau * (torch.logsumexp(masked / tau, dim=-1) - denom)


def _zero_masked(x: torch.Tensor, frame_mask: torch.Tensor | None) -> torch.Tensor:
    if frame_mask is None:
        return x
    return x * frame_mask.to(x.dtype).unsqueeze(1)


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation over channels with a mask-aware global average pool."""

    def __init__(self, channels: int, ratio: int = 8) -> None:
        super().__init__()
        hidden = max(8, channels // ratio)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.SiLU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        if frame_mask is None:
            pooled = x.mean(dim=-1)
        else:
            m = frame_mask.to(x.dtype)
            denom = m.sum(dim=-1).clamp_min(1.0).unsqueeze(-1)
            pooled = (x * m.unsqueeze(1)).sum(dim=-1) / denom
        return x * self.fc(pooled).unsqueeze(-1)


class NestedRes2Block(nn.Module):
    """Nested Res2Net-X bottleneck: scale 0 is preserved and scales accumulate."""

    def __init__(
        self,
        channels: int,
        scales: int = 8,
        dilations: tuple[int, ...] | list[int] | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if channels % scales:
            raise ValueError(f"channels={channels} must be divisible by scales={scales}")
        width = channels // scales
        if width % 4:
            raise ValueError(f"scale width={width} must be divisible by 4 for GroupNorm(4)")
        if dilations is None:
            dilations = [_BASE_DILATIONS[i % len(_BASE_DILATIONS)] for i in range(scales - 1)]
        if len(dilations) != scales - 1:
            raise ValueError(f"expected {scales - 1} dilations, got {len(dilations)}")

        self.scales = int(scales)
        self.width = int(width)
        self.branches = nn.ModuleList()
        for dilation in dilations:
            self.branches.append(
                nn.Sequential(
                    nn.Conv1d(width, width, kernel_size=3, dilation=dilation, padding=dilation,
                              groups=width, bias=False),
                    nn.Conv1d(width, width, kernel_size=1, bias=False),
                    nn.GroupNorm(4, width),
                    nn.SiLU(),
                )
            )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.out_conv = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(16, channels)
        self.act = nn.SiLU()
        self.se = SEBlock1D(channels)

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        residual = x
        chunks = list(x.split(self.width, dim=1))
        count = len(chunks)

        running = chunks[0]
        outputs = [running]
        for i, branch in enumerate(self.branches):
            if i + 1 >= count:
                break
            z = chunks[i + 1] + running
            running = branch(z)
            outputs.append(running)

        out = torch.cat(outputs, dim=1)
        out = self.act(self.norm(self.out_conv(out)))
        out = self.se(out, frame_mask)
        out = self.dropout(out) + residual
        return _zero_masked(out, frame_mask)


class FixedNes2NetXBackend(nn.Module):
    """FP32 fixed Nes2Net-X backend over per-layer normalized SSL states."""

    def __init__(
        self,
        hidden_size: int,
        num_layers: int,
        channels: int = 256,
        scales: int = 8,
        emb_dim: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if channels % scales:
            raise ValueError(f"channels={channels} must be divisible by scales={scales}")
        if (channels // scales) % 4:
            raise ValueError("per-scale width must be divisible by 4")
        if channels % 16:
            raise ValueError("channels must be divisible by 16 for GroupNorm(16)")
        if scales < 2:
            raise ValueError("scales must be >= 2")

        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.channels = int(channels)
        self.scales = int(scales)
        self.emb_dim = int(emb_dim)

        self.layer_logits = nn.Parameter(torch.zeros(self.num_layers))

        self.pre_mix = nn.Sequential(
            nn.Conv1d(self.hidden_size, self.channels, kernel_size=1, bias=False),
            nn.GroupNorm(16, self.channels),
            nn.SiLU(),
        )

        dilations = [_BASE_DILATIONS[i % len(_BASE_DILATIONS)] for i in range(self.scales - 1)]
        self.blocks = nn.ModuleList(
            [NestedRes2Block(self.channels, self.scales, dilations) for _ in range(2)]
        )

        self.attn = nn.Sequential(
            nn.Conv1d(self.channels, 64, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(64, 1, kernel_size=1),
        )
        self.asp_proj = nn.Sequential(
            nn.LayerNorm(2 * self.channels),
            nn.Linear(2 * self.channels, self.emb_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(self.emb_dim, 1)
        self.mil_head = nn.Conv1d(self.channels, 1, kernel_size=1)

        self._assert_no_batchnorm()

    def _assert_no_batchnorm(self) -> None:
        batchnorm_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)
        for module in self.modules():
            if isinstance(module, batchnorm_types):
                raise AssertionError(f"BatchNorm is forbidden in FixedNes2NetXBackend: {module}")

    def forward(
        self,
        states: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.autocast("cuda", enabled=False):
            s = states.float()
            if s.dim() != 4:
                raise ValueError(f"states must be [B, L, T, D], got {tuple(s.shape)}")
            b, n_l, t, d = s.shape
            if n_l != self.num_layers or d != self.hidden_size:
                raise ValueError(
                    f"states shape {tuple(s.shape)} incompatible with "
                    f"num_layers={self.num_layers}, hidden_size={self.hidden_size}"
                )
            if frame_mask is not None:
                m = frame_mask if frame_mask.dtype == torch.bool else frame_mask.bool()
                frame_mask = None if bool(m.all()) else m

            w = torch.softmax(self.layer_logits, dim=0)
            h = torch.einsum("l,bltd->btd", w, s)

            feat = self.pre_mix(h.transpose(1, 2))
            feat = _zero_masked(feat, frame_mask)

            for block in self.blocks:
                feat = block(feat, frame_mask)

            attn_logits = self.attn(feat).squeeze(1)
            if frame_mask is not None:
                attn_logits = attn_logits.masked_fill(~frame_mask, -1e9)
            attn = torch.softmax(attn_logits, dim=-1)

            feat_t = feat.transpose(1, 2)
            w_attn = attn.unsqueeze(1)
            mean = torch.bmm(w_attn, feat_t).squeeze(1)
            second = torch.bmm(w_attn, feat_t.square()).squeeze(1)
            std = (second - mean.square()).clamp_min(1e-5).sqrt()
            pooled = torch.cat((mean, std), dim=-1)

            embedding = self.asp_proj(pooled)
            logit = self.classifier(embedding).squeeze(-1)

            frame_scores = self.mil_head(feat).squeeze(1)
            mil_logit = _masked_log_mean_exp(frame_scores, frame_mask, tau=0.5)

            return {
                "logit": logit,
                "mil_logit": mil_logit,
                "embedding": embedding,
                "layer_weights": w,
            }
