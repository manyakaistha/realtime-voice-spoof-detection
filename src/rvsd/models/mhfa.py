"""MHFA over per-layer-normalised SSL states, plus cross-layer dispersion and frame-level MIL (FP32)."""
from __future__ import annotations

import math

import torch
from torch import nn


def _masked_log_mean_exp(scores: torch.Tensor, mask: torch.Tensor | None, tau: float = 0.5) -> torch.Tensor:
    if mask is None:
        n = scores.shape[-1]
        return tau * torch.logsumexp(scores / tau, dim=-1) - tau * math.log(max(1, n))
    m = mask.bool()
    masked = scores.masked_fill(~m, -1e4)
    denom = m.sum(dim=-1).clamp_min(1).float().log()
    return tau * (torch.logsumexp(masked / tau, dim=-1) - denom)


class MHFADispBackend(nn.Module):
    """Multi-head factorized attention pooling, a cross-layer dispersion branch and a frame-level MIL logit."""

    def __init__(
        self,
        hidden_size: int,
        num_layers: int,
        *,
        compress_dim: int = 128,
        num_heads: int = 32,
        emb_dim: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if compress_dim % num_heads != 0:
            raise ValueError("compress_dim must be divisible by num_heads")
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.compress_dim = int(compress_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.compress_dim // self.num_heads

        # Softmax-normalised layer weights for keys and values over all L+1 normalised states
        self.layer_weights_k = nn.Parameter(torch.zeros(self.num_layers))
        self.layer_weights_v = nn.Parameter(torch.zeros(self.num_layers))
        self.key_proj = nn.Sequential(
            nn.Linear(self.hidden_size, self.compress_dim),
            nn.LayerNorm(self.compress_dim),
        )
        self.val_proj = nn.Sequential(
            nn.Linear(self.hidden_size, self.compress_dim),
            nn.LayerNorm(self.compress_dim),
        )

        # Cross-layer dispersion plus an upper-minus-lower layer residual; has its own LayerNorm, not shared with the keys
        self.disp_proj = nn.Sequential(
            nn.Linear(self.hidden_size * 2, self.compress_dim),
            nn.LayerNorm(self.compress_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.disp_attn = nn.Sequential(
            nn.Linear(self.compress_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        # Frame-level MIL head over the concatenated value and dispersion features
        self.frame_head = nn.Sequential(
            nn.Linear(self.compress_dim * 2, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # Pooled MHFA (2*compress_dim mean+std) + Dispersion (2*compress_dim mean+std) -> emb_dim
        pooled_dim = self.compress_dim * 4
        self.out_proj = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Linear(pooled_dim, emb_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(emb_dim, 1)

    def _masked_stats(
        self, feat: torch.Tensor, attn_weights: torch.Tensor, mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # feat: [B, T, C], attn_weights: [B, T] or [B, H, T]
        if attn_weights.ndim == 2:
            w = attn_weights.unsqueeze(1)  # [B, 1, T]
            mean = torch.bmm(w, feat).squeeze(1)
            second = torch.bmm(w, feat.square()).squeeze(1)
            std = (second - mean.square()).clamp_min(1e-5).sqrt()
            return mean, std
        # Multi-head: [B, H, T], feat: [B, T, H, Hd]
        b, _, h, hd = feat.shape
        w = attn_weights.transpose(1, 2).unsqueeze(-1)  # [B, T, H, 1]
        mean = (w * feat).sum(dim=1).reshape(b, h * hd)
        second = (w * feat.square()).sum(dim=1).reshape(b, h * hd)
        std = (second - mean.square()).clamp_min(1e-5).sqrt()
        return mean, std

    def forward(
        self,
        states: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.autocast("cuda", enabled=False):
            s = states.float()  # [B, L, T, D]
            b, n_l, t, _ = s.shape

            if frame_mask is not None:
                m = frame_mask if frame_mask.dtype == torch.bool else frame_mask.bool()
                frame_mask = None if bool(m.all()) else m

            wk = torch.softmax(self.layer_weights_k, dim=0)
            wv = torch.softmax(self.layer_weights_v, dim=0)
            hk = torch.einsum("l,bltd->btd", wk, s)  # [B, T, D]
            hv = torch.einsum("l,bltd->btd", wv, s)  # [B, T, D]

            k = self.key_proj(hk).view(b, t, self.num_heads, self.head_dim)
            v = self.val_proj(hv).view(b, t, self.num_heads, self.head_dim)

            # Factorized head attention weights across time
            attn_logits = k.mean(dim=-1).transpose(1, 2)  # [B, H, T]
            if frame_mask is not None:
                attn_logits = attn_logits.masked_fill(~frame_mask.unsqueeze(1), -1e9)
            attn = torch.softmax(attn_logits, dim=-1)
            mhfa_mean, mhfa_std = self._masked_stats(v, attn, frame_mask)

            # Dispersion across all normalized layers + upper-minus-lower edge residual
            layer_mean = s.mean(dim=1, keepdim=True)
            layer_std = (s - layer_mean).square().mean(dim=1).sqrt()  # [B, T, D]
            low_end = min(5, max(2, n_l // 3))
            high_start = max(1, n_l - min(4, max(1, n_l // 3)))
            edge = s[:, high_start:].mean(dim=1) - s[:, 1:low_end].mean(dim=1)
            disp_feat = self.disp_proj(torch.cat((layer_std, edge), dim=-1))  # [B, T, C]

            d_logits = self.disp_attn(disp_feat).squeeze(-1)  # [B, T]
            if frame_mask is not None:
                d_logits = d_logits.masked_fill(~frame_mask, -1e9)
            d_attn = torch.softmax(d_logits, dim=-1)
            disp_mean, disp_std = self._masked_stats(disp_feat, d_attn, frame_mask)

            v_flat = v.reshape(b, t, self.compress_dim)
            frame_logits = self.frame_head(torch.cat((v_flat, disp_feat), dim=-1)).squeeze(-1)
            mil_logit = _masked_log_mean_exp(frame_logits, frame_mask, tau=0.5)

            emb = self.out_proj(torch.cat((mhfa_mean, mhfa_std, disp_mean, disp_std), dim=-1))
            logit = self.classifier(emb).squeeze(-1)
            return {
                "logit": logit,
                "mil_logit": mil_logit,
                "embedding": emb,
                "layer_weights_k": wk,
                "layer_weights_v": wv,
            }
