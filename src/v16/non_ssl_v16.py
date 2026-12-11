"""V16 mask-aware NonSSLCQTPhaseDetector wrapper (fixes frame mask propagation in pooling/MIL)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from src.v14.models.non_ssl_cqt_phase import NonSSLCQTPhaseDetector


class MaskedNonSSLCQTPhaseDetector(NonSSLCQTPhaseDetector):
    """Non-SSL 3ch (LogSpec + Delta + InstFreq/Phase) SE-Res2Net with valid-frame mask propagation."""

    def _downsample_mask(self, wave_mask: torch.Tensor | None, t_stft: int, t_out: int) -> torch.Tensor | None:
        if wave_mask is None:
            return None
        m = wave_mask.float().unsqueeze(1)
        m_stft = F.adaptive_avg_pool1d(m, t_stft) > 0.5
        m_out = F.adaptive_avg_pool1d(m_stft.float(), t_out).squeeze(1) > 0.5
        # Guard empty utterances so softmax never produces NaNs
        empty = ~m_out.any(dim=1)
        if empty.any():
            m_out = m_out.clone()
            m_out[empty, 0] = True
        return m_out

    def forward(
        self,
        wave: torch.Tensor,
        wave_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        tf = self._compute_tf_features(wave, wave_mask)  # [B, 3, 128, T_stft] FP32
        t_stft = tf.shape[-1]
        h = self.stem(tf)
        for stage in (self.stage1, self.stage2, self.stage3, self.stage4):
            if self.grad_ckpt and self.training and h.requires_grad:
                h = grad_checkpoint(stage, h, use_reentrant=False)
            else:
                h = stage(h)
        with torch.autocast("cuda", enabled=False):
            h = h.float()
            b, c, f_bins, t_frames = h.shape
            frame_mask = self._downsample_mask(wave_mask, t_stft, t_frames)

            # Attentive pooling along time PER frequency band, respecting valid frames
            ta_logits = self.time_attn(h).squeeze(1)  # [B, F, T']
            if frame_mask is not None:
                ta_logits = ta_logits.masked_fill(~frame_mask.unsqueeze(1), -1e9)
            ta = torch.softmax(ta_logits, dim=-1)
            t_mean = (h * ta.unsqueeze(1)).sum(dim=-1)
            t_second = (h.square() * ta.unsqueeze(1)).sum(dim=-1)
            t_std = (t_second - t_mean.square()).clamp_min(1e-5).sqrt()

            freq_seq = torch.cat((t_mean, t_std), dim=1).transpose(1, 2)  # [B, F, 2C]
            freq_feat = self.freq_proj(freq_seq)

            fa = torch.softmax(self.freq_attn(freq_feat).squeeze(-1), dim=-1)
            f_mean = (freq_feat * fa.unsqueeze(-1)).sum(dim=1)
            f_second = (freq_feat.square() * fa.unsqueeze(-1)).sum(dim=1)
            f_std = (f_second - f_mean.square()).clamp_min(1e-5).sqrt()

            band_map = self.freq_compress(freq_feat.transpose(1, 2)).reshape(b, -1)
            emb = self.out_proj(torch.cat((f_mean, f_std, band_map), dim=-1))
            logit = self.classifier(emb).squeeze(-1)

            t_feat = h.mean(dim=2).transpose(1, 2)
            frame_logits = self.frame_head(t_feat).squeeze(-1)
            tau = 0.5
            if frame_mask is None:
                mil_logit = tau * torch.logsumexp(frame_logits / tau, dim=-1) - tau * math.log(max(1, t_frames))
            else:
                scaled = (frame_logits / tau).masked_fill(~frame_mask, -1e4)
                denom = frame_mask.sum(dim=-1).clamp_min(1).float().log()
                mil_logit = tau * (torch.logsumexp(scaled, dim=-1) - denom)
                mil_logit = torch.where(wave_mask.any(dim=1), mil_logit, torch.zeros_like(mil_logit))

            return {
                "logit": logit,
                "mil_logit": mil_logit,
                "embedding": emb,
            }
