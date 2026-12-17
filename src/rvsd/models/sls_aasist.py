"""Sensitive SSL layer fusion (SLS) and a compact, normalisation-safe AASIST head."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _groups(channels: int) -> int:
    return next(g for g in (8, 4, 2, 1) if channels % g == 0)


class _ResidualStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(_groups(out_channels), out_channels),
        )
        self.skip = nn.Conv2d(in_channels, out_channels, 1, stride=2)

    def forward(self, x):
        return F.silu(self.body(x) + self.skip(x))


class _HeterogeneousAttention(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        heads = next(h for h in (4, 2, 1) if dim % h == 0)
        self.attentions = nn.ModuleList(
            nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
            for _ in range(5)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(5))
        self.dropout = nn.Dropout(dropout)

    def forward(self, spectral, temporal, master, temporal_valid=None):
        if temporal_valid is None:
            s = self.norms[0](spectral + self.dropout(self.attentions[0](
                spectral, spectral, spectral, need_weights=False)[0]))
            t = self.norms[1](temporal + self.dropout(self.attentions[1](
                temporal, temporal, temporal, need_weights=False)[0]))
            s_cross = self.attentions[2](s, t, t, need_weights=False)[0]
            t_cross = self.attentions[3](t, s, s, need_weights=False)[0]
            spectral = self.norms[2](s + self.dropout(s_cross))
            temporal = self.norms[3](t + self.dropout(t_cross))
            nodes = torch.cat((spectral, temporal), dim=1)
            master = self.norms[4](master + self.dropout(self.attentions[4](
                master, nodes, nodes, need_weights=False)[0]))
            return spectral, temporal, master

        # A dummy valid zero node prevents all-masked softmax NaNs for empty audio.
        safe_valid = temporal_valid.clone()
        safe_valid[:, 0] |= ~safe_valid.any(dim=1)
        temporal_padding = ~safe_valid
        s = self.norms[0](spectral + self.dropout(self.attentions[0](
            spectral, spectral, spectral, need_weights=False)[0]))
        t = self.norms[1](temporal + self.dropout(self.attentions[1](
            temporal, temporal, temporal, key_padding_mask=temporal_padding,
            need_weights=False)[0]))
        s_cross = self.attentions[2](s, t, t, key_padding_mask=temporal_padding,
                                     need_weights=False)[0]
        t_cross = self.attentions[3](t, s, s, need_weights=False)[0]
        spectral = self.norms[2](s + self.dropout(s_cross))
        temporal = self.norms[3](t + self.dropout(t_cross))
        temporal = temporal.masked_fill(~temporal_valid.unsqueeze(-1), 0)
        nodes = torch.cat((spectral, temporal), dim=1)
        padding = torch.cat((torch.zeros(spectral.shape[:2], dtype=torch.bool,
                                         device=spectral.device), ~temporal_valid), dim=1)
        master = self.norms[4](master + self.dropout(self.attentions[4](
            master, nodes, nodes, key_padding_mask=padding, need_weights=False)[0]))
        return spectral, temporal, master


class SLSAASISTBackend(nn.Module):
    """Fuse [batch, layer, time, channel] SSL states and classify speech."""

    def __init__(self, hidden_size: int, num_layers: int, proj_dim: int = 128,
                 gat_dim: int = 64, emb_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        if min(hidden_size, num_layers, proj_dim, gat_dim, emb_dim) < 1:
            raise ValueError("All dimensions must be positive")
        self.hidden_size, self.num_layers = hidden_size, num_layers
        self.gate_net = nn.Sequential(nn.Linear(hidden_size, max(1, hidden_size // 4)),
                                      nn.GELU(), nn.Linear(max(1, hidden_size // 4), 1))
        self.projection = nn.Sequential(nn.Linear(hidden_size, proj_dim),
                                        nn.LayerNorm(proj_dim), nn.GELU())
        self.stages = nn.ModuleList((_ResidualStage(1, max(8, gat_dim // 2)),
                                     _ResidualStage(max(8, gat_dim // 2), gat_dim)))
        self.graph_layers = nn.ModuleList(
            _HeterogeneousAttention(gat_dim, dropout) for _ in range(2))
        self.master_node = nn.Parameter(torch.randn(1, 1, gat_dim) * 0.02)
        self.readout = nn.Sequential(nn.Linear(5 * gat_dim, 2 * emb_dim),
                                     nn.LayerNorm(2 * emb_dim), nn.GELU(),
                                     nn.Dropout(dropout), nn.Linear(2 * emb_dim, emb_dim))
        self.classifier = nn.Linear(emb_dim, 1)
        self.frame_classifier = nn.Linear(proj_dim, 1)

    def forward(self, states: torch.Tensor,
                frame_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        with torch.autocast("cuda", enabled=False):
            states = states.float()
            if states.ndim != 4 or states.shape[1] != self.num_layers or states.shape[3] != self.hidden_size:
                raise ValueError("states must have shape [B, num_layers, T, hidden_size]")
            batch, _, time, _ = states.shape
            if time == 0:
                raise ValueError("states must contain at least one frame")
            if frame_mask is None:
                valid = None
            else:
                if frame_mask.shape != (batch, time):
                    raise ValueError("frame_mask must have shape [B, T]")
                m = frame_mask.to(device=states.device, dtype=torch.bool)
                valid = None if bool(m.all()) else m

            if valid is None:
                summary = states.mean(dim=2)
                gates = torch.sigmoid(self.gate_net(summary))
                gates = gates / gates.sum(dim=1, keepdim=True).clamp_min(1e-6)
                projected = self.projection(torch.einsum("bl,bltd->btd", gates.squeeze(-1), states))
                frame_logits = self.frame_classifier(projected).squeeze(-1)
                mil_logit = 0.5 * (torch.logsumexp(frame_logits / 0.5, dim=1) - math.log(time))

                x = projected.transpose(1, 2).unsqueeze(1)
                for stage in self.stages:
                    x = stage(x)
                size = (min(16, x.shape[2]), min(32, x.shape[3]))
                x = F.adaptive_avg_pool2d(x, size)
                spectral = x.mean(dim=3).transpose(1, 2)
                temporal = x.mean(dim=2).transpose(1, 2)
                master = self.master_node.expand(batch, -1, -1)
                for graph in self.graph_layers:
                    spectral, temporal, master = graph(spectral, temporal, master, None)
                temporal_mean = temporal.mean(dim=1)
                temporal_max = temporal.amax(dim=1)
            else:
                states = states.masked_fill(~valid[:, None, :, None], 0)
                summary = states.sum(dim=2) / valid.sum(dim=1).clamp_min(1)[:, None, None]
                gates = torch.sigmoid(self.gate_net(summary))
                gates = gates / gates.sum(dim=1, keepdim=True).clamp_min(1e-6)
                projected = self.projection(torch.einsum("bl,bltd->btd", gates.squeeze(-1), states))
                projected = projected.masked_fill(~valid.unsqueeze(-1), 0)

                frame_logits = self.frame_classifier(projected).squeeze(-1)
                # Empty utterances have a neutral MIL logit and zero MIL gradient.
                nonempty = valid.any(dim=1)
                safe_valid = valid.clone()
                safe_valid[:, 0] |= ~nonempty
                scaled = (frame_logits / 0.5).masked_fill(~safe_valid, -torch.inf)
                mil_logit = 0.5 * (torch.logsumexp(scaled, dim=1)
                                   - valid.sum(dim=1).clamp_min(1).float().log())
                mil_logit = torch.where(nonempty, mil_logit, torch.zeros_like(mil_logit))

                x = projected.transpose(1, 2).unsqueeze(1)
                temporal_valid = valid
                for stage in self.stages:
                    x = stage(x)
                    temporal_valid = F.max_pool1d(temporal_valid.float().unsqueeze(1),
                                                  3, stride=2, padding=1).squeeze(1).bool()
                    x = x.masked_fill(~temporal_valid[:, None, None, :], 0)
                size = (min(16, x.shape[2]), min(32, x.shape[3]))
                x = F.adaptive_avg_pool2d(x, size)
                temporal_valid = F.adaptive_max_pool1d(
                    temporal_valid.float().unsqueeze(1), size[1]).squeeze(1).bool()
                spectral = (x.sum(dim=3) / temporal_valid.sum(dim=1).clamp_min(1)[:, None, None]).transpose(1, 2)
                temporal = x.mean(dim=2).transpose(1, 2)
                master = self.master_node.expand(batch, -1, -1)
                for graph in self.graph_layers:
                    spectral, temporal, master = graph(spectral, temporal, master, temporal_valid)
                temporal_mean = temporal.sum(dim=1) / temporal_valid.sum(dim=1).clamp_min(1)[:, None]
                temporal_max = temporal.masked_fill(~temporal_valid.unsqueeze(-1), -torch.inf).amax(dim=1)
                temporal_max = torch.where(temporal_valid.any(dim=1)[:, None], temporal_max,
                                           torch.zeros_like(temporal_max))

            embedding = self.readout(torch.cat((master.squeeze(1), spectral.mean(dim=1),
                                                spectral.amax(dim=1), temporal_mean,
                                                temporal_max), dim=-1))
            return {"logit": self.classifier(embedding).squeeze(-1),
                    "mil_logit": mil_logit, "embedding": embedding,
                    "layer_weights": gates.mean(dim=(0, 2))}
