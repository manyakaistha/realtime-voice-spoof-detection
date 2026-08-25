import os
import math
import numpy as np
import pandas as pd
import soundfile as sf

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.functional as aF
from torch.utils.data import Dataset, DataLoader

from transformers import WavLMModel
from peft import LoraConfig, get_peft_model
from sklearn.metrics import roc_curve


import wandb
WANDB_PROJECT = "telephony-deepfake-detector"
WANDB_RUN_NAME = "wavlm-lfcc-fp16-32k-telephoney-v2"

# wandb.login(key=WB_KEY)

DATASET_DIR = "/kaggle/input/datasets/<ACCOUNT_SLUG>/telephony-voice-clone-dataset/baked_telephony_dataset"
OUTPUT_CHECKPOINT = "best_telephony_detector_v2.pth"
NUM_EPOCHS = 16
ACTIVE_EPOCHS = list(range(1, 17))
BATCH_SIZE = 32
NUM_WORKERS = 4
USE_AMP = True
EPOCH_FRACTION = 1.0
VAL_FRACTION = 1.0

# V2 Architecture Hyperparameters
WAVLM_PRETRAINED = "microsoft/wavlm-base-plus"
LORA_R = 8
LORA_ALPHA = 16
LORA_TARGET_MODULES = ["q_proj", "v_proj"]
LORA_LAYERS = [6, 7, 8, 9, 10, 11]

CROSS_ATTN_HEADS = 8
GAT_HIDDEN = 128
EMBEDDING_DIM = 160
OC_ALPHA = 20.0


# ============================================================================
# 1. CONSTRAINED LFCC FRONT-END (Spectral Branch)
# ============================================================================
class LFCCFrontEnd(nn.Module):
    """
    Extracts 0-4 kHz spectral features via LFCC (Static + Delta + Delta-Delta)
    and downsamples the temporal dimension from 400 to 200 frames.

    NOTE: The input audio is already telephony-filtered (300-3400 Hz bandpass +
    µ-law) by the data baking pipeline (parallel_data_generator.py), so we
    skip the redundant bandpass here and go straight to LFCC extraction.
    """
    def __init__(self, sample_rate=16000, n_filter=60, n_lfcc=20, f_min=300.0, f_max=4000.0):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_lfcc = n_lfcc

        # Spectrogram parameters MUST go inside speckwargs
        self.lfcc_transform = torchaudio.transforms.LFCC(
            sample_rate=sample_rate,
            n_lfcc=n_lfcc,
            n_filter=n_filter,
            f_min=f_min,
            f_max=f_max,
            dct_type=2,
            norm='ortho',
            log_lf=True,
            speckwargs={
                "n_fft": 512,
                "win_length": 320,
                "hop_length": 160,
                "center": True
            }
        )

        # 1D Convolution Downsampler: stride=2 halves time frames (400 -> 200)
        # Using GroupNorm to avoid BatchNorm1d crash on batch_size=1
        self.downsampler = nn.Sequential(
            nn.Conv1d(in_channels=60, out_channels=64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=64),
            nn.GELU()
        )

    def forward(self, x):
        # Data is pre-filtered by the baking pipeline — go straight to LFCC.
        # 1. Extract Static LFCC: [Batch, 20, Frames]
        static = self.lfcc_transform(x)

        # 2. Compute Delta and Delta-Delta coefficients
        delta = aF.compute_deltas(static)
        delta_delta = aF.compute_deltas(delta)

        # 3. Concatenate: [Batch, 60, Frames]
        lfcc_feat = torch.cat([static, delta, delta_delta], dim=1)

        # Ensure exact frame length of 400 for 4 seconds
        if lfcc_feat.shape[-1] > 400:
            lfcc_feat = lfcc_feat[:, :, :400]
        elif lfcc_feat.shape[-1] < 400:
            lfcc_feat = F.pad(lfcc_feat, (0, 400 - lfcc_feat.shape[-1]))

        # 4. Downsample: [Batch, 60, 400] -> [Batch, 64, 200]
        aligned_lfcc = self.downsampler(lfcc_feat)

        # Transpose to [Batch, 200, 64] for attention fusion
        return aligned_lfcc.transpose(1, 2)


# ============================================================================
# 2. TELEPHONY-ADAPTED WavLM FRONT-END (Graph Anchor Fix)
# ============================================================================
class WavLMFrontEnd(nn.Module):
    def __init__(self, pretrained_model_name=WAVLM_PRETRAINED, use_lora=True):
        super().__init__()
        self.wavlm = WavLMModel.from_pretrained(pretrained_model_name)

        self.wavlm.freeze_feature_encoder()
        for param in self.wavlm.parameters():
            param.requires_grad = False

        if use_lora:
            lora_config = LoraConfig(
                r=LORA_R, lora_alpha=LORA_ALPHA, target_modules=LORA_TARGET_MODULES,
                layers_to_transform=LORA_LAYERS, lora_dropout=0.1, bias="none"
            )
            self.wavlm = get_peft_model(self.wavlm, lora_config)

        self.layer_weights = nn.Parameter(torch.ones(13) / 13)

        self.compressor = nn.Sequential(
            nn.Linear(768, 128),
            nn.LayerNorm(128),
            nn.GELU()
        )

    def forward(self, x):
        if self.training and not x.requires_grad:
            x = x.requires_grad_(True)
            
        outputs = self.wavlm(x, output_hidden_states=True)
        hidden_states = outputs.hidden_states

        norm_weights = F.softmax(self.layer_weights, dim=0)

        weighted_representation = 0
        for state, weight in zip(hidden_states, norm_weights):
            weighted_representation = weighted_representation + (state * weight)

        if weighted_representation.shape[1] != 200:
            weighted_representation = weighted_representation.transpose(1, 2)
            weighted_representation = F.interpolate(
                weighted_representation, size=200, mode='linear', align_corners=False
            ).transpose(1, 2)

        compressed_wavlm = self.compressor(weighted_representation)
        return compressed_wavlm

# ============================================================================
# 3. BIDIRECTIONAL CROSS-ATTENTION FUSION (8-heads)
#    V2 upgrade: information flows BOTH directions (WavLM↔LFCC) instead of
#    only LFCC→WavLM. This lets the LFCC representation also ask "which
#    high-level acoustic representations are relevant to this spectral region?"
# ============================================================================

class BidirectionalCrossAttentionFusion(nn.Module):
    """
    Bidirectional Multi-Head Cross-Attention with Pre-Norm residual connections.

    Direction 1 (LFCC → WavLM):  WavLM queries LFCC for spectral evidence
    Direction 2 (WavLM → LFCC):  LFCC queries WavLM for acoustic context

    Outputs both enriched representations separately (for node construction)
    AND the concatenated 192-D fused representation.
    """
    def __init__(self, wavlm_dim=128, lfcc_dim=64, num_heads=CROSS_ATTN_HEADS):
        super().__init__()
        self.wavlm_dim = wavlm_dim
        self.lfcc_dim = lfcc_dim

        # --- Direction 1: WavLM ← LFCC (WavLM queries LFCC) ---
        # Project LFCC (64-D) up to WavLM space (128-D) for K/V
        self.w2l_k_proj = nn.Linear(lfcc_dim, wavlm_dim)
        self.w2l_v_proj = nn.Linear(lfcc_dim, wavlm_dim)
        self.w2l_attn = nn.MultiheadAttention(
            embed_dim=wavlm_dim, num_heads=num_heads, batch_first=True
        )

        # --- Direction 2: LFCC ← WavLM (LFCC queries WavLM) ---
        # Project WavLM (128-D) down to LFCC space (64-D) for K/V
        self.l2w_k_proj = nn.Linear(wavlm_dim, lfcc_dim)
        self.l2w_v_proj = nn.Linear(wavlm_dim, lfcc_dim)
        self.l2w_attn = nn.MultiheadAttention(
            embed_dim=lfcc_dim, num_heads=4, batch_first=True  # 64/4 = 16 per head
        )

        # Pre-norm layers
        self.ln_wavlm = nn.LayerNorm(wavlm_dim)
        self.ln_lfcc = nn.LayerNorm(lfcc_dim)

    def forward(self, wavlm_tensor, lfcc_tensor):
        """
        Args:
            wavlm_tensor: [B, T, 128]
            lfcc_tensor:  [B, T, 64]
        Returns:
            wavlm_enriched: [B, T, 128]  (WavLM + LFCC cross-attn)
            lfcc_enriched:  [B, T, 64]   (LFCC + WavLM cross-attn)
            fused:          [B, T, 192]  (concat of both)
        """
        # Pre-normalize
        wavlm_normed = self.ln_wavlm(wavlm_tensor)
        lfcc_normed = self.ln_lfcc(lfcc_tensor)

        # Direction 1: WavLM queries LFCC
        k1 = self.w2l_k_proj(lfcc_normed)
        v1 = self.w2l_v_proj(lfcc_normed)
        attn_out_w, _ = self.w2l_attn(query=wavlm_normed, key=k1, value=v1)
        wavlm_enriched = wavlm_tensor + attn_out_w  # Pre-norm residual

        # Direction 2: LFCC queries WavLM
        k2 = self.l2w_k_proj(wavlm_normed)
        v2 = self.l2w_v_proj(wavlm_normed)
        attn_out_l, _ = self.l2w_attn(query=lfcc_normed, key=k2, value=v2)
        lfcc_enriched = lfcc_tensor + attn_out_l  # Pre-norm residual

        # Fused representation for temporal node construction
        fused = torch.cat([wavlm_enriched, lfcc_enriched], dim=-1)  # [B, T, 192]

        return wavlm_enriched, lfcc_enriched, fused


# ============================================================================
# 4. HETEROGENEOUS AASIST-STYLE GRAPH BACKEND (V2)
#    Replaces the generic 2-layer GAT with:
#    - Temporal + Spectral node construction
#    - Heterogeneous graph attention (T↔T, S↔S, T↔S, S↔T)
#    - Learnable master node
#    - Top-K competitive graph pooling
#    - Extended readout (T-max + T-mean + S-max + S-mean + Master)
# ============================================================================

class GraphPool(nn.Module):
    """Top-K attention-based graph pooling (from official AASIST).

    A learned projection scores each node, sigmoid activates, then the top-K
    highest-scoring nodes are retained (weighted by their attention scores).
    This allows the model to focus on the most suspicious regions.
    """
    def __init__(self, k: float, in_dim: int, dropout: float = 0.3):
        super().__init__()
        self.k = k
        self.sigmoid = nn.Sigmoid()
        self.proj = nn.Linear(in_dim, 1)
        self.drop = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

    def forward(self, h):
        """
        Args:
            h: [B, N, D] — graph nodes
        Returns:
            h_pooled: [B, N', D] where N' = max(int(N * k), 1)
        """
        Z = self.drop(h)
        weights = self.proj(Z)          # [B, N, 1]
        scores = self.sigmoid(weights)  # [B, N, 1]

        _, n_nodes, n_feat = h.size()
        n_keep = max(int(n_nodes * self.k), 1)

        _, idx = torch.topk(scores, n_keep, dim=1)  # [B, N', 1]
        idx = idx.expand(-1, -1, n_feat)             # [B, N', D]

        h = h * scores                               # weight nodes by importance
        h = torch.gather(h, 1, idx)                  # select top-K

        return h


class EfficientGATLayer(nn.Module):
    """Efficient Graph Attention Layer using split-linear attention.

    Uses the additive formulation: e_ij = LeakyReLU(a_left^T @ Wh_i + a_right^T @ Wh_j)
    Memory: O(N×D + N²) instead of AASIST's O(N²×D).
    """
    def __init__(self, in_dim, out_dim, dropout=0.2):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.attn_left = nn.Linear(out_dim, 1, bias=False)
        self.attn_right = nn.Linear(out_dim, 1, bias=False)
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.input_drop = nn.Dropout(p=dropout)

    def forward(self, h):
        """h: [B, N, in_dim] → [B, N, out_dim]"""
        h = self.input_drop(h)
        wh = self.linear(h)

        e_left = self.attn_left(wh)    # [B, N, 1]
        e_right = self.attn_right(wh)  # [B, N, 1]

        # Broadcasting: (B, N, 1) + (B, 1, N) → (B, N, N)
        attn_weights = self.leaky_relu(e_left + e_right.transpose(1, 2))
        attn_weights = F.softmax(attn_weights, dim=-1)

        out = torch.bmm(attn_weights, wh)
        return F.elu(out + wh)  # Residual


class HeterogeneousGraphAttentionLayer(nn.Module):
    """Heterogeneous Graph Attention Layer for temporal-spectral interaction.

    Maintains separate attention parameterizations for four interaction patterns:
      - T→T (intra-temporal)
      - S→S (intra-spectral)
      - T→S (temporal attending to spectral)
      - S→T (spectral attending to temporal)

    Also updates a learnable master node via attention over all nodes.

    Uses efficient split-linear attention instead of AASIST's O(N²×D) pairwise
    multiplication, with LayerNorm instead of BatchNorm for batch_size=1 safety.
    """
    def __init__(self, in_dim, out_dim, dropout=0.2):
        super().__init__()

        # Type-specific input projections
        self.proj_type_t = nn.Linear(in_dim, in_dim)
        self.proj_type_s = nn.Linear(in_dim, in_dim)

        # Four sets of attention parameters for heterogeneous interactions
        # T→T attention
        self.attn_tt_left = nn.Linear(out_dim, 1, bias=False)
        self.attn_tt_right = nn.Linear(out_dim, 1, bias=False)
        # S→S attention
        self.attn_ss_left = nn.Linear(out_dim, 1, bias=False)
        self.attn_ss_right = nn.Linear(out_dim, 1, bias=False)
        # T→S and S→T cross-domain attention (shared params for cross-domain)
        self.attn_cross_left = nn.Linear(out_dim, 1, bias=False)
        self.attn_cross_right = nn.Linear(out_dim, 1, bias=False)

        # Node projection (with and without attention, like AASIST)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)

        # Master node projection
        self.master_attn_proj = nn.Linear(in_dim, out_dim)
        self.master_attn_weight = nn.Parameter(torch.empty(out_dim, 1))
        nn.init.xavier_normal_(self.master_attn_weight)
        self.proj_master_with_att = nn.Linear(in_dim, out_dim)
        self.proj_master_without_att = nn.Linear(in_dim, out_dim)

        # LayerNorm instead of BatchNorm (batch_size=1 safe)
        self.norm = nn.LayerNorm(out_dim)

        self.input_drop = nn.Dropout(p=dropout)
        self.act = nn.GELU()
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, t_nodes, s_nodes, master):
        """
        Args:
            t_nodes: [B, Nt, D] — temporal nodes
            s_nodes: [B, Ns, D] — spectral nodes
            master:  [B, 1, D]  — master node
        Returns:
            t_out: [B, Nt, D_out], s_out: [B, Ns, D_out], master_out: [B, 1, D_out]
        """
        Nt = t_nodes.size(1)
        Ns = s_nodes.size(1)

        # Type-specific projections
        t = self.proj_type_t(t_nodes)
        s = self.proj_type_s(s_nodes)

        # Concatenate all nodes for joint processing
        x = torch.cat([t, s], dim=1)  # [B, Nt+Ns, D]
        x = self.input_drop(x)

        # --- Compute heterogeneous attention scores ---
        # Full (Nt+Ns) × (Nt+Ns) attention matrix with different parameters
        # for each quadrant, using efficient split-linear formulation.

        # T→T block: top-left quadrant [Nt × Nt]
        t_part = x[:, :Nt, :]
        s_part = x[:, Nt:, :]

        tt_left = self.attn_tt_left(t_part)    # [B, Nt, 1]
        tt_right = self.attn_tt_right(t_part)  # [B, Nt, 1]
        att_tt = self.leaky_relu(tt_left + tt_right.transpose(1, 2))  # [B, Nt, Nt]

        # S→S block: bottom-right quadrant [Ns × Ns]
        ss_left = self.attn_ss_left(s_part)
        ss_right = self.attn_ss_right(s_part)
        att_ss = self.leaky_relu(ss_left + ss_right.transpose(1, 2))  # [B, Ns, Ns]

        # T→S block: top-right quadrant [Nt × Ns] — temporal nodes attend to spectral
        ts_left = self.attn_cross_left(t_part)   # [B, Nt, 1]
        ts_right = self.attn_cross_right(s_part)  # [B, Ns, 1]
        att_ts = self.leaky_relu(ts_left + ts_right.transpose(1, 2))  # [B, Nt, Ns]

        # S→T block: bottom-left quadrant [Ns × Nt] — spectral nodes attend to temporal
        st_left = self.attn_cross_left(s_part)    # [B, Ns, 1]
        st_right = self.attn_cross_right(t_part)   # [B, Nt, 1]
        att_st = self.leaky_relu(st_left + st_right.transpose(1, 2))  # [B, Ns, Nt]

        # Assemble full heterogeneous attention matrix [B, Nt+Ns, Nt+Ns]
        att_top = torch.cat([att_tt, att_ts], dim=2)    # [B, Nt, Nt+Ns]
        att_bot = torch.cat([att_st, att_ss], dim=2)    # [B, Ns, Nt+Ns]
        att_full = torch.cat([att_top, att_bot], dim=1)  # [B, Nt+Ns, Nt+Ns]
        att_full = F.softmax(att_full, dim=-1)

        # Apply attention + residual projection
        x_att = torch.bmm(att_full, x)
        x_att = self.proj_with_att(x_att)
        x_res = self.proj_without_att(x)
        x_out = x_att + x_res

        # LayerNorm + activation
        x_out = self.norm(x_out)
        x_out = self.act(x_out)

        # --- Update master node ---
        # Master attends to all nodes via element-wise product attention (like AASIST)
        master_expanded = master.expand_as(x)  # [B, Nt+Ns, D]
        master_att = x * master_expanded  # element-wise product
        master_att = torch.tanh(self.master_attn_proj(master_att))  # [B, Nt+Ns, D_out]
        master_att = torch.matmul(master_att, self.master_attn_weight)  # [B, Nt+Ns, 1]
        master_att = F.softmax(master_att, dim=1)  # normalize across nodes

        master_with_att = self.proj_master_with_att(
            torch.matmul(master_att.transpose(1, 2), x)  # [B, 1, D]
        )  # [B, 1, D_out]
        master_without_att = self.proj_master_without_att(master)  # [B, 1, D_out]
        master_out = master_with_att + master_without_att

        # Split back into temporal and spectral
        t_out = x_out[:, :Nt, :]
        s_out = x_out[:, Nt:, :]

        return t_out, s_out, master_out


class AASISTBackendV2(nn.Module):
    """AASIST-style heterogeneous graph backend with temporal/spectral streams.

    Architecture:
        Temporal nodes (T×128) + Spectral nodes (S×128)
            ↓
        H-GAT Block 1 + Master node
            ↓
        GraphPool (keep 70% T, 70% S)
            ↓
        H-GAT Block 2 + Master node
            ↓
        GraphPool (keep 50% T, 50% S)
            ↓
        Readout: T-max + T-mean + S-max + S-mean + Master
            = 128×5 = 640
            ↓
        640 → 256 → 160-D embedding
    """
    def __init__(self, fused_dim=192, lfcc_enriched_dim=64, gat_dim=GAT_HIDDEN, embedding_dim=EMBEDDING_DIM):
        super().__init__()

        # --- Node constructors ---
        # Temporal nodes: from the full 192-D fused representation
        self.temporal_proj = nn.Sequential(
            nn.Linear(fused_dim, gat_dim),
            nn.LayerNorm(gat_dim),
            nn.GELU()
        )
        # Spectral nodes: from the 64-D LFCC-enriched representation
        self.spectral_proj = nn.Sequential(
            nn.Linear(lfcc_enriched_dim, gat_dim),
            nn.LayerNorm(gat_dim),
            nn.GELU()
        )

        # --- Learnable master node ---
        self.master = nn.Parameter(torch.randn(1, 1, gat_dim))
        nn.init.xavier_normal_(self.master)

        # --- Heterogeneous GAT blocks ---
        self.hgat1 = HeterogeneousGraphAttentionLayer(gat_dim, gat_dim)
        self.hgat2 = HeterogeneousGraphAttentionLayer(gat_dim, gat_dim)

        # --- Graph pooling ---
        self.pool_t1 = GraphPool(k=0.7, in_dim=gat_dim)
        self.pool_s1 = GraphPool(k=0.7, in_dim=gat_dim)
        self.pool_t2 = GraphPool(k=0.5, in_dim=gat_dim)
        self.pool_s2 = GraphPool(k=0.5, in_dim=gat_dim)

        # --- Extended readout ---
        # T-max + T-mean + S-max + S-mean + Master = 5 × gat_dim = 640
        self.readout = nn.Sequential(
            nn.Linear(gat_dim * 5, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU()
        )

    def forward(self, fused, lfcc_enriched):
        """
        Args:
            fused:          [B, T, 192] — concatenated WavLM+LFCC enriched features
            lfcc_enriched:  [B, T, 64]  — LFCC features enriched by bidirectional attention
        Returns:
            embedding: [B, 160]
        """
        # Construct temporal and spectral nodes
        t_nodes = self.temporal_proj(fused)        # [B, T, 128]
        s_nodes = self.spectral_proj(lfcc_enriched)  # [B, T, 128]

        # Expand master node for the batch
        B = fused.size(0)
        master = self.master.expand(B, -1, -1)  # [B, 1, 128]

        # --- H-GAT Block 1 + Pool ---
        t_nodes, s_nodes, master = self.hgat1(t_nodes, s_nodes, master)
        t_nodes = self.pool_t1(t_nodes)
        s_nodes = self.pool_s1(s_nodes)

        # --- H-GAT Block 2 + Pool ---
        t_nodes, s_nodes, master = self.hgat2(t_nodes, s_nodes, master)
        t_nodes = self.pool_t2(t_nodes)
        s_nodes = self.pool_s2(s_nodes)

        # --- Extended readout ---
        t_max, _ = torch.max(t_nodes, dim=1)   # [B, 128]
        t_mean = torch.mean(t_nodes, dim=1)     # [B, 128]
        s_max, _ = torch.max(s_nodes, dim=1)    # [B, 128]
        s_mean = torch.mean(s_nodes, dim=1)     # [B, 128]
        master_squeeze = master.squeeze(1)       # [B, 128]

        concat = torch.cat([t_max, t_mean, s_max, s_mean, master_squeeze], dim=-1)  # [B, 640]
        embedding = self.readout(concat)  # [B, 160]

        return embedding


# ============================================================================
# 5. CLASSIFICATION HEAD & UNIFIED MODEL (V2)
# ============================================================================
class TelephonyDeepfakeDetector(nn.Module):
    def __init__(self):
        super().__init__()
        # --- Front-ends (unchanged from V1) ---
        self.lfcc_branch = LFCCFrontEnd()
        self.wavlm_branch = WavLMFrontEnd()

        # --- V2: Bidirectional cross-attention ---
        self.fusion = BidirectionalCrossAttentionFusion()

        # --- V2: AASIST-style heterogeneous graph backend ---
        self.aasist_backend = AASISTBackendV2()

        # --- Classifier (unchanged from V1) ---
        self.classifier = nn.Sequential(
            nn.Linear(160, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        # Force LFCC DSP operations into pure FP32 to prevent torchaudio CUDA crashes
        with torch.amp.autocast('cuda', enabled=False):
            lfcc_feat = self.lfcc_branch(x.float())  # [B, 200, 64]

        # WavLM branch (FP16 AMP safe)
        wavlm_feat = self.wavlm_branch(x)  # [B, 200, 128]

        # V2: Bidirectional cross-attention
        wavlm_enriched, lfcc_enriched, fused = self.fusion(wavlm_feat, lfcc_feat)
        # wavlm_enriched: [B, 200, 128], lfcc_enriched: [B, 200, 64], fused: [B, 200, 192]

        # V2: Heterogeneous graph backend
        # Temporal nodes from fused (192-D), spectral nodes from lfcc_enriched (64-D)
        graph_emb = self.aasist_backend(fused, lfcc_enriched)  # [B, 160]

        logits = self.classifier(graph_emb)  # [B, 2]

        return logits, graph_emb


# ============================================================================
# 6. SPECIALIZED ANGULAR LOSS (OC-Softmax)
#    Label convention: 0 = bonafide (real), 1 = spoof (fake)
#    The center attracts REAL embeddings (high cosine similarity → r_real)
#    and repels SPOOF embeddings (low cosine similarity → r_fake).
# ============================================================================
class OCSoftmaxLoss(nn.Module):
    """One-Class Softmax Loss for Spoofing Detection."""
    def __init__(self, feat_dim=EMBEDDING_DIM, r_real=0.9, r_fake=0.2, alpha=OC_ALPHA):
        super().__init__()
        self.r_real, self.r_fake, self.alpha = r_real, r_fake, alpha
        self.center = nn.Parameter(torch.randn(1, feat_dim))
        nn.init.kaiming_uniform_(self.center, a=math.sqrt(5))

    def forward(self, embeddings, labels):
        w = F.normalize(self.center, p=2, dim=1)
        x = F.normalize(embeddings, p=2, dim=1)
        scores = torch.mm(x, w.transpose(0, 1)).squeeze(-1)

        # labels == 0 → bonafide: push score toward r_real (high, ~0.9)
        # labels == 1 → spoof:    push score toward r_fake (low, ~0.2)
        loss = torch.where(
            labels == 0,
            F.softplus(-self.alpha * (scores - self.r_real)),
            F.softplus(self.alpha * (scores - self.r_fake))
        ).mean()

        return loss


# ============================================================================

class BakedTelephonyDataset(Dataset):
    def __init__(self, manifest_csv, base_dir=None, fraction=1.0):
        super().__init__()
        if not os.path.exists(manifest_csv):
            raise FileNotFoundError(f"Manifest not found: {manifest_csv}")

        full_df = pd.read_csv(manifest_csv)
        manifest_parent = os.path.dirname(os.path.abspath(manifest_csv))

        def _resolve_path(p):
            if os.path.isabs(p): return p
            if base_dir is not None: return os.path.join(base_dir, p)
            if os.path.exists(p): return p
            candidate = os.path.join(manifest_parent, p)
            if os.path.exists(candidate): return candidate
            candidate = os.path.join(os.path.dirname(manifest_parent), p)
            if os.path.exists(candidate): return candidate
            return p

        full_df['path'] = full_df['path'].apply(_resolve_path)

        if fraction >= 1.0:
            self.df = full_df
        else:
            real_df, fake_df = full_df[full_df['label'] == 0], full_df[full_df['label'] == 1]
            n_samples = max(int(min(len(real_df), len(fake_df)) * fraction), 1)
            self.df = pd.concat([
                real_df.sample(min(n_samples, len(real_df)), random_state=42),
                fake_df.sample(min(n_samples, len(fake_df)), random_state=42)
            ]).sample(frac=1.0, random_state=42).reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        file_path, label = row['path'], int(row['label'])
        try:
            data, _ = sf.read(file_path, dtype='float32')
            return torch.from_numpy(data), label
        except Exception as e:
            print(f"Warning: Corrupted file skipped ({file_path}): {e}")
            return torch.zeros(64000, dtype=torch.float32), label


def compute_eer(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores)
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return float("nan"), float("nan")

    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    difference = fpr - fnr

    best_idx = np.argmin(np.abs(difference))
    optimal_threshold = float(thresholds[best_idx])
    crossing = np.where(np.diff(np.sign(difference)) != 0)[0]

    if len(crossing) == 0:
        return float((fpr[best_idx] + fnr[best_idx]) / 2.0), optimal_threshold

    i = crossing[0]
    x1, x2 = difference[i], difference[i + 1]
    y1, y2 = fpr[i], fpr[i + 1]

    if x2 == x1:
        return float((fpr[i] + fnr[i]) / 2.0), optimal_threshold

    eer = y1 + (0.0 - x1) * (y2 - y1) / (x2 - x1)
    return float(np.clip(eer, 0.0, 1.0)), optimal_threshold


def train_epoch(model, dataloader, optimizer, scaler, ce_criterion, oc_criterion, oc_weight, device, epoch, trainable_params):
    model.train()
    running_loss = 0.0

    for batch_idx, (audio, labels) in enumerate(dataloader):
        audio, labels = audio.to(device), labels.to(device)
        optimizer.zero_grad()

        with torch.amp.autocast('cuda', enabled=USE_AMP):
            logits, embeddings = model(audio)
            ce_loss = ce_criterion(logits, labels)
            oc_loss = oc_criterion(embeddings, labels)
            loss = ce_loss + (oc_weight * oc_loss)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()

        wandb.log({
            "train/batch_total_loss": loss.item(),
            "train/batch_ce_loss": ce_loss.item(),
            "train/batch_oc_loss": oc_loss.item(),
            "train/lr_base": optimizer.param_groups[0]['lr'],
            "train/lr_oc_center": optimizer.param_groups[2]['lr'],
            "epoch_progress": epoch + (batch_idx / len(dataloader))
        })

        if batch_idx % 50 == 0:
            print(f"Epoch [{epoch}] Batch [{batch_idx}/{len(dataloader)}] "
                  f"Loss: {loss.item():.4f} (CE: {ce_loss.item():.4f}, OC: {oc_loss.item():.4f})")

    return running_loss / len(dataloader)


def validate_epoch(model, dataloader, ce_criterion, oc_criterion, oc_weight, device):
    model.eval()
    val_loss = 0.0
    all_labels, all_ce_scores, all_oc_scores = [], [], []

    w = F.normalize(oc_criterion.center, p=2, dim=1)

    with torch.no_grad():
        for audio, labels in dataloader:
            audio, labels = audio.to(device), labels.to(device)

            with torch.amp.autocast('cuda', enabled=USE_AMP):
                logits, embeddings = model(audio)
                ce_loss = ce_criterion(logits, labels)
                oc_loss = oc_criterion(embeddings, labels)
                loss = ce_loss + (oc_weight * oc_loss)

            val_loss += loss.item()

            probs = F.softmax(logits, dim=-1)
            ce_scores = probs[:, 1].cpu().numpy()

            x = F.normalize(embeddings, p=2, dim=1)
            oc_scores = -torch.mm(x, w.transpose(0, 1)).squeeze(-1).cpu().numpy()

            all_labels.extend(labels.cpu().numpy())
            all_ce_scores.extend(ce_scores)
            all_oc_scores.extend(oc_scores)

    avg_loss = val_loss / len(dataloader)

    ce_eer, ce_thresh = compute_eer(all_labels, all_ce_scores)
    oc_eer, oc_thresh = compute_eer(all_labels, all_oc_scores)

    return avg_loss, ce_eer, oc_eer, ce_thresh, oc_thresh


def run_training_pipeline(model):
    wandb.init(
        project=WANDB_PROJECT,
        name=WANDB_RUN_NAME,
        config={
            "num_epochs": NUM_EPOCHS,
            "batch_size": BATCH_SIZE,
            "use_amp": USE_AMP,
            "epoch_fraction": EPOCH_FRACTION,
            "architecture": "WavLM(LoRA)+LFCC (Fused) -> Bidirectional CrossAttn -> Heterogeneous GAT -> Extended Readout",
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "cross_attn_heads": CROSS_ATTN_HEADS,
            "gat_hidden": GAT_HIDDEN,
            "oc_alpha": OC_ALPHA
        }
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    ce_criterion = nn.CrossEntropyLoss().to(device)
    oc_criterion = OCSoftmaxLoss(feat_dim=EMBEDDING_DIM).to(device)
    oc_weight = 0.5

    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad: continue
        if param.ndim <= 1 or "layer_norm" in name or "bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = torch.optim.AdamW([
        {'params': decay_params, 'weight_decay': 1e-4, 'lr': 1e-4},
        {'params': no_decay_params, 'weight_decay': 0.0, 'lr': 1e-4},
        {'params': oc_criterion.parameters(), 'weight_decay': 0.0, 'lr': 1e-3}
    ])

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    best_eer = float('inf')

    print(f"Starting training on {device}...")

    val_manifest = os.path.join(DATASET_DIR, "static_val_set_manifest.csv")
    val_dataset = BakedTelephonyDataset(val_manifest, fraction=VAL_FRACTION)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    for epoch in range(1, NUM_EPOCHS + 1):
        if epoch not in ACTIVE_EPOCHS: continue

        manifest_file = os.path.join(DATASET_DIR, f"epoch_{epoch:02d}_manifest.csv")
        if not os.path.exists(manifest_file): continue

        epoch_dataset = BakedTelephonyDataset(manifest_file, fraction=EPOCH_FRACTION)
        train_loader = DataLoader(epoch_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)

        print(f"\nEpoch {epoch} | Dataset size: {len(epoch_dataset)}")

        train_loss = train_epoch(model, train_loader, optimizer, scaler, ce_criterion, oc_criterion, oc_weight, device, epoch, trainable_params)
        val_loss, ce_eer, oc_eer, ce_thresh, oc_thresh = validate_epoch(model, val_loader, ce_criterion, oc_criterion, oc_weight, device)
        scheduler.step()

        print(f"\nEpoch {epoch} Summary")
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"Val CE-EER: {ce_eer * 100:.2f}% (Threshold: {ce_thresh:.4f})")
        print(f"Val OC-EER: {oc_eer * 100:.2f}% (Threshold: {oc_thresh:.4f})")

        wandb.log({
            "epoch": epoch,
            "train/epoch_loss": train_loss,
            "val/epoch_loss": val_loss,
            "val/ce_eer": ce_eer,
            "val/oc_eer": oc_eer,
            "val/ce_threshold": ce_thresh,
            "val/oc_threshold": oc_thresh,
            "val/best_ce_eer": min(ce_eer, best_eer)
        })

        if np.isnan(ce_eer):
            print("Warning: CE-EER is NaN (single-class val set), skipping checkpoint save.")
        elif ce_eer < best_eer:
            best_eer = ce_eer
            print(f"New best CE-EER: {best_eer * 100:.2f}%. Saving checkpoint...")

            checkpoint = {
                'epoch': epoch,
                'model_config': {
                    'wavlm_pretrained': WAVLM_PRETRAINED,
                    'lora_r': LORA_R, 'lora_alpha': LORA_ALPHA, 'lora_target_modules': LORA_TARGET_MODULES,
                    'lora_layers': LORA_LAYERS, 'cross_attn_heads': CROSS_ATTN_HEADS,
                    'gat_hidden': GAT_HIDDEN, 'embedding_dim': EMBEDDING_DIM,
                    'label_map': {0: "bonafide_real", 1: "spoofed_fake"}
                },
                'model_state_dict': {
                    k: v for k, v in model.state_dict().items()
                    if k in dict(model.named_parameters()) and dict(model.named_parameters())[k].requires_grad
                },
                'oc_center': oc_criterion.state_dict(),
                'ce_optimal_threshold': ce_thresh, 'oc_optimal_threshold': oc_thresh,
                'val_ce_eer': ce_eer, 'val_oc_eer': oc_eer, 'oc_weight': oc_weight,
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
            }
            torch.save(checkpoint, OUTPUT_CHECKPOINT)

            artifact = wandb.Artifact(
                name=f"telephony-detector-best-v2",
                type="model",
                description=f"Best Model Checkpoint (Epoch {epoch})",
                metadata={"epoch": epoch, "ce_eer": ce_eer, "oc_eer": oc_eer}
            )
            artifact.add_file(OUTPUT_CHECKPOINT)
            wandb.log_artifact(artifact)

    print("\nTraining complete.")
    wandb.finish()


if __name__ == "__main__":
    print("Initializing TelephonyDeepfakeDetector (v2)...")
    model = TelephonyDeepfakeDetector()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Model loaded: {trainable:,} trainable / {total:,} total parameters")

    run_training_pipeline(model)
