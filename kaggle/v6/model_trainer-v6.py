"""
V6: ASVspoof5 attack-generalization detector. Single-file Kaggle version.

Merges src/v6/{config,model,dataset,metrics,train}.py into one script so it can be
pasted into a single Kaggle notebook cell and run directly -- no local package
imports, no multi-file upload. build_dataset.py stays a separate step: build the
manifests + flat audio export LOCALLY (python src/v6/build_dataset.py), upload the
resulting v6_kaggle_export/ folder as a Kaggle dataset, then run this file.

BEFORE RUNNING ON KAGGLE, set these three paths to your dataset's mount point:
    TRAIN_MANIFEST = "/kaggle/input/<your-dataset-slug>/manifests/train_manifest.csv"
    VAL_MANIFEST   = "/kaggle/input/<your-dataset-slug>/manifests/dev_manifest.csv"
    EVAL_MANIFEST  = "/kaggle/input/<your-dataset-slug>/manifests/eval_manifest.csv"
(They default to relative paths that work if you instead unzip the export next to
this script -- e.g. running locally or in a Kaggle dataset mounted at the notebook
root.)

Selection is on pooled dev EER. Train is ASVspoof5 A01-A08 (400 speakers); dev is
A09-A16 (785 speakers) -- a different partition, so improving dev EER is improving
generalization, not memorization. Eval (A17-A32, 737 speakers, 11 codecs) is never
read here; score it once after training with evaluate_v6.py.

Run (as a notebook cell, or):  python model_trainer-v6.py
"""

import math
import os
import random
import time
from collections import defaultdict

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.functional as aF
import soundfile as sf
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from transformers import WavLMModel
from peft import LoraConfig, get_peft_model
from sklearn.metrics import roc_curve

try:
    import wandb
except ImportError:
    class _WandbStub:
        def __getattr__(self, name):
            return lambda *a, **k: None
        class Artifact:
            def __init__(self, *a, **k): pass
            def add_file(self, *a, **k): pass
    wandb = _WandbStub()


# ============================================================================
# CONFIG
# ============================================================================
# -- Paths -- set these three for Kaggle (see module docstring) --
TRAIN_MANIFEST = "v6_kaggle_export/manifests/train_manifest.csv"
VAL_MANIFEST = "v6_kaggle_export/manifests/dev_manifest.csv"
EVAL_MANIFEST = "v6_kaggle_export/manifests/eval_manifest.csv"
OUTPUT_CHECKPOINT = "best_detector_v6.pth"

# -- Dataset budgets (informational here; only build_dataset.py uses them) --
RANDOM_SEED = 1337

# -- Attack taxonomy, for REPORTING ONLY (never a training target) --
# Source: ASVspoof 5 paper (arXiv 2502.08857, Table 2).
TTS, CLONE, VC, ADVERSARIAL, UNLABELED = "TTS", "CLONE", "VC", "ADVERSARIAL", ""

ATTACK_FAMILY = {
    # train: all eight are zero-shot voice-cloning TTS
    "A01": CLONE, "A02": CLONE, "A03": CLONE, "A04": CLONE,
    "A05": CLONE, "A06": CLONE, "A07": CLONE, "A08": CLONE,
    # dev
    "A09": UNLABELED, "A10": UNLABELED,   # ToucanTTS, zero-shot unconfirmed
    "A11": TTS, "A12": TTS,
    "A13": VC, "A14": CLONE, "A15": VC, "A16": VC,
    # eval
    "A17": TTS, "A18": ADVERSARIAL, "A19": TTS, "A20": ADVERSARIAL,
    "A21": TTS, "A22": TTS, "A23": ADVERSARIAL, "A24": VC,
    "A25": VC, "A26": VC, "A27": ADVERSARIAL, "A28": CLONE,
    "A29": CLONE, "A30": ADVERSARIAL, "A31": ADVERSARIAL, "A32": ADVERSARIAL,
}

ATTACK_SYSTEMS = {
    "A01": "Glow-TTS", "A02": "Glow-TTS", "A03": "Glow-TTS", "A04": "Grad-TTS",
    "A05": "Grad-TTS", "A06": "Grad-TTS", "A07": "FastPitch", "A08": "VITS",
    "A09": "ToucanTTS", "A10": "ToucanTTS", "A11": "Tacotron2",
    "A12": "Unit-selection", "A13": "StarGAN-ZSVC", "A14": "YourTTS",
    "A15": "CycleGAN-based", "A16": "Disentanglement-based",
    "A17": "ZMM-TTS", "A18": "Malafide", "A19": "MaryTTS", "A20": "Malafide",
    "A21": "ToucanTTS-variant", "A22": "ToucanTTS-variant", "A23": "Malafide",
    "A24": "RNN-CNN-PPG", "A25": "DiffVC", "A26": "Disentanglement-variant",
    "A27": "Malacopula", "A28": "YourTTS-pretrained", "A29": "XTTS",
    "A30": "Malafide+Malacopula", "A31": "Malacopula", "A32": "Malacopula",
}

TRAIN_ATTACKS = [f"A{i:02d}" for i in range(1, 9)]     # A01-A08
DEV_ATTACKS = [f"A{i:02d}" for i in range(9, 17)]      # A09-A16
EVAL_ATTACKS = [f"A{i:02d}" for i in range(17, 33)]    # A17-A32

FAMILY_CLASSES = [TTS, CLONE, VC, ADVERSARIAL]
IGNORE_INDEX = -100

# -- Training schedule --
NUM_EPOCHS = 12
BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 2            # effective batch = 32
NUM_WORKERS = 4
USE_AMP = True
EARLY_STOP_PATIENCE = 4

# -- Audio contract --
SAMPLE_RATE = 16000
CLIP_SAMPLES = 64000            # 4 seconds
N_FRAMES = 200                  # 20 ms hop

# -- WavLM --
WAVLM_PRETRAINED = "microsoft/wavlm-base-plus"
LORA_R = 8
LORA_ALPHA = 16
LORA_TARGET_MODULES = ["q_proj", "v_proj"]
LORA_LAYERS = [6, 7, 8, 9, 10, 11]

# -- Architecture --
CROSS_ATTN_HEADS = 8
GAT_HIDDEN = 128
EMBEDDING_DIM = 160
RAW_DIM = 64
MEL_DIM = 64

# -- Domain-adversarial head --
# Re-enabled for V6 (V5 ran with it off). The GRL discriminates the 8 TRAINING
# attacks and reverses that gradient into the embedding, pushing it toward
# attack-invariant synthesis artifacts instead of per-generator fingerprints.
DA_ENABLED = True
DA_LAMBDA = 0.2
DA_RAMP_EPOCHS = 3              # alpha 0 -> 1, stepped per optimizer step

# -- Sampling --
SAMPLER_REAL_SHARE = 0.5

# -- Augmentation --
AUG_NOISE_P = 0.30
AUG_NOISE_SNR_RANGE = (10, 25)  # dB
AUG_GAIN_P = 0.20
AUG_GAIN_DB_RANGE = (-6, 6)
AUG_SPEC_FREQ_MASK_PARAM = 12
AUG_SPEC_TIME_MASK_PARAM = 30

# Channel/codec augmentation. train and dev carry NO codec; eval applies 11
# (C01-C11) to ~75% of its rows. Real codec round-trips are used when FFmpeg is
# present (Kaggle images normally ship it); otherwise DSP approximations stand in
# -- CODEC_AUG_MODE (set below, after HAS_FFMPEG is probed) reports which.
AUG_CODEC_P = 0.35
AUG_CODEC_FORMATS = ["mp3", "ogg"]
AUG_MULAW_P = 0.15
AUG_BANDLIMIT_P = 0.20
AUG_BANDLIMIT_RATES = [8000, 11025]

# -- Evaluation --
EVAL_BATCH_SIZE = 128
MIN_ATTACK_N = 100

# -- Learning rates (per parameter group) --
LR_LORA = 1e-5
LR_SSL_HEAD = 3e-5
LR_BRANCHES = 5e-5
LR_CLASSIFIER = 1e-4
LR_DA_HEAD = 1e-4
WEIGHT_DECAY = 1e-4

# -- W&B --
WANDB_PROJECT = "telephony-deepfake-detector"
WANDB_RUN_NAME = "v6-asvspoof5-generalization"
WANDB_ENTITY = None  # Set to your W&B username/team (e.g. "my-user" or "my-team"), or None for default


# ============================================================================
# MODEL
# ============================================================================
class LogMelFrontEnd(nn.Module):
    """80-bin log-Mel spectrogram, 20-8000 Hz, with SpecAugment during training."""
    def __init__(self, sample_rate=SAMPLE_RATE, n_mels=80, f_min=20.0,
                 f_max=8000.0, n_fft=512, win_length=400, hop_length=160,
                 out_dim=MEL_DIM):
        super().__init__()
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate, n_fft=n_fft, win_length=win_length,
            hop_length=hop_length, f_min=f_min, f_max=f_max, n_mels=n_mels,
            power=2.0,
        )
        self.downsampler = nn.Sequential(
            nn.Conv1d(n_mels, out_dim, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=out_dim),
            nn.GELU(),
        )
        self.freq_masking = torchaudio.transforms.FrequencyMasking(
            freq_mask_param=AUG_SPEC_FREQ_MASK_PARAM)
        self.time_masking = torchaudio.transforms.TimeMasking(
            time_mask_param=AUG_SPEC_TIME_MASK_PARAM)

    def forward(self, x):
        mel = self.mel_transform(x)                  # [B, 80, F]
        mel = torch.log(mel.clamp_min(1e-8))

        if self.training:
            mel = self.freq_masking(mel)
            mel = self.time_masking(mel)

        # Force exactly 2*N_FRAMES frames so stride-2 conv yields N_FRAMES
        if mel.shape[-1] > 2 * N_FRAMES:
            mel = mel[:, :, :2 * N_FRAMES]
        elif mel.shape[-1] < 2 * N_FRAMES:
            mel = F.pad(mel, (0, 2 * N_FRAMES - mel.shape[-1]))

        aligned = self.downsampler(mel)              # [B, 64, 200]
        return aligned.transpose(1, 2)               # [B, 200, 64]


class WavLMFrontEnd(nn.Module):
    """WavLM-base-plus with a frozen backbone and LoRA adapters on the top layers."""
    def __init__(self, pretrained_model_name=WAVLM_PRETRAINED, use_lora=True):
        super().__init__()
        self.wavlm = WavLMModel.from_pretrained(pretrained_model_name)
        self.wavlm.freeze_feature_encoder()
        for param in self.wavlm.parameters():
            param.requires_grad = False

        if use_lora:
            lora_config = LoraConfig(
                r=LORA_R, lora_alpha=LORA_ALPHA,
                target_modules=LORA_TARGET_MODULES,
                layers_to_transform=LORA_LAYERS,
                lora_dropout=0.1, bias="none",
            )
            self.wavlm = get_peft_model(self.wavlm, lora_config)

        self.layer_weights = nn.Parameter(torch.ones(13) / 13)
        self.compressor = nn.Sequential(
            nn.Linear(768, 128), nn.LayerNorm(128), nn.GELU(),
        )

    def forward(self, x):
        outputs = self.wavlm(x, output_hidden_states=True)
        hidden_states = outputs.hidden_states
        norm_weights = F.softmax(self.layer_weights, dim=0)

        weighted_representation = 0
        for state, weight in zip(hidden_states, norm_weights):
            weighted_representation = weighted_representation + (state * weight)

        if weighted_representation.shape[1] != N_FRAMES:
            weighted_representation = weighted_representation.transpose(1, 2)
            weighted_representation = F.interpolate(
                weighted_representation, size=N_FRAMES,
                mode='linear', align_corners=False,
            ).transpose(1, 2)

        return self.compressor(weighted_representation)  # [B, 200, 128]


class SincConv(nn.Module):
    """Learnable bandpass filters parameterized by cutoff frequencies (Ravanelli & Bengio, 2018)."""
    def __init__(self, out_channels, kernel_size, stride=1, padding=0,
                 sample_rate=SAMPLE_RATE, min_low_hz=50.0, min_band_hz=50.0):
        super().__init__()
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.out_channels = out_channels
        self.stride = stride
        self.padding = padding
        self.sample_rate = sample_rate
        self.min_low_hz = min_low_hz
        self.min_band_hz = min_band_hz

        high_hz = sample_rate / 2.0 - (min_low_hz + min_band_hz)
        mel_low = 2595.0 * math.log10(1.0 + min_low_hz / 700.0)
        mel_high = 2595.0 * math.log10(1.0 + high_hz / 700.0)
        mel_pts = torch.linspace(mel_low, mel_high, out_channels + 1)
        hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)

        self.low_hz_ = nn.Parameter(hz_pts[:-1].unsqueeze(1))
        self.band_hz_ = nn.Parameter(torch.diff(hz_pts).unsqueeze(1))

        half_k = (kernel_size - 1) // 2
        n = torch.arange(1, half_k + 1, dtype=torch.float32)
        self.register_buffer("n_", n.unsqueeze(0))

        full_window = torch.hamming_window(kernel_size, periodic=False)
        self.register_buffer("window_right_", full_window[half_k + 1:].unsqueeze(0))

    def forward(self, x):
        """x: [B, 1, T] -> [B, out_channels, T']"""
        max_low = self.sample_rate / 2.0 - self.min_band_hz
        low = torch.clamp(self.min_low_hz + torch.abs(self.low_hz_),
                          min=self.min_low_hz, max=max_low)
        high = torch.clamp(low + self.min_band_hz + torch.abs(self.band_hz_),
                           min=self.min_low_hz + self.min_band_hz,
                           max=self.sample_rate / 2.0)

        f_low = low / self.sample_rate
        f_high = high / self.sample_rate
        n = self.n_

        sinc_high = torch.sin(2.0 * math.pi * f_high * n) / (math.pi * n)
        sinc_low = torch.sin(2.0 * math.pi * f_low * n) / (math.pi * n)

        bp_right = (sinc_high - sinc_low) * self.window_right_
        bp_center = 2.0 * (f_high - f_low)
        bp_left = torch.flip(bp_right, dims=[1])

        band_pass = torch.cat([bp_left, bp_center, bp_right], dim=1)
        band_pass = band_pass / (band_pass.abs().max(dim=1, keepdim=True).values + 1e-8)

        filters = band_pass.unsqueeze(1)
        return F.conv1d(x, filters, stride=self.stride, padding=self.padding)


class RawResidualBlock(nn.Module):
    """Residual block using strided convolution (not MaxPool) for downsampling."""
    def __init__(self, channels, stride=2, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.norm2 = nn.GroupNorm(8, channels)
        self.act = nn.LeakyReLU(0.2)
        self.drop = nn.Dropout(p=dropout)
        self.shortcut = (nn.Conv1d(channels, channels, kernel_size=1, stride=stride, bias=False)
                         if stride > 1 else nn.Identity())

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.act(self.norm1(self.conv1(x)))
        out = self.drop(out)
        out = self.norm2(self.conv2(out))
        return self.act(out + residual)


class RawWaveformEncoder(nn.Module):
    """64000 -> SincConv(s16) 4000 -> 3x stride(2) 500 -> interp 200."""
    def __init__(self, out_dim=RAW_DIM, n_frames=N_FRAMES):
        super().__init__()
        self.n_frames = n_frames
        self.sinc_stem = SincConv(out_channels=out_dim, kernel_size=251, stride=16, padding=125)
        self.stem_norm = nn.GroupNorm(8, out_dim)
        self.stem_act = nn.LeakyReLU(0.2)
        self.blocks = nn.Sequential(
            RawResidualBlock(out_dim, stride=2),
            RawResidualBlock(out_dim, stride=2),
            RawResidualBlock(out_dim, stride=2),
        )

    def forward(self, x):
        h = x.unsqueeze(1)                          # [B, 1, 64000]
        h = self.sinc_stem(h)                        # [B, 64, 4000]
        h = self.stem_act(self.stem_norm(h))
        h = self.blocks(h)                           # [B, 64, 500]
        h = F.interpolate(h, size=self.n_frames, mode='linear', align_corners=False)
        return h.transpose(1, 2)                     # [B, 200, 64]


class BidirectionalCrossAttentionFusion(nn.Module):
    """Two-way cross-attention: WavLM queries Mel and Mel queries WavLM."""
    def __init__(self, wavlm_dim=128, mel_dim=MEL_DIM, num_heads=CROSS_ATTN_HEADS):
        super().__init__()
        self.w2m_k_proj = nn.Linear(mel_dim, wavlm_dim)
        self.w2m_v_proj = nn.Linear(mel_dim, wavlm_dim)
        self.w2m_attn = nn.MultiheadAttention(embed_dim=wavlm_dim, num_heads=num_heads,
                                              batch_first=True)

        self.m2w_k_proj = nn.Linear(wavlm_dim, mel_dim)
        self.m2w_v_proj = nn.Linear(wavlm_dim, mel_dim)
        self.m2w_attn = nn.MultiheadAttention(embed_dim=mel_dim, num_heads=4, batch_first=True)

        self.ln_wavlm = nn.LayerNorm(wavlm_dim)
        self.ln_mel = nn.LayerNorm(mel_dim)

    def forward(self, wavlm_tensor, mel_tensor):
        """Returns (wavlm_enriched [B,T,128], mel_enriched [B,T,64], fused [B,T,192])."""
        wavlm_normed = self.ln_wavlm(wavlm_tensor)
        mel_normed = self.ln_mel(mel_tensor)

        k1 = self.w2m_k_proj(mel_normed)
        v1 = self.w2m_v_proj(mel_normed)
        attn_out_w, _ = self.w2m_attn(query=wavlm_normed, key=k1, value=v1)
        wavlm_enriched = wavlm_tensor + attn_out_w

        k2 = self.m2w_k_proj(wavlm_normed)
        v2 = self.m2w_v_proj(wavlm_normed)
        attn_out_m, _ = self.m2w_attn(query=mel_normed, key=k2, value=v2)
        mel_enriched = mel_tensor + attn_out_m

        fused = torch.cat([wavlm_enriched, mel_enriched], dim=-1)
        return wavlm_enriched, mel_enriched, fused


class GraphPool(nn.Module):
    """Top-K attention-based graph pooling (from the official AASIST)."""
    def __init__(self, k: float, in_dim: int, dropout: float = 0.3):
        super().__init__()
        self.k = k
        self.sigmoid = nn.Sigmoid()
        self.proj = nn.Linear(in_dim, 1)
        self.drop = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

    def forward(self, h):
        """h: [B, N, D] -> [B, N', D] where N' = max(int(N * k), 1)"""
        Z = self.drop(h)
        scores = self.sigmoid(self.proj(Z))

        _, n_nodes, n_feat = h.size()
        n_keep = max(int(n_nodes * self.k), 1)

        _, idx = torch.topk(scores, n_keep, dim=1)
        idx = idx.expand(-1, -1, n_feat)

        h = h * scores
        return torch.gather(h, 1, idx)


class HeterogeneousGraphAttentionLayer(nn.Module):
    """Models T->T, S->S, T->S, S->T interactions plus a learnable master node."""
    def __init__(self, in_dim, out_dim, dropout=0.2):
        super().__init__()
        self.proj_type_t = nn.Linear(in_dim, in_dim)
        self.proj_type_s = nn.Linear(in_dim, in_dim)

        self.attn_tt_left = nn.Linear(out_dim, 1, bias=False)
        self.attn_tt_right = nn.Linear(out_dim, 1, bias=False)
        self.attn_ss_left = nn.Linear(out_dim, 1, bias=False)
        self.attn_ss_right = nn.Linear(out_dim, 1, bias=False)
        self.attn_cross_left = nn.Linear(out_dim, 1, bias=False)
        self.attn_cross_right = nn.Linear(out_dim, 1, bias=False)

        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)

        self.master_attn_proj = nn.Linear(in_dim, out_dim)
        self.master_attn_weight = nn.Parameter(torch.empty(out_dim, 1))
        nn.init.xavier_normal_(self.master_attn_weight)
        self.proj_master_with_att = nn.Linear(in_dim, out_dim)
        self.proj_master_without_att = nn.Linear(in_dim, out_dim)

        self.norm = nn.LayerNorm(out_dim)
        self.input_drop = nn.Dropout(p=dropout)
        self.act = nn.GELU()
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, t_nodes, s_nodes, master):
        Nt = t_nodes.size(1)

        t = self.proj_type_t(t_nodes)
        s = self.proj_type_s(s_nodes)
        x = self.input_drop(torch.cat([t, s], dim=1))

        t_part, s_part = x[:, :Nt, :], x[:, Nt:, :]

        att_tt = self.leaky_relu(self.attn_tt_left(t_part) + self.attn_tt_right(t_part).transpose(1, 2))
        att_ss = self.leaky_relu(self.attn_ss_left(s_part) + self.attn_ss_right(s_part).transpose(1, 2))
        att_ts = self.leaky_relu(self.attn_cross_left(t_part) + self.attn_cross_right(s_part).transpose(1, 2))
        att_st = self.leaky_relu(self.attn_cross_left(s_part) + self.attn_cross_right(t_part).transpose(1, 2))

        att_top = torch.cat([att_tt, att_ts], dim=2)
        att_bot = torch.cat([att_st, att_ss], dim=2)
        att_full = F.softmax(torch.cat([att_top, att_bot], dim=1), dim=-1)

        x_att = self.proj_with_att(torch.bmm(att_full, x))
        x_res = self.proj_without_att(x)
        x_out = self.act(self.norm(x_att + x_res))

        master_expanded = master.expand_as(x)
        master_att = torch.tanh(self.master_attn_proj(x * master_expanded))
        master_att = F.softmax(torch.matmul(master_att, self.master_attn_weight), dim=1)

        master_with_att = self.proj_master_with_att(torch.matmul(master_att.transpose(1, 2), x))
        master_without_att = self.proj_master_without_att(master)
        master_out = master_with_att + master_without_att

        return x_out[:, :Nt, :], x_out[:, Nt:, :], master_out


class AASISTBackend(nn.Module):
    """AASIST-style heterogeneous graph backend over temporal and spectral nodes."""
    def __init__(self, temporal_in_dim=256, spectral_in_dim=MEL_DIM,
                 gat_dim=GAT_HIDDEN, embedding_dim=EMBEDDING_DIM):
        super().__init__()
        self.temporal_proj = nn.Sequential(
            nn.Linear(temporal_in_dim, gat_dim), nn.LayerNorm(gat_dim), nn.GELU())
        self.spectral_proj = nn.Sequential(
            nn.Linear(spectral_in_dim, gat_dim), nn.LayerNorm(gat_dim), nn.GELU())

        self.master = nn.Parameter(torch.randn(1, 1, gat_dim))
        nn.init.xavier_normal_(self.master)

        self.hgat1 = HeterogeneousGraphAttentionLayer(gat_dim, gat_dim)
        self.hgat2 = HeterogeneousGraphAttentionLayer(gat_dim, gat_dim)

        self.pool_t1 = GraphPool(k=0.7, in_dim=gat_dim)
        self.pool_s1 = GraphPool(k=0.7, in_dim=gat_dim)
        self.pool_t2 = GraphPool(k=0.5, in_dim=gat_dim)
        self.pool_s2 = GraphPool(k=0.5, in_dim=gat_dim)

        self.readout = nn.Sequential(
            nn.Linear(gat_dim * 5, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, embedding_dim), nn.LayerNorm(embedding_dim), nn.GELU(),
        )

    def forward(self, temporal_input, spectral_input):
        t_nodes = self.temporal_proj(temporal_input)
        s_nodes = self.spectral_proj(spectral_input)

        B = temporal_input.size(0)
        master = self.master.expand(B, -1, -1)

        t_nodes, s_nodes, master = self.hgat1(t_nodes, s_nodes, master)
        t_nodes, s_nodes = self.pool_t1(t_nodes), self.pool_s1(s_nodes)

        t_nodes, s_nodes, master = self.hgat2(t_nodes, s_nodes, master)
        t_nodes, s_nodes = self.pool_t2(t_nodes), self.pool_s2(s_nodes)

        t_max, t_mean = torch.max(t_nodes, dim=1)[0], torch.mean(t_nodes, dim=1)
        s_max, s_mean = torch.max(s_nodes, dim=1)[0], torch.mean(s_nodes, dim=1)

        concat = torch.cat([t_max, t_mean, s_max, s_mean, master.squeeze(1)], dim=-1)
        return self.readout(concat)  # [B, 160]


class GradientReversalFunction(torch.autograd.Function):
    """Reverses gradients during backward pass, scaled by alpha."""
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


class DomainAdversarialHead(nn.Module):
    """Attack discriminator behind a gradient-reversal layer. Minimizing its loss
    through a reversed gradient makes the embedding UNABLE to tell A01-A08 apart,
    pushing it to encode what they share (synthesis artifacts) rather than what
    distinguishes them (per-generator fingerprints that A09-A32 will not have)."""
    def __init__(self, embed_dim=EMBEDDING_DIM, n_attacks=8):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(embed_dim, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, n_attacks),
        )

    def forward(self, embedding, alpha=1.0):
        reversed_emb = GradientReversalFunction.apply(embedding, alpha)
        return self.head(reversed_emb)


class DeepfakeDetector(nn.Module):
    """Full V6 model: three feature branches, cross-attention fusion, AASIST, a binary
    classifier, and (when n_attacks > 1) a gradient-reversed attack discriminator.
    Returns {"logits", "embedding", "da_logits"}."""
    def __init__(self, n_attacks=0):
        super().__init__()
        self.mel_branch = LogMelFrontEnd()
        self.wavlm_branch = WavLMFrontEnd()
        self.raw_branch = RawWaveformEncoder()

        self.fusion = BidirectionalCrossAttentionFusion()
        self.aasist_backend = AASISTBackend(temporal_in_dim=128 + MEL_DIM + RAW_DIM)

        self.classifier = nn.Sequential(
            nn.Linear(EMBEDDING_DIM, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

        self.da_head = (DomainAdversarialHead(EMBEDDING_DIM, n_attacks)
                        if n_attacks > 1 else None)
        self.da_alpha = 0.0  # ramped up during training

    def forward(self, x):
        """x: [B, 64000] -> dict of outputs."""
        x_audio = x.float()

        with torch.amp.autocast('cuda', enabled=False):
            mel_feat = self.mel_branch(x_audio)                # [B, 200, 64]

        wavlm_feat = self.wavlm_branch(x)                     # [B, 200, 128]
        raw_feat = self.raw_branch(x)                          # [B, 200, 64]
        mel_feat = mel_feat.to(wavlm_feat.dtype)

        wavlm_enriched, mel_enriched, _ = self.fusion(wavlm_feat, mel_feat)
        temporal_input = torch.cat([wavlm_enriched, mel_enriched, raw_feat], dim=-1)

        embedding = self.aasist_backend(temporal_input, mel_enriched)
        logits = self.classifier(embedding)
        da_logits = self.da_head(embedding, self.da_alpha) if self.da_head is not None else None

        return {"logits": logits, "embedding": embedding, "da_logits": da_logits}


def compute_da_loss(da_logits, attack_targets, ignore_index=IGNORE_INDEX):
    """Cross-entropy for attack discrimination, ignoring bona fide samples."""
    if da_logits is None:
        return torch.tensor(0.0, requires_grad=False)
    valid = attack_targets != ignore_index
    if not valid.any():
        return torch.tensor(0.0, device=da_logits.device, requires_grad=False)
    return F.cross_entropy(da_logits[valid], attack_targets[valid])


def compute_losses(outputs, labels, attack_targets, ce_criterion):
    """L = L_CE + DA_LAMBDA * L_DA"""
    ce_loss = ce_criterion(outputs["logits"], labels)
    da_loss = compute_da_loss(outputs["da_logits"], attack_targets)
    total = ce_loss + DA_LAMBDA * da_loss
    return total, {"ce": ce_loss, "da": da_loss}


# ============================================================================
# DATASET
# ============================================================================
ATTACK_TO_DA_IDX = {a: i for i, a in enumerate(TRAIN_ATTACKS)}


def _probe_ffmpeg() -> bool:
    """Is torchaudio's FFmpeg backend usable for codec round-trips? Kaggle images
    normally ship FFmpeg; without it, CODEC_AUG_MODE reports the DSP fallback
    instead of silently using a weaker augmentation."""
    try:
        from torchaudio.io import AudioEffector
        probe = torch.zeros(SAMPLE_RATE // 10, 1)
        AudioEffector(format="mp3").apply(probe, SAMPLE_RATE)
        return True
    except Exception:
        return False


HAS_FFMPEG = _probe_ffmpeg()
CODEC_AUG_MODE = "real-codec (ffmpeg)" if HAS_FFMPEG else "DSP approximation (no ffmpeg)"


def resolve_path_column(paths, manifest_parent, base_dir=None):
    """Resolve every path in a manifest's `path` column to an on-disk path.
    Strategy is decided once from a small sample, then applied to the whole column."""
    sample = [p for p in paths.head(20) if p]

    if sample and all(os.path.isabs(p) for p in sample):
        return paths
    if base_dir is not None:
        return paths.map(lambda p: p if os.path.isabs(p) else os.path.join(base_dir, p))

    candidates = [
        lambda p: p,
        lambda p: os.path.join(manifest_parent, p),
        lambda p: os.path.join(os.path.dirname(manifest_parent), p),
    ]
    for fn in candidates:
        if sample and all(os.path.exists(fn(p)) for p in sample):
            return paths.map(lambda p: p if os.path.isabs(p) else fn(p))

    def _resolve_path(p):
        if os.path.isabs(p) or os.path.exists(p):
            return p
        for cand in (os.path.join(manifest_parent, p),
                     os.path.join(os.path.dirname(manifest_parent), p)):
            if os.path.exists(cand):
                return cand
        return p
    return paths.map(_resolve_path)


def build_sampler(df, epoch_size=None):
    """50% real / 50% spoof, with the spoof half spread UNIFORMLY over attack_id."""
    is_real = (df["label"] == 0).values
    n_real = int(is_real.sum())
    n_spoof = len(df) - n_real

    weights = np.zeros(len(df), dtype=np.float64)
    if n_real > 0:
        weights[is_real] = SAMPLER_REAL_SHARE / n_real

    if n_spoof > 0:
        spoof_df = df[~is_real]
        atk = spoof_df["attack_id"].astype(str)
        counts = atk.value_counts()
        n_attacks = len(counts)
        spoof_share = 1.0 - SAMPLER_REAL_SHARE
        weights[~is_real] = atk.map(lambda a: spoof_share / (n_attacks * counts[a])).values

    n = epoch_size or len(df)
    return WeightedRandomSampler(torch.from_numpy(weights), num_samples=n, replacement=True)


def _tile_to_length(wav, target_len, fade_ms=10.0, sr=SAMPLE_RATE):
    """Loop a short clip to target_len with a crossfaded seam, instead of zero-padding."""
    n = wav.shape[0]
    if n <= 0:
        return torch.zeros(target_len, dtype=torch.float32)

    fade = min(int(sr * fade_ms / 1000.0), n // 2)
    if fade > 1:
        t = torch.linspace(0.0, 1.0, fade, dtype=wav.dtype)
        unit = wav.clone()
        unit[-fade:] = wav[-fade:] * (1.0 - t) + wav[:fade] * t
    else:
        unit = wav

    reps = -(-target_len // n)  # ceil division
    return unit.repeat(reps)[:target_len]


def _mulaw_roundtrip(wav):
    """8-bit mu-law companding -- approximates G.711-style telephony quantization."""
    enc = torchaudio.functional.mu_law_encoding(wav.clamp(-1.0, 1.0), 256)
    return torchaudio.functional.mu_law_decoding(enc, 256).to(torch.float32)


def _bandlimit(wav, low_rate, sr=SAMPLE_RATE):
    """Resample down and back up -- removes the top band the way a low-bitrate codec does."""
    down = aF.resample(wav, sr, low_rate)
    return aF.resample(down, low_rate, sr).to(torch.float32)


def _real_codec(wav, fmt, sr=SAMPLE_RATE):
    """True encode-decode round-trip through FFmpeg. Returns None on failure so the
    caller can fall back rather than crash a training run over an augmentation."""
    try:
        from torchaudio.io import AudioEffector
        out = AudioEffector(format=fmt).apply(wav.unsqueeze(1), sr)
        return out.squeeze(1).to(torch.float32)
    except Exception:
        return None


def apply_channel_augment(wav):
    """Channel/codec augmentation, applied during training only. Bridges the gap
    between train/dev (no codec) and eval (11 codecs on ~75% of rows)."""
    if HAS_FFMPEG and random.random() < AUG_CODEC_P:
        out = _real_codec(wav, random.choice(AUG_CODEC_FORMATS))
        if out is not None:
            wav = out[:CLIP_SAMPLES] if out.shape[0] >= CLIP_SAMPLES else _tile_to_length(out, CLIP_SAMPLES)
    elif not HAS_FFMPEG and random.random() < AUG_CODEC_P:
        wav = _bandlimit(wav, random.choice(AUG_BANDLIMIT_RATES))

    if random.random() < AUG_MULAW_P:
        wav = _mulaw_roundtrip(wav)
    if random.random() < AUG_BANDLIMIT_P:
        wav = _bandlimit(wav, random.choice(AUG_BANDLIMIT_RATES))

    if wav.shape[0] != CLIP_SAMPLES:
        wav = _tile_to_length(wav, CLIP_SAMPLES)
    return wav


class AudioDataset(Dataset):
    """Manifest-driven ASVspoof5 dataset. Returns
    (waveform, label, da_target, row_idx). `da_target` is the index of one of the
    8 TRAINING attacks, or IGNORE_INDEX for bona fide rows and any attack the DA
    head was not built over (every dev/eval attack)."""
    def __init__(self, manifest_csv, base_dir=None, train=True, augment=True,
                 multi_window=None, max_windows=4, fraction=1.0):
        super().__init__()
        if not os.path.exists(manifest_csv):
            raise FileNotFoundError(f"Manifest not found: {manifest_csv}")

        full_df = pd.read_csv(manifest_csv, keep_default_na=False)
        manifest_parent = os.path.dirname(os.path.abspath(manifest_csv))
        full_df["path"] = resolve_path_column(full_df["path"], manifest_parent, base_dir)

        if fraction >= 1.0:
            self.df = full_df.reset_index(drop=True)
        else:
            real_df = full_df[full_df["label"] == 0]
            fake_df = full_df[full_df["label"] == 1]
            n = max(int(min(len(real_df), len(fake_df)) * fraction), 1)
            self.df = pd.concat([
                real_df.sample(min(n, len(real_df)), random_state=42),
                fake_df.sample(min(n, len(fake_df)), random_state=42),
            ]).sample(frac=1.0, random_state=42).reset_index(drop=True)

        self.train = train
        self.augment = augment and train
        self.max_windows = max_windows
        self.multi_window = (not train) if multi_window is None else multi_window

        self.items = []
        if self.multi_window and "duration_sec" in self.df.columns:
            durations = pd.to_numeric(self.df["duration_sec"], errors="coerce")
            clip_sec = CLIP_SAMPLES / SAMPLE_RATE
            for i, dur in enumerate(durations):
                n_win = 1
                if pd.notna(dur) and dur > 2 * clip_sec:
                    n_win = min(int(dur // clip_sec), self.max_windows)
                self.items.extend((i, w) for w in range(max(n_win, 1)))
        else:
            self.items = [(i, 0) for i in range(len(self.df))]

    def __len__(self):
        return len(self.items)

    @staticmethod
    def _standardize(data, sr, train, window=0):
        """-> float32 [64000] mono @ 16 kHz."""
        wav = torch.from_numpy(np.asarray(data, dtype=np.float32))
        if wav.dim() > 1:
            wav = wav.mean(dim=-1)
        if sr != SAMPLE_RATE:
            wav = aF.resample(wav, sr, SAMPLE_RATE)

        n = wav.shape[0]
        if n < CLIP_SAMPLES:
            return _tile_to_length(wav, CLIP_SAMPLES)
        if n == CLIP_SAMPLES:
            return wav

        if train:
            start = torch.randint(0, n - CLIP_SAMPLES + 1, (1,)).item()
        elif n <= 2 * CLIP_SAMPLES:
            start = (n - CLIP_SAMPLES) // 2
        else:
            start = min(window * CLIP_SAMPLES, n - CLIP_SAMPLES)
        return wav[start:start + CLIP_SAMPLES]

    def _augment_waveform(self, wav):
        if not self.augment:
            return wav

        if random.random() < AUG_NOISE_P:
            snr_db = random.uniform(*AUG_NOISE_SNR_RANGE)
            noise = torch.randn_like(wav)
            signal_power, noise_power = wav.norm(), noise.norm()
            if noise_power > 1e-8:
                wav = wav + noise * (signal_power / (noise_power * (10 ** (snr_db / 20))))

        if random.random() < AUG_GAIN_P:
            wav = wav * (10 ** (random.uniform(*AUG_GAIN_DB_RANGE) / 20))

        return apply_channel_augment(wav)

    def __getitem__(self, idx):
        row_idx, window = self.items[idx]
        row = self.df.iloc[row_idx]
        label = int(row["label"])
        attack_id = str(row.get("attack_id", ""))

        da_target = IGNORE_INDEX
        if label == 1:
            da_target = ATTACK_TO_DA_IDX.get(attack_id, IGNORE_INDEX)

        try:
            data, sr = sf.read(row["path"], dtype="float32", always_2d=False)
            wav = self._standardize(data, sr, self.train, window)
        except Exception as e:
            print(f"Warning: unreadable file ({row['path']}): {e}")
            wav = torch.zeros(CLIP_SAMPLES, dtype=torch.float32)

        wav = self._augment_waveform(wav)
        if wav.shape[0] != CLIP_SAMPLES:
            wav = _tile_to_length(wav, CLIP_SAMPLES)

        return wav, label, da_target, row_idx

    def attack_ids(self):
        """Per-item attack_id, for the per-attack EER breakdown."""
        col = self.df["attack_id"].astype(str).to_numpy()
        return [col[i] for i, _ in self.items]

    def codec_ids(self):
        """Per-item codec_id, for the per-codec EER breakdown on eval."""
        if "codec_id" not in self.df.columns:
            return ["" for _ in self.items]
        col = self.df["codec_id"].astype(str).to_numpy()
        return [col[i] for i, _ in self.items]

    def n_train_attacks(self):
        """Number of DA-head classes actually present (0 when none, e.g. dev/eval)."""
        present = {a for a in self.df["attack_id"].astype(str) if a in ATTACK_TO_DA_IDX}
        return len(present)


# ============================================================================
# METRICS
# ============================================================================
def compute_eer(labels, scores):
    """Equal Error Rate + the threshold it occurs at."""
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


def per_key_eer(labels, scores, keys, target):
    """EER for one key value (an attack_id or codec_id), scored against ALL real."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    keys = np.asarray(keys, dtype=object)

    keep = (labels == 0) | ((labels == 1) & (keys == target))
    n_spoof = int(((labels == 1) & (keys == target)).sum())
    if n_spoof == 0 or len(np.unique(labels[keep])) < 2:
        return float("nan"), 0
    eer, _ = compute_eer(labels[keep], scores[keep])
    return eer, n_spoof


def per_family_eer(labels, scores, attack_ids, family):
    """EER for one attack family (TTS / CLONE / VC / ADVERSARIAL), vs all real."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    attack_ids = np.asarray(attack_ids, dtype=object)

    in_family = np.array([ATTACK_FAMILY.get(str(a), "") == family for a in attack_ids])
    keep = (labels == 0) | ((labels == 1) & in_family)
    n_spoof = int(((labels == 1) & in_family).sum())
    if n_spoof == 0 or len(np.unique(labels[keep])) < 2:
        return float("nan"), 0
    eer, _ = compute_eer(labels[keep], scores[keep])
    return eer, n_spoof


def breakdown(labels, scores, keys, min_n=1):
    """{key: {"eer", "n"}} over every distinct spoof key present."""
    labels_np = np.asarray(labels)
    keys_np = np.asarray(keys, dtype=object)
    present = sorted({str(k) for k, lb in zip(keys_np, labels_np) if lb == 1 and str(k)})

    out = {}
    for key in present:
        eer, n = per_key_eer(labels, scores, keys, key)
        if n >= min_n:
            out[key] = {"eer": eer, "n": n}
    return out


def aggregate_by_utterance(utt_ids, labels, scores, *parallel):
    """Collapse per-window scores to one score per utterance (mean)."""
    order = defaultdict(list)
    for i, u in enumerate(utt_ids):
        order[u].append(i)

    out_labels, out_scores = [], []
    out_parallel = [[] for _ in parallel]
    for u, idxs in order.items():
        out_scores.append(float(np.mean([scores[i] for i in idxs])))
        out_labels.append(labels[idxs[0]])
        for slot, seq in zip(out_parallel, parallel):
            slot.append(seq[idxs[0]] if seq is not None else "")
    return (out_labels, out_scores, *out_parallel)


def accuracy_at(labels, scores, threshold):
    """(overall, real, spoof) accuracy at a fixed operating point."""
    labels_np = np.asarray(labels)
    preds = (np.asarray(scores) >= threshold).astype(int)
    overall = float((preds == labels_np).mean()) if len(labels_np) else float("nan")

    def side(mask, want):
        n = int(mask.sum())
        return (float(((preds == want) & mask).sum()) / n if n else float("nan"), n)

    real_acc, n_real = side(labels_np == 0, 0)
    spoof_acc, n_spoof = side(labels_np == 1, 1)
    return {"overall": overall, "real": real_acc, "n_real": n_real,
            "spoof": spoof_acc, "n_spoof": n_spoof}


def grad_norm(params):
    """L2 norm of gradients for a parameter group."""
    total = sum(p.grad.data.norm(2).item() ** 2 for p in params if p.grad is not None)
    return total ** 0.5


# ============================================================================
# TRAIN / VALIDATE
# ============================================================================
def collect_trainable_state(model):
    """Trainable params + their buffers only, so the frozen WavLM backbone isn't saved."""
    named_params = dict(model.named_parameters())
    state = {k: v for k, v in model.state_dict().items()
             if k in named_params and named_params[k].requires_grad}

    trainable_modules = {name for name, mod in model.named_modules()
                         if any(p.requires_grad for p in mod.parameters(recurse=False))}
    for name, buf in model.named_buffers():
        parent = name.rsplit(".", 1)[0] if "." in name else ""
        if parent in trainable_modules:
            state[name] = buf
    return state


def train_epoch(model, dataloader, optimizer, scaler, scheduler, ce_criterion,
                device, epoch, clip_params, param_groups_for_logging):
    model.train()
    running_loss, n_batches, n_skipped = 0.0, 0, 0

    # DA alpha ramps 0 -> 1 across DA_RAMP_EPOCHS, advanced per OPTIMIZER STEP.
    steps_per_epoch = max(len(dataloader) // GRAD_ACCUM_STEPS, 1)
    ramp_total = max(DA_RAMP_EPOCHS * steps_per_epoch, 1)
    step_offset = (epoch - 1) * steps_per_epoch

    accum_loss = torch.tensor(0.0, device=device)
    accum_parts = {"ce": 0.0, "da": 0.0}
    accum_count, da_alpha = 0, 0.0

    for batch_idx, (audio, labels, da_targets, _row) in enumerate(dataloader):
        audio = audio.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        da_targets = da_targets.to(device, non_blocking=True)

        # Must be set BEFORE the forward pass: the GRL reads model.da_alpha.
        progress = min((step_offset + n_batches) / ramp_total, 1.0)
        da_alpha = 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0
        model.da_alpha = da_alpha

        with torch.amp.autocast('cuda', enabled=USE_AMP):
            outputs = model(audio)
            loss, parts = compute_losses(outputs, labels, da_targets, ce_criterion)
            loss = loss / GRAD_ACCUM_STEPS

        if not torch.isfinite(loss):
            n_skipped += 1
            print(f"  [warn] epoch {epoch} batch {batch_idx}: non-finite loss, skipped")
            continue

        scaler.scale(loss).backward()
        accum_loss += loss.detach()
        accum_parts["ce"] += parts["ce"].item() / GRAD_ACCUM_STEPS
        accum_parts["da"] += parts["da"].item() / GRAD_ACCUM_STEPS
        accum_count += 1

        if accum_count % GRAD_ACCUM_STEPS == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(clip_params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            step_loss = accum_loss.item()
            running_loss += step_loss
            n_batches += 1

            log = {
                "train/batch_total_loss": step_loss,
                "train/batch_ce_loss": accum_parts["ce"],
                "train/batch_da_loss": accum_parts["da"],
                "train/da_alpha": da_alpha,
                "train/lr_lora": optimizer.param_groups[0]['lr'],
                "epoch_progress": epoch + (batch_idx / max(len(dataloader), 1)),
            }
            if n_batches % 200 == 0:
                for name, params in param_groups_for_logging.items():
                    log[f"grad/{name}"] = grad_norm(params)
                emb = outputs["embedding"].float().detach()
                log["feat/embedding_norm"] = emb.norm(dim=-1).mean().item()
                log["feat/embedding_std"] = emb.std().item()
                # Should FALL toward chance (1/8) as the embedding becomes attack-invariant.
                if outputs["da_logits"] is not None:
                    valid = da_targets != IGNORE_INDEX
                    if valid.any():
                        pred = outputs["da_logits"][valid].argmax(-1)
                        acc = (pred == da_targets[valid]).float().mean().item()
                        log["da/attack_acc"] = acc
                        log["da/attack_confusion"] = 1.0 - acc
            wandb.log(log)

            if n_batches % 50 == 0:
                print(f"Epoch [{epoch}] Step [{n_batches}] Loss: {step_loss:.4f} "
                      f"(CE {accum_parts['ce']:.4f}, DA {accum_parts['da']:.4f}) "
                      f"alpha {da_alpha:.3f}")

            accum_loss = torch.tensor(0.0, device=device)
            accum_parts = {"ce": 0.0, "da": 0.0}

    if n_skipped:
        print(f"  [warn] epoch {epoch}: skipped {n_skipped} non-finite batch(es)")
    return running_loss / max(n_batches, 1)


def validate_epoch(model, dataloader, ce_criterion, device, attack_ids,
                   aggregate=True, label="dev"):
    """Pooled EER plus per-attack and per-family breakdowns."""
    model.eval()
    val_loss, n_batches = 0.0, 0
    all_labels, all_scores, all_rows = [], [], []

    with torch.no_grad():
        for batch_idx, (audio, labels, _da, rows) in enumerate(dataloader):
            audio = audio.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast('cuda', enabled=USE_AMP):
                outputs = model(audio)

            ce_loss = ce_criterion(outputs["logits"], labels)
            if torch.isfinite(ce_loss):
                val_loss += ce_loss.item()
                n_batches += 1

            probs = F.softmax(outputs["logits"].float(), dim=-1)
            all_labels.extend(labels.cpu().numpy())
            all_scores.extend(probs[:, 1].cpu().numpy())
            all_rows.extend(rows.cpu().numpy())

            if batch_idx % 50 == 0:
                print(f"  [{label}] batch [{batch_idx}/{len(dataloader)}]")

    if aggregate:
        agg_labels, agg_scores, agg_attacks = aggregate_by_utterance(
            all_rows, all_labels, all_scores, attack_ids)
    else:
        agg_labels, agg_scores, agg_attacks = all_labels, all_scores, attack_ids

    eer, thresh = compute_eer(agg_labels, agg_scores)
    metrics = {
        "val_loss": val_loss / max(n_batches, 1),
        "eer": eer, "threshold": thresh,
        "n_windows": len(all_labels), "n_utterances": len(agg_labels),
        "per_attack": breakdown(agg_labels, agg_scores, agg_attacks, min_n=1),
        "per_family": {},
    }
    for fam in FAMILY_CLASSES:
        fam_eer, n = per_family_eer(agg_labels, agg_scores, agg_attacks, fam)
        if n:
            metrics["per_family"][fam] = {"eer": fam_eer, "n": n}
    return metrics


def print_dashboard(epoch, train_loss, m):
    print(f"\n{'=' * 70}\nEpoch {epoch} Summary\n{'=' * 70}")
    print(f"Train Loss: {train_loss:.4f} | Val Loss: {m['val_loss']:.4f}")
    print(f"Pooled dev EER: {m['eer'] * 100:.2f}%  (thr {m['threshold']:.4f})   <- selection metric")
    if m["n_windows"] != m["n_utterances"]:
        print(f"  ({m['n_windows']:,} windows aggregated to {m['n_utterances']:,} utterances)")

    if m["per_attack"]:
        print("\n  Per-attack EER (all UNSEEN in training):")
        for atk, info in sorted(m["per_attack"].items()):
            flag = "  [thin]" if info["n"] < MIN_ATTACK_N else ""
            print(f"    {atk:<5}: EER {info['eer'] * 100:6.2f}%   n={info['n']:<6}{flag}")
        eers = [i["eer"] for i in m["per_attack"].values() if not np.isnan(i["eer"])]
        if eers:
            print(f"    {'worst':<5}: EER {max(eers) * 100:6.2f}%   "
                  f"(spread {min(eers) * 100:.2f}-{max(eers) * 100:.2f}%)")

    if m["per_family"]:
        print("\n  Per-family EER:")
        for fam, info in sorted(m["per_family"].items()):
            print(f"    {fam:<12}: EER {info['eer'] * 100:6.2f}%   n={info['n']:,}")
    print(f"{'=' * 70}\n")


def build_optimizer(model):
    """Per-branch learning rates (LoRA lowest, classifier/DA head highest)."""
    groups = {k: [] for k in ["lora", "ssl", "raw", "mel", "cls", "da", "other"]}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "wavlm" in name and "lora" in name:
            groups["lora"].append(param)
        elif "wavlm" in name:
            groups["ssl"].append(param)
        elif "raw_branch" in name or "sinc" in name:
            groups["raw"].append(param)
        elif "mel_branch" in name:
            groups["mel"].append(param)
        elif "classifier" in name:
            groups["cls"].append(param)
        elif "da_head" in name:
            groups["da"].append(param)
        else:
            groups["other"].append(param)

    def split_decay(params, lr, name):
        decay = [p for p in params if p.ndim > 1]
        no_decay = [p for p in params if p.ndim <= 1]
        out = []
        if decay:
            out.append({"params": decay, "lr": lr, "weight_decay": WEIGHT_DECAY, "name": name})
        if no_decay:
            out.append({"params": no_decay, "lr": lr, "weight_decay": 0.0, "name": f"{name}_nodecay"})
        return out

    opt_groups = []
    for key, lr in [("lora", LR_LORA), ("ssl", LR_SSL_HEAD), ("raw", LR_BRANCHES),
                    ("mel", LR_BRANCHES), ("cls", LR_CLASSIFIER), ("da", LR_DA_HEAD),
                    ("other", LR_CLASSIFIER)]:
        opt_groups += split_decay(groups[key], lr, key)

    logging_groups = {"wavlm_lora": groups["lora"], "raw_branch": groups["raw"],
                      "mel_branch": groups["mel"], "classifier": groups["cls"]}
    if groups["da"]:
        logging_groups["da_head"] = groups["da"]
    return torch.optim.AdamW(opt_groups), logging_groups


class _NoOpWandb:
    """Stand-in used when W&B is unavailable, so logging can never kill a run."""
    def __getattr__(self, name):
        return lambda *a, **k: None
    class Artifact:
        def __init__(self, *a, **k): pass
        def add_file(self, *a, **k): pass


def _init_wandb(cfg):
    """Start W&B, falling back to disabled mode and then to a no-op stub.
    Without credentials (or offline) init() raises, and because every later
    wandb.log() would raise too, an unconfigured logger would otherwise take the
    whole training run down with it."""
    global wandb
    try:
        wandb.init(project=WANDB_PROJECT, entity=WANDB_ENTITY, name=WANDB_RUN_NAME, config=cfg)
        return
    except Exception as e:
        print(f"  [warn] W&B unavailable ({type(e).__name__}: {e}); continuing without it.")
    try:
        wandb.init(mode="disabled")
    except Exception:
        wandb = _NoOpWandb()


def _wandb_config(n_attacks, trainable):
    return {
        "num_epochs": NUM_EPOCHS, "batch_size": BATCH_SIZE,
        "grad_accum": GRAD_ACCUM_STEPS, "use_amp": USE_AMP,
        "objective": "generalize from ASVspoof5 A01-A08 to unseen A09-A32",
        "architecture": "WavLM(LoRA)+LogMel+SincRaw -> BiCrossAttn -> HeteroGAT(160) + DA(GRL)",
        "corpus": "ASVspoof5 only", "train_attacks": TRAIN_ATTACKS,
        "da_enabled": DA_ENABLED, "da_lambda": DA_LAMBDA,
        "da_ramp_epochs": DA_RAMP_EPOCHS, "n_attacks": n_attacks,
        "codec_augmentation": CODEC_AUG_MODE,
        "lora_r": LORA_R, "lora_alpha": LORA_ALPHA, "lora_layers": LORA_LAYERS,
        "cross_attn_heads": CROSS_ATTN_HEADS, "gat_hidden": GAT_HIDDEN,
        "embedding_dim": EMBEDDING_DIM, "sample_rate": SAMPLE_RATE,
        "augmentation": {"noise_p": AUG_NOISE_P, "gain_p": AUG_GAIN_P, "codec_p": AUG_CODEC_P},
        "lr": {"lora": LR_LORA, "ssl_head": LR_SSL_HEAD, "branches": LR_BRANCHES,
               "classifier": LR_CLASSIFIER, "da_head": LR_DA_HEAD},
        "trainable_params": trainable,
    }


def run_training_pipeline():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Initializing V6 ASVspoof5 generalization detector on {device} ...")
    print(f"Channel/codec augmentation: {CODEC_AUG_MODE}")
    torch.backends.cudnn.benchmark = True

    if not os.path.exists(TRAIN_MANIFEST):
        raise FileNotFoundError(
            f"{TRAIN_MANIFEST} not found. Build the dataset locally with "
            f"src/v6/build_dataset.py, upload v6_kaggle_export/ as a Kaggle dataset, "
            f"and set TRAIN_MANIFEST/VAL_MANIFEST/EVAL_MANIFEST at the top of this file."
        )

    train_dataset = AudioDataset(TRAIN_MANIFEST, train=True, augment=True)
    n_attacks = train_dataset.n_train_attacks() if DA_ENABLED else 0
    print(f"Training set: {len(train_dataset):,} clips, {n_attacks} attacks for the DA head")
    if DA_ENABLED and n_attacks < 2:
        print("  [warn] fewer than 2 training attacks present -- DA head disabled")

    model = DeepfakeDetector(n_attacks=n_attacks).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Model loaded: {trainable:,} trainable / {total:,} total parameters")

    atk_mix = train_dataset.df[train_dataset.df["label"] == 1]["attack_id"].value_counts()
    for atk, n in atk_mix.sort_index().items():
        print(f"    {atk:<5} {n:>7,}")

    _init_wandb(_wandb_config(n_attacks, trainable))

    ce_criterion = nn.CrossEntropyLoss().to(device)
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
    optimizer, logging_groups = build_optimizer(model)
    clip_params = [p for p in model.parameters() if p.requires_grad]

    sampler = build_sampler(train_dataset.df)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)

    val_dataset = AudioDataset(VAL_MANIFEST, train=False, augment=False)
    val_loader = DataLoader(val_dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True)
    val_attacks = val_dataset.attack_ids()
    print(f"Dev set: {len(val_dataset):,} windows over "
          f"{val_dataset.df['speaker_id'].nunique()} unseen speakers")

    total_steps = NUM_EPOCHS * (len(train_dataset) // (BATCH_SIZE * GRAD_ACCUM_STEPS))
    warmup_steps = int(0.05 * total_steps)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(1e-6 / LR_CLASSIFIER, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_eer = float("inf")
    patience_counter = 0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch} | Training clips: {len(train_dataset):,}")
        t_epoch = time.perf_counter()

        t0 = time.perf_counter()
        train_loss = train_epoch(model, train_loader, optimizer, scaler, scheduler,
                                 ce_criterion, device, epoch, clip_params, logging_groups)
        t_train = time.perf_counter() - t0

        t0 = time.perf_counter()
        m = validate_epoch(model, val_loader, ce_criterion, device, val_attacks, label="dev")
        t_dev = time.perf_counter() - t0
        t_total = time.perf_counter() - t_epoch

        print_dashboard(epoch, train_loss, m)
        print(f"  Timing: train {t_train:.1f}s | dev {t_dev:.1f}s | epoch {t_total:.1f}s")

        log = {
            "epoch": epoch, "train/epoch_loss": train_loss,
            "time/train_sec": t_train, "time/dev_sec": t_dev, "time/epoch_sec": t_total,
            "val/epoch_loss": m["val_loss"], "val/eer": m["eer"],
            "val/threshold": m["threshold"],
        }
        for atk, info in m["per_attack"].items():
            log[f"val/attack_{atk}_eer"] = info["eer"]
        for fam, info in m["per_family"].items():
            log[f"val/family_{fam.lower()}_eer"] = info["eer"]
        eers = [i["eer"] for i in m["per_attack"].values() if not np.isnan(i["eer"])]
        if eers:
            log["val/worst_attack_eer"] = max(eers)
        wandb.log(log)

        if np.isnan(m["eer"]):
            print("Warning: selection metric is NaN, skipping.")
        elif m["eer"] < best_eer:
            best_eer = m["eer"]
            patience_counter = 0
            print(f"New best dev EER: {best_eer * 100:.2f}%. Saving checkpoint ...")

            checkpoint = {
                "epoch": epoch,
                "model_config": {
                    "wavlm_pretrained": WAVLM_PRETRAINED, "lora_r": LORA_R,
                    "lora_alpha": LORA_ALPHA, "lora_target_modules": LORA_TARGET_MODULES,
                    "lora_layers": LORA_LAYERS, "cross_attn_heads": CROSS_ATTN_HEADS,
                    "gat_hidden": GAT_HIDDEN, "embedding_dim": EMBEDDING_DIM,
                    "raw_dim": RAW_DIM, "mel_dim": MEL_DIM, "n_attacks": n_attacks,
                    "da_lambda": DA_LAMBDA if DA_ENABLED else 0.0,
                    "sample_rate": SAMPLE_RATE, "clip_samples": CLIP_SAMPLES,
                    "label_map": {0: "bonafide_real", 1: "spoofed_fake"},
                },
                "model_state_dict": collect_trainable_state(model),
                "ce_optimal_threshold": m["threshold"],
                "dev_eer": m["eer"],
                "dev_per_attack_eer": m["per_attack"],
                "dev_per_family_eer": m["per_family"],
                "selection_metric": "pooled dev EER (ASVspoof5 A09-A16, unseen)",
                "corpus": "ASVspoof5 only",
                "train_attacks": TRAIN_ATTACKS,
                "codec_augmentation": CODEC_AUG_MODE,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
            }
            torch.save(checkpoint, OUTPUT_CHECKPOINT)

            artifact = wandb.Artifact(
                name="detector-best-v6", type="model",
                description=f"Best V6 ASVspoof5 generalization detector (Epoch {epoch})",
                metadata={"epoch": epoch, "dev_eer": m["eer"]},
            )
            artifact.add_file(OUTPUT_CHECKPOINT)
            wandb.log_artifact(artifact)
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"\nEarly stopping: no improvement for {EARLY_STOP_PATIENCE} epochs.")
                break

    print("\nTraining complete.")
    print(f"Best dev EER (A09-A16, unseen attacks/speakers): {best_eer * 100:.2f}% "
          f"-> {OUTPUT_CHECKPOINT}")
    print("Score the held-out eval partition (A17-A32) with src/v6/evaluate.py --")
    print("that set has not been read during training and should be scored exactly once.")
    wandb.finish()


if __name__ == "__main__":
    run_training_pipeline()
