"""
V3: Clone-Aware Multi-Branch Telephony-Agnostic Audio Deepfake Detector.

V2 detects TTS well but misses voice-conversion / cloning attacks. V3 keeps V2's
general anti-spoofing engine intact (WavLM+LoRA -> LFCC -> bidirectional
cross-attention -> heterogeneous AASIST graph) and adds a CLONE-SPECIALIST path
(frozen ECAPA speaker consistency + prosody + raw waveform), combined by a
learned gate.

    GENERAL SPOOF PATH  (AASIST, 160-D)  ---.
                                             >--- gated fusion ---> 160-D
    CLONE SPECIALIST    (ECAPA/F0/raw, 128-D)-'

The victory condition is a large drop in VC-EER and CLONE-EER without hurting
TTS-EER. Checkpoints are still selected on overall CE-EER so the model cannot
trade away TTS to win on one family, but val/vc_eer and val/clone_eer are the
numbers that say whether V3 actually worked.

VC is evaluated at three separate levels and never collapsed into one number:
    vc_dev          A13+A15  unseen speakers, generators SEEN in training
    unseen_vc_test  A16 only unseen speakers + unseen generator + unseen utts
    external ASV5   A24/A25/A26, fully outside all model development

INPUT: 16 kHz mono, 4 seconds, 64000 samples. NO telephony filtering, NO mu-law.
Channel robustness is deliberately deferred to a later augmentation stage so that
intrinsic TTS/VC artifacts can be solved first.

Data comes from v3_manifests/ -- run `python build_v3_manifest.py` first.
"""

import os
import math
import time
from collections import defaultdict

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

try:
    import wandb
    _HAS_WANDB = True
except ImportError:
    # wandb is only needed for the real training run (it is installed in the
    # Kaggle/Colab environment). Falling back to a no-op shim keeps --self-test
    # and any offline import of this module working.
    _HAS_WANDB = False

    class _WandbStub:
        def __getattr__(self, name):
            def _noop(*args, **kwargs):
                return None
            return _noop

        class Artifact:  # noqa: D106 - stub
            def __init__(self, *args, **kwargs):
                pass

            def add_file(self, *args, **kwargs):
                return None

    wandb = _WandbStub()

WANDB_PROJECT = "telephony-deepfake-detector"
WANDB_RUN_NAME = "v3-clone-aware-raw16k"

# wandb.login(key=WB_KEY)

# Path to the folder produced by build_v3_dataset.py (local) or
# export_v3_dataset_for_kaggle.py (Kaggle upload).
#   - Local (repo root):  "v3_dataset/manifests"
#   - Kaggle example:     "/kaggle/input/<your-dataset-slug>/manifests"
DATASET_DIR = "v3_dataset/manifests"
VAL_MANIFEST = "v3_dataset/manifests/dev_manifest.csv"
# Diagnostic sets built by build_v3_dataset.py. VC evaluation is deliberately
# reported at three separate levels and never collapsed into one "VC-EER":
#   vc_dev          A13+A15  unseen speakers, generators SEEN in training
#   unseen_vc_test  A16 only unseen speakers + unseen generator + unseen utterances
#   external ASV5   A24/A25/A26, fully outside all model development
VC_DEV_MANIFEST = "v3_dataset/manifests/vc_dev_manifest.csv"
CLONE_DEV_MANIFEST = "v3_dataset/manifests/clone_dev_manifest.csv"
UNSEEN_VC_TEST_MANIFEST = "v3_dataset/manifests/unseen_vc_test.csv"
OUTPUT_CHECKPOINT = "best_clone_aware_detector_v3.pth"
NUM_EPOCHS = 16
ACTIVE_EPOCHS = list(range(1, 17))
BATCH_SIZE = 32
NUM_WORKERS = 4
USE_AMP = True
EPOCH_FRACTION = 1.0
VAL_FRACTION = 1.0

# --- Evaluation budget ---
# Uncapped, one epoch's evaluation (dev + vc_dev + clone_dev = 277,223 windows)
# costs ~2.9x the training epoch it follows. Worse, dev_manifest is 83% CODEC
# (172,339 of 208,313 spoof rows) against only 11,340 VC and 1,954 CLONE, so
# most of that compute went to the least interesting family while the
# north-star one was a rounding error. These caps rebalance it and cut the pass
# to ~18,600 windows. Sampling is seeded and happens once, so every epoch scores
# the IDENTICAL subset -- the residual sampling error is a systematic bias shared
# by every epoch, not per-epoch jitter, so trends stay readable even though each
# family is measured on fewer rows. Absolute headline numbers should come from
# the uncapped FULL_EVAL_EPOCHS pass instead.
#
# The "" key is not a placeholder: 3,908 dev rows carry a BLANK attack_type
# (they are ASVspoof A09/A10). Without it they fall through to EVAL_CAP_DEFAULT
# and are taken whole -- 23% of the budget spent on rows that feed no per-family
# EER and no macro-EER, only the overall CE-EER we no longer select on.
# CLONE stays high on purpose: dev holds just 1,954 CLONE rows, so it is always
# taken whole and the cap never binds.
DEV_EVAL_CAPS = {"real": 3_000, "TTS": 1_000, "CLONE": 4_000,
                 "VC": 2_000, "CODEC": 1_000, "ADVERSARIAL": 1_000,
                 "": 1_000}
# vc_dev / clone_dev are single-family diagnostics and need far fewer rows.
DIAG_EVAL_CAPS = {"real": 1_000, "TTS": 1_000, "CLONE": 1_000,
                  "VC": 1_000, "CODEC": 1_000, "ADVERSARIAL": 1_000,
                  "": 1_000}
EVAL_CAP_DEFAULT = 4_000        # spoof rows with an unknown attack_type
# Forward-only under no_grad, so this fits far more than the training batch.
# Measured ~900 MB at 64, so 128 sits near 1.5-2 GB against a 15 GiB T4. 256 is
# the next knob if eval throughput still matters -- left conservative because an
# OOM twelve epochs into an unattended run is expensive.
EVAL_BATCH_SIZE = 128
MIN_FAMILY_N = 200              # below this, a family is left out of macro-EER
FULL_EVAL_EPOCHS = {NUM_EPOCHS}  # uncapped, report-only pass on the last epoch

# --- Audio contract (spec 2) ---
SAMPLE_RATE = 16000
CLIP_SAMPLES = 64000          # 4 seconds
N_FRAMES = 200                # 20 ms hop -- matches LFCC and WavLM frame rates

# --- V2 architecture hyperparameters (carried over unchanged) ---
WAVLM_PRETRAINED = "microsoft/wavlm-base-plus"
LORA_R = 8
LORA_ALPHA = 16
LORA_TARGET_MODULES = ["q_proj", "v_proj"]
LORA_LAYERS = [6, 7, 8, 9, 10, 11]

CROSS_ATTN_HEADS = 8
GAT_HIDDEN = 128
EMBEDDING_DIM = 160
OC_ALPHA = 20.0

# --- V3 additions ---
RAW_DIM = 64                  # raw waveform encoder output width
PROSODY_DIM = 64              # prosody encoder output width
ECAPA_DIM = 192               # ECAPA-TDNN speaker embedding width
CLONE_DIM = 128               # clone-specialist embedding width
N_ECAPA_CHUNKS = 4            # 4 x 1-second chunks
CONSISTENCY_DIM = 32          # projected speaker-consistency feature width
ECAPA_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"

# --- Attack-type taxonomy (5-class) ---
# CLONE is split out from TTS deliberately: ASVspoof5's training partition is
# 163,560 clips of *zero-shot voice cloning TTS* (verified against arXiv
# 2502.08857 -- "all forms of zero-shot voice cloning TTS"), which is the modern
# cloning threat this model exists to catch. Filing it as plain "TTS" would hide
# the single largest clone-training resource available.
ATTACK_CLASSES = ["TTS", "CLONE", "VC", "CODEC", "ADVERSARIAL"]
ATTACK_TO_IDX = {name: i for i, name in enumerate(ATTACK_CLASSES)}
N_ATTACK_CLASSES = len(ATTACK_CLASSES)
IGNORE_INDEX = -100

# ADVERSARIAL (Malafide/Malacopula) appears ONLY in ASVspoof5 eval and is never
# trained. The 5th logit exists for taxonomy compatibility and evaluation
# metadata; the head is supervised on the four classes below only, so adversarial
# classification accuracy is neither reported nor claimed.
TRAINED_ATTACK_CLASSES = ["TTS", "CLONE", "VC", "CODEC"]
TRAINED_ATTACK_IDX = {ATTACK_TO_IDX[c] for c in TRAINED_ATTACK_CLASSES}

# ASVspoof5 attacks worth a per-attack EER breakdown, so we can see whether the
# model generalizes ACROSS VC systems rather than succeeding on one of them.
REPORT_ATTACK_IDS = ["A13", "A15", "A16", "A24", "A25", "A26"]

# --- Loss weights (spec 21/22) ---
W_OC = 0.5
W_CLONE = 0.2
W_ATTACK = 0.1


# ============================================================================
# 1. CONSTRAINED LFCC FRONT-END (Spectral Branch) -- unchanged from V2
# ============================================================================
class LFCCFrontEnd(nn.Module):
    """
    Extracts 0-4 kHz spectral features via LFCC (Static + Delta + Delta-Delta)
    and downsamples the temporal dimension from 400 to 200 frames.

    V3 NOTE: unlike V2, the input audio is NOT telephony-filtered. The 300-4000 Hz
    LFCC band is kept as-is because it is where most vocoder/synthesis artifacts
    live; the full-band information is still available to the raw branch.
    """
    def __init__(self, sample_rate=SAMPLE_RATE, n_filter=60, n_lfcc=20, f_min=300.0, f_max=4000.0):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_lfcc = n_lfcc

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

        # Conv1d in_channels is 3 * n_lfcc (static + delta + delta-delta), which
        # happens to equal n_filter=60. Derive it so changing n_lfcc stays correct.
        self.downsampler = nn.Sequential(
            nn.Conv1d(in_channels=3 * n_lfcc, out_channels=64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=64),
            nn.GELU()
        )

    def forward(self, x):
        static = self.lfcc_transform(x)
        delta = aF.compute_deltas(static)
        delta_delta = aF.compute_deltas(delta)

        lfcc_feat = torch.cat([static, delta, delta_delta], dim=1)  # [B, 60, F]

        # Force exactly 400 frames so the stride-2 conv yields exactly 200.
        if lfcc_feat.shape[-1] > 2 * N_FRAMES:
            lfcc_feat = lfcc_feat[:, :, :2 * N_FRAMES]
        elif lfcc_feat.shape[-1] < 2 * N_FRAMES:
            lfcc_feat = F.pad(lfcc_feat, (0, 2 * N_FRAMES - lfcc_feat.shape[-1]))

        aligned_lfcc = self.downsampler(lfcc_feat)   # [B, 64, 200]
        return aligned_lfcc.transpose(1, 2)          # [B, 200, 64]


# ============================================================================
# 2. WavLM FRONT-END
# ============================================================================
class WavLMFrontEnd(nn.Module):
    """WavLM-base-plus with a frozen backbone and LoRA adapters on layers 6-11.

    V3 CHANGE (spec 37): V2's `x.requires_grad_(True)` hack is REMOVED. It mutated
    the caller's tensor in place, which (a) allocated an 8 MB `.grad` on the input
    batch every step that nothing ever freed, and (b) made every branch running
    after this one receive a requires_grad tensor and build autograd graphs through
    DSP code. LoRA parameters already provide the trainable path.
    """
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
        outputs = self.wavlm(x, output_hidden_states=True)
        hidden_states = outputs.hidden_states

        norm_weights = F.softmax(self.layer_weights, dim=0)

        weighted_representation = 0
        for state, weight in zip(hidden_states, norm_weights):
            weighted_representation = weighted_representation + (state * weight)

        if weighted_representation.shape[1] != N_FRAMES:
            weighted_representation = weighted_representation.transpose(1, 2)
            weighted_representation = F.interpolate(
                weighted_representation, size=N_FRAMES, mode='linear', align_corners=False
            ).transpose(1, 2)

        return self.compressor(weighted_representation)  # [B, 200, 128]


# ============================================================================
# 3. RAW WAVEFORM ARTIFACT ENCODER (V3, RawNet2-inspired)
# ============================================================================
class RawResidualBlock(nn.Module):
    """Residual block with GroupNorm + LeakyReLU and a 2x temporal downsample.

    GroupNorm (not BatchNorm1d) is deliberate: the checkpoint saver persists only
    entries present in named_parameters(), so BatchNorm running statistics --
    which are buffers, not parameters -- would be silently dropped and reload as
    mean 0 / var 1. GroupNorm is also batch_size=1 safe, matching V2's LFCC choice.
    """
    def __init__(self, channels, pool=2, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(num_groups=8, num_channels=channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(num_groups=8, num_channels=channels)
        self.act = nn.LeakyReLU(0.2)
        self.drop = nn.Dropout(p=dropout)
        self.pool = nn.MaxPool1d(pool) if pool > 1 else nn.Identity()

    def forward(self, x):
        residual = x
        out = self.act(self.norm1(self.conv1(x)))
        out = self.drop(out)
        out = self.norm2(self.conv2(out))
        out = self.act(out + residual)
        return self.pool(out)


class RawWaveformEncoder(nn.Module):
    """Lightweight raw-waveform encoder: [B, 64000] -> [B, 200, 64].

    Motivation (spec 5/6): WavLM and LFCC are both transformed representations.
    A raw-signal view can expose phase discontinuities, harmonic irregularity and
    excitation artifacts that survive neither transform -- cues that matter
    disproportionately for voice conversion.

    Two deliberate deviations from the literal spec, both documented:

    1. Stem kernel is 25, not 7. At 16 kHz a 7-sample kernel spans 0.44 ms and
       resolves essentially nothing spectrally; RawNet2 uses SincConv with kernel
       ~251 for exactly this reason. 25 is a compromise that stays cheap.

    2. Pooling is applied IMMEDIATELY after the stem rather than only at the end.
       Taken literally the spec leaves 3 residual blocks running at 32000
       timesteps, costing ~2.6 GB of activations at batch 32 (fp16) on top of
       WavLM and the H-GAT. Pooling after the stem cuts that to ~0.87 GB. The
       spec's own instruction that this branch be "intentionally small" is the
       tie-breaker.

    Downsample path: 64000 -> 32000 -> 8000 -> 4000 -> 2000 -> 1000 -> 500 -> 200
    """
    def __init__(self, out_dim=RAW_DIM, n_frames=N_FRAMES):
        super().__init__()
        self.n_frames = n_frames

        self.stem = nn.Sequential(
            nn.Conv1d(1, out_dim, kernel_size=25, stride=2, padding=12, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=out_dim),
            nn.LeakyReLU(0.2),
            nn.MaxPool1d(4),  # placed here, not later -- see class docstring
        )

        self.blocks = nn.Sequential(
            RawResidualBlock(out_dim, pool=2),
            RawResidualBlock(out_dim, pool=2),
            RawResidualBlock(out_dim, pool=2),
        )

        self.head = nn.Sequential(
            nn.Conv1d(out_dim, out_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=out_dim),
            nn.LeakyReLU(0.2),
        )

    def forward(self, x):
        # x: [B, 64000]
        h = x.unsqueeze(1)          # [B, 1, 64000]
        h = self.stem(h)            # [B, 64, 8000]
        h = self.blocks(h)          # [B, 64, 1000]
        h = self.head(h)            # [B, 64, 500]

        # Linear interpolation (not AdaptiveAvgPool) so every output frame is
        # produced identically; adaptive pooling from 500 to 200 gives uneven bins.
        h = F.interpolate(h, size=self.n_frames, mode='linear', align_corners=False)
        return h.transpose(1, 2)    # [B, 200, 64]


# ============================================================================
# 4. PROSODY EXTRACTOR + ENCODER (V3)
# ============================================================================
class ProsodyExtractor(nn.Module):
    """Frame-wise log-F0, log-energy and voicing probability: [B,64000] -> [B,200,3].

    Non-differentiable by construction (argmax over lags), so the whole thing runs
    under no_grad; only the encoder that consumes it is trained.

    F0 is estimated by normalized autocorrelation computed via FFT. Materializing
    the lag tensor directly would be [B,200,281,640] = ~4.6 GB at batch 32; the
    rfft -> |X|^2 -> irfft route needs ~65 MB.

    Numerical guards matter here because all-zero frames are reachable in practice
    (the dataset returns zeros for unreadable files):
      - per-frame mean removal, else DC dominates the autocorrelation peak
      - r0.clamp_min(eps) before normalizing, else 0/0 -> NaN
      - log(x + eps) everywhere, else silence -> -inf -> NaN through LayerNorm
      - clamp BEFORE the log and select with torch.where AFTER, so no -inf is ever
        created in the first place
    """
    def __init__(self, sample_rate=SAMPLE_RATE, n_frames=N_FRAMES,
                 f_min=50.0, f_max=400.0, eps=1e-8):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_frames = n_frames
        self.eps = eps

        self.frame_len = 2 * (CLIP_SAMPLES // n_frames)   # 640 samples (40 ms)
        self.hop = CLIP_SAMPLES // n_frames               # 320 samples (20 ms)

        # Physical lag search range (400 Hz -> 40 samples, 50 Hz -> 320 samples)
        self.min_lag = int(sample_rate / f_max)
        self.max_lag = int(sample_rate / f_min)

    @torch.no_grad()
    def forward(self, x):
        # x: [B, 64000] float32
        B = x.shape[0]
        eps = self.eps

        # --- Frame the signal: [B, n_frames, frame_len] ---
        padded = F.pad(x, (0, self.frame_len), mode='constant', value=0.0)
        frames = padded.unfold(dimension=1, size=self.frame_len, step=self.hop)
        frames = frames[:, :self.n_frames, :].contiguous()

        # --- Energy (computed on the raw frame, before mean removal) ---
        energy = frames.pow(2).mean(dim=-1)                  # [B, T]
        log_energy = torch.log(energy.clamp_min(eps))

        # --- Remove DC so it does not dominate the autocorrelation peak ---
        centered = frames - frames.mean(dim=-1, keepdim=True)

        # --- Autocorrelation via FFT (Wiener-Khinchin) ---
        n_fft = 2 * self.frame_len
        spec = torch.fft.rfft(centered, n=n_fft, dim=-1)
        power = spec.real.pow(2) + spec.imag.pow(2)
        autocorr = torch.fft.irfft(power, n=n_fft, dim=-1)   # [B, T, n_fft]

        r0 = autocorr[..., :1].clamp_min(eps)                # zero-lag energy
        normalized = autocorr / r0                           # in [-1, 1]

        # --- Search only the physically plausible lag range ---
        hi = min(self.max_lag + 1, normalized.shape[-1])
        lag_window = normalized[..., self.min_lag:hi]        # [B, T, L]

        peak_val, peak_idx = lag_window.max(dim=-1)
        lag = (peak_idx + self.min_lag).to(x.dtype)

        # Voicing probability: normalized autocorrelation peak, clipped to [0,1]
        voicing = peak_val.clamp(0.0, 1.0)

        # --- F0 with the -inf trap avoided: clamp first, select after ---
        f0 = self.sample_rate / lag.clamp_min(1.0)
        log_f0 = torch.log(f0.clamp_min(eps))

        # Frames that are silent or unvoiced get log_f0 = 0 (a neutral value the
        # encoder can learn to read alongside voicing~0), never -inf.
        voiced_mask = (voicing > 0.3) & (energy > eps)
        log_f0 = torch.where(voiced_mask, log_f0, torch.zeros_like(log_f0))

        out = torch.stack([log_f0, log_energy, voicing], dim=-1)  # [B, T, 3]
        return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class ProsodyEncoder(nn.Module):
    """[B, 200, 3] -> [B, 200, 64] (spec 16)."""
    def __init__(self, out_dim=PROSODY_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, out_dim),
        )

    def forward(self, prosody_feats):
        return self.net(prosody_feats)


# ============================================================================
# 5. BIDIRECTIONAL CROSS-ATTENTION FUSION -- unchanged from V2
# ============================================================================
class BidirectionalCrossAttentionFusion(nn.Module):
    """
    Bidirectional Multi-Head Cross-Attention with Pre-Norm residual connections.

    Direction 1 (LFCC -> WavLM):  WavLM queries LFCC for spectral evidence
    Direction 2 (WavLM -> LFCC):  LFCC queries WavLM for acoustic context
    """
    def __init__(self, wavlm_dim=128, lfcc_dim=64, num_heads=CROSS_ATTN_HEADS):
        super().__init__()
        self.wavlm_dim = wavlm_dim
        self.lfcc_dim = lfcc_dim

        # --- Direction 1: WavLM <- LFCC ---
        self.w2l_k_proj = nn.Linear(lfcc_dim, wavlm_dim)
        self.w2l_v_proj = nn.Linear(lfcc_dim, wavlm_dim)
        self.w2l_attn = nn.MultiheadAttention(
            embed_dim=wavlm_dim, num_heads=num_heads, batch_first=True
        )

        # --- Direction 2: LFCC <- WavLM ---
        self.l2w_k_proj = nn.Linear(wavlm_dim, lfcc_dim)
        self.l2w_v_proj = nn.Linear(wavlm_dim, lfcc_dim)
        self.l2w_attn = nn.MultiheadAttention(
            embed_dim=lfcc_dim, num_heads=4, batch_first=True
        )

        self.ln_wavlm = nn.LayerNorm(wavlm_dim)
        self.ln_lfcc = nn.LayerNorm(lfcc_dim)

    def forward(self, wavlm_tensor, lfcc_tensor):
        """
        Returns:
            wavlm_enriched: [B, T, 128]
            lfcc_enriched:  [B, T, 64]
            fused:          [B, T, 192]
        """
        wavlm_normed = self.ln_wavlm(wavlm_tensor)
        lfcc_normed = self.ln_lfcc(lfcc_tensor)

        k1 = self.w2l_k_proj(lfcc_normed)
        v1 = self.w2l_v_proj(lfcc_normed)
        attn_out_w, _ = self.w2l_attn(query=wavlm_normed, key=k1, value=v1)
        wavlm_enriched = wavlm_tensor + attn_out_w

        k2 = self.l2w_k_proj(wavlm_normed)
        v2 = self.l2w_v_proj(wavlm_normed)
        attn_out_l, _ = self.l2w_attn(query=lfcc_normed, key=k2, value=v2)
        lfcc_enriched = lfcc_tensor + attn_out_l

        fused = torch.cat([wavlm_enriched, lfcc_enriched], dim=-1)
        return wavlm_enriched, lfcc_enriched, fused


# ============================================================================
# 6. HETEROGENEOUS AASIST-STYLE GRAPH BACKEND -- unchanged from V2
# ============================================================================
class GraphPool(nn.Module):
    """Top-K attention-based graph pooling (from official AASIST)."""
    def __init__(self, k: float, in_dim: int, dropout: float = 0.3):
        super().__init__()
        self.k = k
        self.sigmoid = nn.Sigmoid()
        self.proj = nn.Linear(in_dim, 1)
        self.drop = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

    def forward(self, h):
        """h: [B, N, D] -> [B, N', D] where N' = max(int(N * k), 1)"""
        Z = self.drop(h)
        weights = self.proj(Z)
        scores = self.sigmoid(weights)

        _, n_nodes, n_feat = h.size()
        n_keep = max(int(n_nodes * self.k), 1)

        _, idx = torch.topk(scores, n_keep, dim=1)
        idx = idx.expand(-1, -1, n_feat)

        h = h * scores
        h = torch.gather(h, 1, idx)
        return h


class HeterogeneousGraphAttentionLayer(nn.Module):
    """Heterogeneous Graph Attention Layer for temporal-spectral interaction.

    Models four interaction patterns with separate parameterizations:
    T->T, S->S, T->S, S->T, plus a learnable master node updated by attention
    over all nodes.

    NOTE: in_dim must equal out_dim -- the master node is broadcast with
    expand_as() against the node tensor, and hgat2 consumes hgat1's master output.
    """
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

        x = torch.cat([t, s], dim=1)
        x = self.input_drop(x)

        t_part = x[:, :Nt, :]
        s_part = x[:, Nt:, :]

        tt_left = self.attn_tt_left(t_part)
        tt_right = self.attn_tt_right(t_part)
        att_tt = self.leaky_relu(tt_left + tt_right.transpose(1, 2))

        ss_left = self.attn_ss_left(s_part)
        ss_right = self.attn_ss_right(s_part)
        att_ss = self.leaky_relu(ss_left + ss_right.transpose(1, 2))

        ts_left = self.attn_cross_left(t_part)
        ts_right = self.attn_cross_right(s_part)
        att_ts = self.leaky_relu(ts_left + ts_right.transpose(1, 2))

        st_left = self.attn_cross_left(s_part)
        st_right = self.attn_cross_right(t_part)
        att_st = self.leaky_relu(st_left + st_right.transpose(1, 2))

        att_top = torch.cat([att_tt, att_ts], dim=2)
        att_bot = torch.cat([att_st, att_ss], dim=2)
        att_full = torch.cat([att_top, att_bot], dim=1)
        att_full = F.softmax(att_full, dim=-1)

        x_att = torch.bmm(att_full, x)
        x_att = self.proj_with_att(x_att)
        x_res = self.proj_without_att(x)
        x_out = x_att + x_res

        x_out = self.norm(x_out)
        x_out = self.act(x_out)

        master_expanded = master.expand_as(x)
        master_att = x * master_expanded
        master_att = torch.tanh(self.master_attn_proj(master_att))
        master_att = torch.matmul(master_att, self.master_attn_weight)
        master_att = F.softmax(master_att, dim=1)

        master_with_att = self.proj_master_with_att(
            torch.matmul(master_att.transpose(1, 2), x)
        )
        master_without_att = self.proj_master_without_att(master)
        master_out = master_with_att + master_without_att

        t_out = x_out[:, :Nt, :]
        s_out = x_out[:, Nt:, :]

        return t_out, s_out, master_out


class AASISTBackendV3(nn.Module):
    """AASIST-style heterogeneous graph backend.

    V3 CHANGE: temporal nodes are built from a 256-D input --
    concat(wavlm_enriched 128, lfcc_enriched 64, raw 64) -- instead of V2's 192-D,
    so the graph also sees raw-waveform evidence. Spectral nodes are unchanged.

    GraphPool and the readout are node-count agnostic, so the 200 -> 140 -> 70
    node schedule needs no other changes.
    """
    def __init__(self, temporal_in_dim=256, lfcc_enriched_dim=64,
                 gat_dim=GAT_HIDDEN, embedding_dim=EMBEDDING_DIM):
        super().__init__()

        self.temporal_proj = nn.Sequential(
            nn.Linear(temporal_in_dim, gat_dim),
            nn.LayerNorm(gat_dim),
            nn.GELU()
        )
        self.spectral_proj = nn.Sequential(
            nn.Linear(lfcc_enriched_dim, gat_dim),
            nn.LayerNorm(gat_dim),
            nn.GELU()
        )

        self.master = nn.Parameter(torch.randn(1, 1, gat_dim))
        nn.init.xavier_normal_(self.master)

        self.hgat1 = HeterogeneousGraphAttentionLayer(gat_dim, gat_dim)
        self.hgat2 = HeterogeneousGraphAttentionLayer(gat_dim, gat_dim)

        self.pool_t1 = GraphPool(k=0.7, in_dim=gat_dim)
        self.pool_s1 = GraphPool(k=0.7, in_dim=gat_dim)
        self.pool_t2 = GraphPool(k=0.5, in_dim=gat_dim)
        self.pool_s2 = GraphPool(k=0.5, in_dim=gat_dim)

        self.readout = nn.Sequential(
            nn.Linear(gat_dim * 5, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU()
        )

    def forward(self, temporal_input, lfcc_enriched):
        """
        Args:
            temporal_input: [B, T, 256]
            lfcc_enriched:  [B, T, 64]
        Returns:
            embedding: [B, 160]
        """
        t_nodes = self.temporal_proj(temporal_input)
        s_nodes = self.spectral_proj(lfcc_enriched)

        assert t_nodes.shape[-1] == GAT_HIDDEN, f"t_nodes {t_nodes.shape}"
        assert s_nodes.shape[-1] == GAT_HIDDEN, f"s_nodes {s_nodes.shape}"

        B = temporal_input.size(0)
        master = self.master.expand(B, -1, -1)

        t_nodes, s_nodes, master = self.hgat1(t_nodes, s_nodes, master)
        t_nodes = self.pool_t1(t_nodes)
        s_nodes = self.pool_s1(s_nodes)

        t_nodes, s_nodes, master = self.hgat2(t_nodes, s_nodes, master)
        t_nodes = self.pool_t2(t_nodes)
        s_nodes = self.pool_s2(s_nodes)

        t_max, _ = torch.max(t_nodes, dim=1)
        t_mean = torch.mean(t_nodes, dim=1)
        s_max, _ = torch.max(s_nodes, dim=1)
        s_mean = torch.mean(s_nodes, dim=1)
        master_squeeze = master.squeeze(1)

        concat = torch.cat([t_max, t_mean, s_max, s_mean, master_squeeze], dim=-1)
        return self.readout(concat)


# ============================================================================
# 7. CLONE SPECIALIST BRANCH (V3)
# ============================================================================
class ECAPASpeakerEncoder(nn.Module):
    """Frozen SpeechBrain ECAPA-TDNN wrapper: [B, 64000] -> [B, 4, 192].

    The audio is split into 4 x 1-second chunks and each is embedded separately.
    A single utterance-level embedding would be useless here -- the point is to
    inspect whether speaker identity stays CONSISTENT across the utterance, which
    is one of the few cues that survives a high-quality voice conversion.

    CRITICAL IMPLEMENTATION NOTE
    ----------------------------
    The SpeechBrain EncoderClassifier is stored OUTSIDE the nn.Module registry via
    object.__setattr__. It is an nn.Module subclass, so a plain assignment would
    register it and cause four separate problems:

      1. model.train() would recurse into it and flip its BatchNorm layers back to
         training mode. BatchNorm mutates running_mean/running_var in train mode
         EVEN UNDER torch.no_grad() -- no_grad stops gradients, not buffer writes.
         Measured drift: L2 5.85 after only 5 batches. The "frozen" speaker encoder
         would silently rot over an epoch and take the clone embeddings with it.
      2. Its ~20M parameters would appear in model.parameters() and land in the
         optimizer.
      3. Its parameters and buffers would be written into every checkpoint.
      4. model.to(device) would move its weights but NOT update the plain-Python
         `Pretrained.device` attribute, producing either a silent per-batch CPU
         round-trip or a device-mismatch crash.

    The cost of hiding it is that device placement becomes our responsibility --
    see `set_device()`, which must be called after any model.to().
    """
    def __init__(self, source=ECAPA_SOURCE, device="cpu", savedir=None):
        super().__init__()
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:
            try:
                from speechbrain.pretrained import EncoderClassifier  # older speechbrain
            except ImportError as e:
                raise RuntimeError(
                    "The V3 clone branch requires SpeechBrain for the frozen ECAPA-TDNN "
                    "speaker encoder. Install it with `pip install speechbrain` "
                    "(or `uv add speechbrain`). "
                    f"Original ImportError: {e}"
                ) from e

        savedir = savedir or os.path.join("pretrained_models", "spkrec-ecapa-voxceleb")
        self._source = source
        self._savedir = savedir
        # from_hparams is the only supported constructor, so keep a handle on it
        # for the per-device copies built later (see `_encoder_for`).
        object.__setattr__(self, "_encoder_cls", EncoderClassifier)

        encoder = self._build_encoder(device)

        # Bypass nn.Module.__setattr__ so this never enters _modules.
        object.__setattr__(self, "_ecapa", encoder)
        # Device-keyed registry rather than one hidden encoder. Training is
        # currently single-GPU, so this holds exactly one entry -- but it is what
        # makes the module correct if DataParallel is ever re-enabled: DP
        # replicates via a SHALLOW __dict__.copy(), so a single hidden encoder
        # would be shared by every replica and pinned to cuda:0, silently
        # serializing all ECAPA compute onto one GPU. The dict being shared by
        # reference is the desired behaviour there: a replica's lazily-built
        # encoder persists and is reused.
        object.__setattr__(self, "_ecapa_by_device", {str(torch.device(device)): encoder})
        self._device = torch.device(device)

    def _build_encoder(self, device):
        """Construct a frozen ECAPA on `device`, asserting it really is frozen."""
        encoder = self._encoder_cls.from_hparams(
            source=self._source,
            savedir=self._savedir,
            run_opts={"device": str(device)},
        )

        # Belt-and-braces: from_hparams defaults freeze_params=True, but assert it
        # rather than trusting the default across speechbrain versions.
        for p in encoder.parameters():
            p.requires_grad = False
        encoder.eval()

        n_trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
        assert n_trainable == 0, f"ECAPA must be fully frozen, found {n_trainable} trainable params"
        return encoder

    def _encoder_for(self, device):
        """The frozen ECAPA that lives on `device`, building it on first use.

        Rebuilt with from_hparams rather than copy.deepcopy: the weights are
        already on local disk so there is no re-download, and a SpeechBrain
        Pretrained carries HyperPyYAML hparams that do not deepcopy reliably.
        """
        key = str(torch.device(device))
        enc = self._ecapa_by_device.get(key)
        if enc is None:
            enc = self._build_encoder(key)
            enc.device = key
            self._ecapa_by_device[key] = enc
        return enc

    def prepare_devices(self, device_ids):
        """Eagerly build one encoder per GPU, before any DataParallel forward.

        UNUSED while training is single-GPU; kept so re-enabling DP/DDP is a
        small change. Without it the copies would be constructed lazily inside
        DP's worker threads on the first batch -- correct, but it hides a
        multi-second load inside step 0 and leaves construction racing across
        threads.
        """
        for i in device_ids:
            self._encoder_for(torch.device(f"cuda:{i}") if isinstance(i, int) else i)
        return self

    def set_device(self, device):
        """Must be called after any model.to(device) -- see class docstring #4."""
        self._device = torch.device(device)
        self._ecapa.to(self._device)
        # `Pretrained.device` is a plain attribute that .to() does not update.
        self._ecapa.device = str(self._device)
        self._ecapa.eval()
        # Re-key the primary encoder so `_encoder_for` finds it on its new home
        # instead of building a redundant second copy there. Its old key must go:
        # it would otherwise hand out an encoder that has since moved elsewhere.
        for stale in [k for k, v in self._ecapa_by_device.items() if v is self._ecapa]:
            del self._ecapa_by_device[stale]
        self._ecapa_by_device[str(self._device)] = self._ecapa

    def train(self, mode=True):
        """Keep ECAPA in eval mode no matter what the parent does.

        Redundant given the registry bypass, but cheap insurance if someone later
        converts `_ecapa` back into a registered submodule.
        """
        super().train(mode)
        for enc in self._ecapa_by_device.values():
            enc.eval()
        return self

    def forward(self, x):
        """x: [B, 64000] -> [B, 4, 192]"""
        B = x.shape[0]
        chunk = CLIP_SAMPLES // N_ECAPA_CHUNKS  # 16000 samples == 1 second

        chunks = x[:, :chunk * N_ECAPA_CHUNKS].reshape(B * N_ECAPA_CHUNKS, chunk)

        # FP32 only: encode_batch runs Fbank/STFT and takes sqrt(variance) in its
        # attentive stat pooling, both classic fp16 NaN sources (same reason V2
        # forces the LFCC DSP into FP32).
        # Use the encoder that already lives on the input's device. Under
        # DataParallel this is the replica's own GPU, so no cross-device hop and
        # no serialization onto cuda:0; on one GPU it is simply `self._ecapa`.
        enc = self._encoder_for(x.device)

        with torch.amp.autocast('cuda', enabled=False):
            with torch.no_grad():
                # wav_lens is RELATIVE (fractions in (0,1]), not sample counts.
                # Chunks are exactly `chunk` samples with no padding, so the
                # default all-ones is correct -- passing 16000 would be a bug.
                emb = enc.encode_batch(chunks.float(), wav_lens=None)

        # encode_batch returns [N, 1, 192] (verified against speechbrain 1.1.1).
        # Assert before squeezing: a 2-D [N, 192] return would reshape to the same
        # element count and slip through silently, so check the rank explicitly.
        assert emb.ndim == 3 and emb.shape[1] == 1, (
            f"Expected encode_batch -> [N, 1, {ECAPA_DIM}], got {tuple(emb.shape)}. "
            "The installed speechbrain version's API has changed."
        )
        emb = emb.squeeze(1).detach().to(x.device)
        return emb.reshape(B, N_ECAPA_CHUNKS, ECAPA_DIM)


def speaker_consistency_features(chunk_embeddings):
    """[B, 4, 192] -> [B, 7] speaker-consistency descriptors (spec 14).

    Adjacent + wraparound cosines, then mean/std/min/max over all 6 pairs.

    IMPORTANT (spec 15): low similarity is EVIDENCE, not a decision rule. A real
    speaker's voice legitimately varies with emotion, prosody and phonation, and a
    strong VC system preserves identity well. The network must learn when this
    signal is worth trusting, which is exactly why it is fused with prosody and
    raw-waveform evidence rather than thresholded on its own.
    """
    e = F.normalize(chunk_embeddings, p=2, dim=-1)  # [B, 4, 192]

    adjacent = torch.stack([
        (e[:, 0] * e[:, 1]).sum(-1),
        (e[:, 1] * e[:, 2]).sum(-1),
        (e[:, 2] * e[:, 3]).sum(-1),
        (e[:, 0] * e[:, 3]).sum(-1),
    ], dim=-1)  # [B, 4]

    # All 6 unique pairs for the summary statistics
    sim_matrix = torch.bmm(e, e.transpose(1, 2))  # [B, 4, 4]
    iu = torch.triu_indices(N_ECAPA_CHUNKS, N_ECAPA_CHUNKS, offset=1)
    pairwise = sim_matrix[:, iu[0], iu[1]]        # [B, 6]

    stats = torch.stack([
        pairwise.mean(dim=-1),
        pairwise.std(dim=-1),
        pairwise.min(dim=-1).values,
        pairwise.max(dim=-1).values,
    ], dim=-1)  # [B, 4]

    feats = torch.cat([adjacent, stats], dim=-1)[:, :7]  # [B, 7]
    return torch.nan_to_num(feats, nan=0.0, posinf=1.0, neginf=-1.0)


class AttentivePooling(nn.Module):
    """Attention-weighted temporal pooling: [B, T, D] -> [B, D]."""
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, x):
        w = F.softmax(self.score(x), dim=1)   # [B, T, 1]
        return (x * w).sum(dim=1)             # [B, D]


class CloneSpecialistBranch(nn.Module):
    """Speaker/prosody/raw evidence -> clone_embedding [B, 128] (spec 12-18).

    Where the AASIST path asks "what in this audio looks synthetic?", this branch
    asks "does speaker identity, prosody and waveform behaviour stay natural across
    the utterance?". That separation is the whole point of V3.

    DOCUMENTED DEVIATION: spec 14 says the 32-D consistency vector is "combined
    with the chunk-level ECAPA sequence", but spec 17/39 pin the sequence input at
    exactly 320 (192 ECAPA + 64 prosody + 64 raw). Both are satisfied by keeping
    the sequence at 320 and injecting consistency at the POOLED stage:
    concat(pooled 128, consistency 32) = 160 -> Linear(160 -> 128).
    """
    def __init__(self, ecapa_dim=ECAPA_DIM, prosody_dim=PROSODY_DIM, raw_dim=RAW_DIM,
                 clone_dim=CLONE_DIM, consistency_dim=CONSISTENCY_DIM,
                 n_frames=N_FRAMES, n_heads=4, n_layers=2):
        super().__init__()
        self.n_frames = n_frames

        self.consistency_proj = nn.Sequential(
            nn.Linear(7, consistency_dim),
            nn.LayerNorm(consistency_dim),
            nn.GELU(),
        )

        seq_in = ecapa_dim + prosody_dim + raw_dim  # 192 + 64 + 64 = 320
        self.seq_proj = nn.Sequential(
            nn.Linear(seq_in, clone_dim),
            nn.LayerNorm(clone_dim),
            nn.GELU(),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=clone_dim,
            nhead=n_heads,
            dim_feedforward=clone_dim * 2,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.pool = AttentivePooling(clone_dim)

        self.out_proj = nn.Sequential(
            nn.Linear(clone_dim + consistency_dim, clone_dim),
            nn.LayerNorm(clone_dim),
            nn.GELU(),
        )

    def forward(self, chunk_embeddings, prosody_feat, raw_feat):
        """
        Args:
            chunk_embeddings: [B, 4, 192]
            prosody_feat:     [B, 200, 64]
            raw_feat:         [B, 200, 64]
        Returns:
            clone_embedding:  [B, 128]
        """
        consistency = speaker_consistency_features(chunk_embeddings)   # [B, 7]
        consistency = self.consistency_proj(consistency)               # [B, 32]

        # Expand the 4 chunk embeddings across the 200-frame timeline so they can
        # be concatenated with the frame-rate prosody/raw streams.
        spk_seq = F.interpolate(
            chunk_embeddings.transpose(1, 2), size=self.n_frames,
            mode='linear', align_corners=False
        ).transpose(1, 2)                                              # [B, 200, 192]

        seq = torch.cat([spk_seq, prosody_feat, raw_feat], dim=-1)     # [B, 200, 320]
        seq = self.seq_proj(seq)                                       # [B, 200, 128]
        seq = self.temporal_encoder(seq)                               # [B, 200, 128]

        pooled = self.pool(seq)                                        # [B, 128]
        return self.out_proj(torch.cat([pooled, consistency], dim=-1))  # [B, 128]


# ============================================================================
# 8. GATED FUSION (V3, spec 19)
# ============================================================================
class GatedFusion(nn.Module):
    """Learned gate between the general-spoof and clone-specialist embeddings.

    Deliberately NOT a concatenation. The gate is what allows specialization:
        TTS  -> AASIST strong, clone weak   -> gate favours AASIST
        VC   -> AASIST weak,   clone strong -> gate favours clone
    Logging gate.mean() split by attack type is the direct evidence of whether the
    architecture actually learned that split (spec 34).
    """
    def __init__(self, aasist_dim=EMBEDDING_DIM, clone_dim=CLONE_DIM):
        super().__init__()
        self.clone_proj = nn.Sequential(
            nn.Linear(clone_dim, aasist_dim),
            nn.LayerNorm(aasist_dim),
            nn.GELU(),
        )
        self.gate_mlp = nn.Sequential(
            nn.Linear(aasist_dim * 2, aasist_dim),
            nn.LayerNorm(aasist_dim),
            nn.GELU(),
            nn.Linear(aasist_dim, aasist_dim),
        )

    def forward(self, aasist_emb, clone_emb):
        c = self.clone_proj(clone_emb)                          # [B, 160]
        gate = torch.sigmoid(self.gate_mlp(torch.cat([aasist_emb, c], dim=-1)))
        fused = gate * aasist_emb + (1.0 - gate) * c            # [B, 160]
        return fused, gate


# ============================================================================
# 9. UNIFIED V3 MODEL
# ============================================================================
class CloneAwareDeepfakeDetector(nn.Module):
    """Full V3 model. Returns a dict of 7 tensors (spec 34/36)."""

    def __init__(self, device="cpu", use_ecapa=True):
        super().__init__()
        # --- Branches ---
        self.lfcc_branch = LFCCFrontEnd()
        self.wavlm_branch = WavLMFrontEnd()
        self.raw_branch = RawWaveformEncoder()
        self.prosody_extractor = ProsodyExtractor()
        self.prosody_encoder = ProsodyEncoder()

        self.use_ecapa = use_ecapa
        self.ecapa_branch = ECAPASpeakerEncoder(device=device) if use_ecapa else None

        # --- Fusion + backends ---
        self.fusion = BidirectionalCrossAttentionFusion()
        # 128 (wavlm_enriched) + 64 (lfcc_enriched) + 64 (raw) = 256
        self.aasist_backend = AASISTBackendV3(temporal_in_dim=128 + 64 + RAW_DIM)
        self.clone_branch = CloneSpecialistBranch()
        self.gated_fusion = GatedFusion()

        # --- Heads ---
        self.classifier = nn.Sequential(
            nn.Linear(EMBEDDING_DIM, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2)
        )
        # Auxiliary head on the clone embedding. Without its own learning signal
        # the optimizer would simply learn "AASIST does everything" and the clone
        # branch would go unused (spec 35).
        self.clone_aux_head = nn.Sequential(
            nn.Linear(CLONE_DIM, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 2)
        )
        # Attack-type head reads the PRE-final fused representation (spec 22).
        self.attack_head = nn.Sequential(
            nn.Linear(EMBEDDING_DIM, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, N_ATTACK_CLASSES)
        )

    def to(self, *args, **kwargs):
        out = super().to(*args, **kwargs)
        if self.ecapa_branch is not None:
            # ECAPA lives outside the registry, so .to() does not reach it.
            device = next(self.parameters()).device
            self.ecapa_branch.set_device(device)
        return out

    def forward(self, x):
        """x: [B, 64000] -> dict of outputs."""
        B = x.shape[0]
        x_audio = x.float()

        # --- FP32 DSP branches FIRST ---
        # Ordering matters: these run before wavlm_branch so they can never receive
        # a mutated/requires_grad input, and each FP32 result is cast back to the
        # AMP dtype before concatenation (torch.cat type-promotes silently, which
        # would otherwise force the whole downstream graph to fp32 and quietly
        # defeat AMP).
        with torch.amp.autocast('cuda', enabled=False):
            lfcc_feat = self.lfcc_branch(x_audio)                   # [B, 200, 64]
            prosody_raw = self.prosody_extractor(x_audio)           # [B, 200, 3]

        if self.ecapa_branch is not None:
            chunk_embeddings = self.ecapa_branch(x_audio)           # [B, 4, 192]
        else:
            chunk_embeddings = torch.zeros(B, N_ECAPA_CHUNKS, ECAPA_DIM,
                                           device=x.device, dtype=torch.float32)

        # --- Learned branches (AMP-safe) ---
        wavlm_feat = self.wavlm_branch(x)                           # [B, 200, 128]
        raw_feat = self.raw_branch(x)                               # [B, 200, 64]

        dt = wavlm_feat.dtype
        lfcc_feat = lfcc_feat.to(dt)
        prosody_feat = self.prosody_encoder(prosody_raw.to(dt))     # [B, 200, 64]
        chunk_embeddings = chunk_embeddings.to(dt)

        # --- Shape contract (spec 31) ---
        assert wavlm_feat.shape[1:] == (N_FRAMES, 128), f"wavlm_feat {wavlm_feat.shape}"
        assert lfcc_feat.shape[1:] == (N_FRAMES, 64), f"lfcc_feat {lfcc_feat.shape}"
        assert raw_feat.shape[1:] == (N_FRAMES, RAW_DIM), f"raw_feat {raw_feat.shape}"
        assert prosody_feat.shape[1:] == (N_FRAMES, PROSODY_DIM), f"prosody_feat {prosody_feat.shape}"

        # --- Bidirectional cross-attention ---
        wavlm_enriched, lfcc_enriched, fused = self.fusion(wavlm_feat, lfcc_feat)
        assert fused.shape[-1] == 192, f"fused {fused.shape}"

        # --- Temporal graph input now also carries raw-waveform evidence ---
        temporal_input = torch.cat([wavlm_enriched, lfcc_enriched, raw_feat], dim=-1)
        assert temporal_input.shape[-1] == 256, f"temporal_input {temporal_input.shape}"

        aasist_embedding = self.aasist_backend(temporal_input, lfcc_enriched)
        assert aasist_embedding.shape[-1] == EMBEDDING_DIM, f"aasist_emb {aasist_embedding.shape}"

        # --- Clone specialist ---
        clone_embedding = self.clone_branch(chunk_embeddings, prosody_feat, raw_feat)
        assert clone_embedding.shape[-1] == CLONE_DIM, f"clone_emb {clone_embedding.shape}"

        # --- Gated fusion ---
        final_embedding, gate = self.gated_fusion(aasist_embedding, clone_embedding)
        assert final_embedding.shape[-1] == EMBEDDING_DIM, f"final_emb {final_embedding.shape}"

        return {
            "logits": self.classifier(final_embedding),
            "final_embedding": final_embedding,
            "clone_embedding": clone_embedding,
            "aasist_embedding": aasist_embedding,
            "gate": gate,
            "clone_aux_logits": self.clone_aux_head(clone_embedding),
            "attack_type_logits": self.attack_head(final_embedding),
        }


# ============================================================================
# 10. LOSSES
# ============================================================================
class OCSoftmaxLoss(nn.Module):
    """One-Class Softmax Loss (unchanged from V2).

    Label convention: 0 = bonafide (real), 1 = spoof (fake). The center attracts
    REAL embeddings (cosine -> r_real) and repels SPOOF embeddings (-> r_fake).
    """
    def __init__(self, feat_dim=EMBEDDING_DIM, r_real=0.9, r_fake=0.2, alpha=OC_ALPHA):
        super().__init__()
        self.r_real, self.r_fake, self.alpha = r_real, r_fake, alpha
        self.center = nn.Parameter(torch.randn(1, feat_dim))
        nn.init.kaiming_uniform_(self.center, a=math.sqrt(5))

    def forward(self, embeddings, labels):
        w = F.normalize(self.center, p=2, dim=1)
        x = F.normalize(embeddings, p=2, dim=1)
        scores = torch.mm(x, w.transpose(0, 1)).squeeze(-1)

        loss = torch.where(
            labels == 0,
            F.softplus(-self.alpha * (scores - self.r_real)),
            F.softplus(self.alpha * (scores - self.r_fake))
        ).mean()
        return loss


def masked_cross_entropy(logits, targets, ignore_index=IGNORE_INDEX):
    """Cross-entropy that returns 0.0 (not NaN) when every target is masked.

    With reduction='mean', PyTorch divides by the number of valid targets, so a
    fully-masked batch yields 0/0 = NaN. That is NOT an edge case here -- while the
    manifests carry no attack labels it is the STEADY STATE, and the failure is
    silent: nll_loss backward writes zeros for ignored targets, so gradients stay
    finite and training proceeds normally while running_loss and every W&B panel
    read NaN forever.

    reduction='sum' divided by a clamped valid count is exact when there is at
    least one valid target and cleanly 0.0 when there is none. Do NOT use
    nan_to_num instead -- that leaves the NaN-producing node in the graph.
    """
    valid = (targets != ignore_index).sum()
    total = F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction='sum')
    return total / valid.clamp(min=1)


# ============================================================================
# 11. DATASET
# ============================================================================
def _resolve_path_column(paths, manifest_parent, base_dir):
    """Resolve every path in a manifest's `path` column to an on-disk path.

    Every manifest this codebase writes (build_v3_dataset.py locally,
    export_v3_dataset_for_kaggle.py on Kaggle) uses ONE consistent path layout
    for every row in that file -- there is no legitimate case where row 1 needs
    a different resolution strategy than row 2. So the strategy only needs to be
    determined once, from a small sample, then applied to the whole column with
    zero further filesystem calls.

    This matters a lot more than it looks: probing every row individually with
    up to 3 os.path.exists() calls is cheap on a local SSD, but on Kaggle's
    mounted read-only dataset filesystem (materially higher per-syscall latency,
    especially on first touch) it can silently stall for many MINUTES with zero
    console output on a large validation manifest (dev_manifest.csv here has
    225,516 rows -> up to ~676,548 stats) -- exactly the "nothing is happening
    after the model loads" symptom this replaces.
    """
    sample = [p for p in paths.head(20) if p]

    if sample and all(os.path.isabs(p) for p in sample):
        return paths
    if base_dir is not None:
        return paths.map(lambda p: p if os.path.isabs(p) else os.path.join(base_dir, p))

    candidates = [
        lambda p: p,                                                          # as-is / cwd-relative
        lambda p: os.path.join(manifest_parent, p),                            # sibling under manifest dir
        lambda p: os.path.join(os.path.dirname(manifest_parent), p),           # sibling of manifest dir
    ]
    for fn in candidates:
        if sample and all(os.path.exists(fn(p)) for p in sample):
            return paths.map(lambda p: p if os.path.isabs(p) else fn(p))

    # No single strategy matched every sampled row (unusual/mixed layout) --
    # fall back to the original per-row probe so correctness is never sacrificed.
    def _resolve_path(p):
        if os.path.isabs(p):
            return p
        if os.path.exists(p):
            return p
        for cand in (os.path.join(manifest_parent, p),
                     os.path.join(os.path.dirname(manifest_parent), p)):
            if os.path.exists(cand):
                return cand
        return p
    return paths.map(_resolve_path)


def stratified_eval_subset(df, family_caps, default_cap=EVAL_CAP_DEFAULT, seed=42):
    """Cap each attack family's rows, stratifying by attack_id inside the family.

    Evaluation manifests are wildly imbalanced by family -- dev_manifest is 83%
    CODEC against 1,954 CLONE -- so evaluating them whole spends most of the
    compute on the family that matters least while the north-star families are
    measured on a sliver. Capping per family fixes both the cost and the
    misallocation at once.

    Real rows form a single stratum because every per-family EER scores that
    family against ALL bonafide (see `per_attack_eer`), so they are shared rather
    than divided. Each spoof family's budget is then split EVENLY across the
    attack_ids present in it -- evenly, not proportionally, so a rare generator
    is not crowded out by a common one; groups smaller than their share are taken
    whole and their unused budget is redistributed across the rest. That is the
    same uniform-generator-draw rule build_v3_dataset.py samples training data
    with, so evaluation does not silently use a different policy than training.

    Deterministic by construction (fixed `seed`), which is what lets EERs from
    different epochs be compared: every epoch scores the identical subset.
    """
    if not family_caps:
        return df.reset_index(drop=True)

    parts = []

    real = df[df["label"] == 0]
    real_cap = family_caps.get("real", default_cap)
    parts.append(real.sample(min(real_cap, len(real)), random_state=seed)
                 if len(real) > real_cap else real)

    spoof = df[df["label"] != 0]
    fam_col = spoof["attack_type"].astype(str).str.strip() if "attack_type" in spoof.columns \
        else pd.Series([""] * len(spoof), index=spoof.index)

    for fam, fam_rows in spoof.groupby(fam_col, sort=True):
        cap = family_caps.get(fam, default_cap)
        if len(fam_rows) <= cap:
            parts.append(fam_rows)
            continue

        if "attack_id" in fam_rows.columns:
            groups = [g for _, g in fam_rows.groupby(fam_rows["attack_id"].astype(str), sort=True)]
        else:
            groups = [fam_rows]

        # Even split with redistribution: repeatedly hand every not-yet-saturated
        # group an equal share of what is left, so budget freed by small groups
        # flows to the large ones instead of being lost.
        take = {i: 0 for i in range(len(groups))}
        remaining, active = cap, list(range(len(groups)))
        while remaining > 0 and active:
            share = max(remaining // len(active), 1)
            progressed = False
            for i in list(active):
                room = len(groups[i]) - take[i]
                grant = min(share, room, remaining)
                if grant <= 0:
                    active.remove(i)
                    continue
                take[i] += grant
                remaining -= grant
                progressed = True
                if take[i] >= len(groups[i]):
                    active.remove(i)
                if remaining <= 0:
                    break
            if not progressed:
                break

        for i, g in enumerate(groups):
            if take[i] >= len(g):
                parts.append(g)
            elif take[i] > 0:
                parts.append(g.sample(take[i], random_state=seed))

    out = pd.concat(parts) if parts else df.iloc[0:0]
    # One final shuffle so no batch is a solid block of a single family.
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


class V3RawAudioDataset(Dataset):
    """Reads v3_dataset/manifests/*.csv and standardizes audio ON THE FLY.

    Source audio is at native sample rates and lengths, so each item becomes mono
    -> 16 kHz -> exactly 64000 samples. There is NO telephony filtering and NO
    mu-law: this experiment isolates intrinsic TTS/VC/clone artifacts, and channel
    robustness is a separate later stage.

    Crops are NOT baked into the dataset, so one recording yields many training
    views across the 16 epochs.

    CROP POLICY
      train : random 4 s crop
      eval  : deterministic --  < 4 s  -> zero-pad
                                4-8 s  -> center crop
                                > 8 s  -> multiple 4 s windows, aggregated to one
                                          utterance score by the evaluator
      A single center crop would miss a spoof artifact that happens to sit at the
      start or end of a long recording, so long utterances are expanded to windows
      rather than truncated.

    Returns (waveform, label, attack_idx, utterance_idx). `utterance_idx` groups
    windows belonging to one recording so they are never scored as independent
    utterances.
    """
    def __init__(self, manifest_csv, base_dir=None, fraction=1.0, train=True,
                 multi_window=None, max_windows=4, family_caps=None):
        super().__init__()
        if not os.path.exists(manifest_csv):
            raise FileNotFoundError(f"Manifest not found: {manifest_csv}")

        full_df = pd.read_csv(manifest_csv, keep_default_na=False)
        manifest_parent = os.path.dirname(os.path.abspath(manifest_csv))

        full_df['path'] = _resolve_path_column(full_df['path'], manifest_parent, base_dir)
        if 'attack_type' not in full_df.columns:
            full_df['attack_type'] = ""

        if fraction >= 1.0:
            self.df = full_df.reset_index(drop=True)
        else:
            real_df, fake_df = full_df[full_df['label'] == 0], full_df[full_df['label'] == 1]
            n_samples = max(int(min(len(real_df), len(fake_df)) * fraction), 1)
            self.df = pd.concat([
                real_df.sample(min(n_samples, len(real_df)), random_state=42),
                fake_df.sample(min(n_samples, len(fake_df)), random_state=42)
            ]).sample(frac=1.0, random_state=42).reset_index(drop=True)

        # Per-family capping is a separate, attack-aware policy. The `fraction`
        # path above forces a 1:1 real:fake balance and draws fakes uniformly
        # over the whole spoof pool, which on dev_manifest (83% CODEC) would
        # leave ~16 CLONE rows -- fine for a smoke test, useless for per-family
        # EER. Anything that needs a smaller EVAL set must come through here.
        if family_caps:
            self.df = stratified_eval_subset(self.df, family_caps)

        self.train = train
        self.max_windows = max_windows
        # Long-utterance windowing is an evaluation-only behaviour.
        self.multi_window = (not train) if multi_window is None else multi_window

        # Expand rows into (row_index, window_index) items. Training and short
        # utterances yield exactly one item; only long eval utterances fan out,
        # and the fan-out needs a duration, so rows without one stay single.
        self.items = []
        if self.multi_window and "duration_sec" in self.df.columns:
            durations = pd.to_numeric(self.df["duration_sec"], errors="coerce")
            for i, dur in enumerate(durations):
                n_win = 1
                if pd.notna(dur) and dur > 2 * (CLIP_SAMPLES / SAMPLE_RATE):
                    n_win = min(int(dur // (CLIP_SAMPLES / SAMPLE_RATE)), self.max_windows)
                self.items.extend((i, w) for w in range(max(n_win, 1)))
        else:
            self.items = [(i, 0) for i in range(len(self.df))]

    def __len__(self):
        return len(self.items)

    @staticmethod
    def _standardize(data, sr, train, window=0):
        """-> float32 [64000] mono @ 16 kHz, no telephony processing."""
        wav = torch.from_numpy(np.asarray(data, dtype=np.float32))
        if wav.dim() > 1:
            wav = wav.mean(dim=-1)  # soundfile returns [samples, channels]

        if sr != SAMPLE_RATE:
            wav = aF.resample(wav, sr, SAMPLE_RATE)

        n = wav.shape[0]
        if n < CLIP_SAMPLES:
            return F.pad(wav, (0, CLIP_SAMPLES - n))
        if n == CLIP_SAMPLES:
            return wav

        if train:
            start = torch.randint(0, n - CLIP_SAMPLES + 1, (1,)).item()
        elif n <= 2 * CLIP_SAMPLES:
            start = (n - CLIP_SAMPLES) // 2                    # center crop
        else:
            start = min(window * CLIP_SAMPLES, n - CLIP_SAMPLES)  # tiled windows
        return wav[start:start + CLIP_SAMPLES]

    def __getitem__(self, idx):
        row_idx, window = self.items[idx]
        row = self.df.iloc[row_idx]
        label = int(row['label'])

        attack_idx = ATTACK_TO_IDX.get(str(row.get('attack_type', "")).strip(), IGNORE_INDEX)
        # L_attack is supervised on TTS/CLONE/VC/CODEC only. Real rows, ADVERSARIAL
        # rows and anything unverified are always masked out.
        if label == 0 or attack_idx not in TRAINED_ATTACK_IDX:
            attack_idx = IGNORE_INDEX

        try:
            data, sr = sf.read(row['path'], dtype='float32', always_2d=False)
            wav = self._standardize(data, sr, self.train, window)
        except Exception as e:
            print(f"Warning: unreadable file skipped ({row['path']}): {e}")
            wav = torch.zeros(CLIP_SAMPLES, dtype=torch.float32)

        # row_idx doubles as the utterance id: every window of one recording
        # carries the same value, so the evaluator can aggregate them.
        return wav, label, attack_idx, row_idx

    def attack_ids(self):
        """Per-item ASVspoof attack_id, for the per-attack EER breakdown.

        Vectorized lookup instead of a per-item self.df.iloc[i] loop, which is
        needlessly slow (pandas per-cell access overhead) once windowing has
        fanned a large eval manifest out to hundreds of thousands of items.
        """
        if "attack_id" not in self.df.columns:
            return ["" for _ in self.items]
        col = self.df["attack_id"].astype(str).to_numpy()
        return [col[i] for i, _ in self.items]


# ============================================================================
# 12. METRICS
# ============================================================================
def compute_eer(labels, scores):
    """Equal Error Rate + the threshold at which it occurs (unchanged from V2)."""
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


def per_attack_eer(labels, scores, attacks, attack_name):
    """EER for one attack FAMILY, scored against ALL real samples.

    A per-family EER is only meaningful against a shared bonafide pool -- scoring
    spoof-vs-spoof would be nonsense. Returns NaN when that family is absent.
    """
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    attacks = np.asarray(attacks)

    target_idx = ATTACK_TO_IDX[attack_name]
    keep = (labels == 0) | ((labels == 1) & (attacks == target_idx))
    if keep.sum() == 0 or len(np.unique(labels[keep])) < 2:
        return float("nan")
    eer, _ = compute_eer(labels[keep], scores[keep])
    return eer


def per_attack_id_eer(labels, scores, attack_ids, target_id):
    """EER for ONE specific ASVspoof attack ID (e.g. A13), vs all real samples.

    Family-level VC-EER can be carried by a single easy system. Breaking it out
    per attack ID is what shows whether the model generalizes ACROSS VC systems.
    """
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    attack_ids = np.asarray(attack_ids, dtype=object)

    keep = (labels == 0) | ((labels == 1) & (attack_ids == target_id))
    n_spoof = int(((labels == 1) & (attack_ids == target_id)).sum())
    if n_spoof == 0 or len(np.unique(labels[keep])) < 2:
        return float("nan"), 0
    eer, _ = compute_eer(labels[keep], scores[keep])
    return eer, n_spoof


def aggregate_by_utterance(utt_ids, labels, scores, attacks, attack_ids):
    """Collapse per-window scores to ONE score per utterance (mean probability).

    Long recordings are evaluated as several 4 s windows. Counting those windows
    as independent utterances would inflate the sample count and let a long
    recording dominate the EER, so they are averaged back down first.
    """
    order = defaultdict(list)
    for i, u in enumerate(utt_ids):
        order[u].append(i)

    out_labels, out_scores, out_attacks, out_ids = [], [], [], []
    for u, idxs in order.items():
        out_scores.append(float(np.mean([scores[i] for i in idxs])))
        out_labels.append(labels[idxs[0]])
        out_attacks.append(attacks[idxs[0]])
        out_ids.append(attack_ids[idxs[0]] if attack_ids is not None else "")
    return out_labels, out_scores, out_attacks, out_ids


# ============================================================================
# 13. TRAIN / VALIDATE
# ============================================================================
def compute_losses(outputs, labels, attacks, ce_criterion, oc_criterion):
    """L = L_CE + 0.5*L_OC + 0.2*L_clone + 0.1*L_attack  (spec 21/22)."""
    ce_loss = ce_criterion(outputs["logits"], labels)
    oc_loss = oc_criterion(outputs["final_embedding"], labels)
    clone_loss = ce_criterion(outputs["clone_aux_logits"], labels)
    attack_loss = masked_cross_entropy(outputs["attack_type_logits"], attacks)

    total = ce_loss + W_OC * oc_loss + W_CLONE * clone_loss + W_ATTACK * attack_loss
    return total, {
        "ce": ce_loss, "oc": oc_loss, "clone": clone_loss, "attack": attack_loss,
    }


def train_epoch(model, dataloader, optimizer, scaler, ce_criterion, oc_criterion,
                device, epoch, clip_params):
    model.train()
    running_loss = 0.0
    n_batches = 0
    n_skipped = 0

    for batch_idx, (audio, labels, attacks, _utt) in enumerate(dataloader):
        audio = audio.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        attacks = attacks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast('cuda', enabled=USE_AMP):
            outputs = model(audio)
            loss, parts = compute_losses(outputs, labels, attacks, ce_criterion, oc_criterion)

        # Skip non-finite batches BEFORE backward. clip_grad_norm_ is a NaN
        # amplifier: a single NaN gradient makes total_norm NaN, and
        # clamp(nan, max=1.0) is NaN, so every gradient in the model is multiplied
        # by NaN in one step. With USE_AMP=False there is no GradScaler to catch it.
        if not torch.isfinite(loss):
            n_skipped += 1
            print(f"  [warn] epoch {epoch} batch {batch_idx}: non-finite loss, batch skipped")
            continue

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(clip_params, max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        n_batches += 1

        wandb.log({
            "train/batch_total_loss": loss.item(),
            "train/batch_ce_loss": parts["ce"].item(),
            "train/batch_oc_loss": parts["oc"].item(),
            "train/batch_clone_loss": parts["clone"].item(),
            "train/batch_attack_loss": parts["attack"].item(),
            "train/batch_gate_mean": outputs["gate"].mean().item(),
            "train/lr_base": optimizer.param_groups[0]['lr'],
            "epoch_progress": epoch + (batch_idx / max(len(dataloader), 1)),
        })

        if batch_idx % 50 == 0:
            print(f"Epoch [{epoch}] Batch [{batch_idx}/{len(dataloader)}] "
                  f"Loss: {loss.item():.4f} (CE: {parts['ce'].item():.4f}, "
                  f"OC: {parts['oc'].item():.4f}, Clone: {parts['clone'].item():.4f}, "
                  f"Atk: {parts['attack'].item():.4f}) Gate: {outputs['gate'].mean().item():.3f}")

    if n_skipped:
        print(f"  [warn] epoch {epoch}: skipped {n_skipped} non-finite batch(es)")
    return running_loss / max(n_batches, 1)


def validate_epoch(model, dataloader, ce_criterion, oc_criterion, device,
                   attack_ids=None, aggregate=False, label="val"):
    """Returns overall, per-family and per-attack-ID metrics.

    Overall EER hides the failure mode this architecture exists to fix, so every
    family is reported separately. `aggregate=True` collapses multi-window
    utterances to one score each before computing EER.
    """
    model.eval()
    val_loss = 0.0
    n_batches = 0

    all_labels, all_ce_scores, all_oc_scores = [], [], []
    all_attacks, all_attack_pred, all_gates, all_utts = [], [], [], []

    w = F.normalize(oc_criterion.center, p=2, dim=1)

    with torch.no_grad():
        for batch_idx, (audio, labels, attacks, utts) in enumerate(dataloader):
            audio = audio.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            attacks = attacks.to(device, non_blocking=True)

            with torch.amp.autocast('cuda', enabled=USE_AMP):
                outputs = model(audio)
                loss, _ = compute_losses(outputs, labels, attacks, ce_criterion, oc_criterion)

            if torch.isfinite(loss):
                val_loss += loss.item()
                n_batches += 1

            probs = F.softmax(outputs["logits"].float(), dim=-1)
            ce_scores = probs[:, 1].cpu().numpy()

            # Sign convention: real -> high cosine similarity to the center, so
            # negating makes a HIGH score mean "spoof", matching pos_label=1.
            x = F.normalize(outputs["final_embedding"].float(), p=2, dim=1)
            oc_scores = -torch.mm(x, w.transpose(0, 1)).squeeze(-1).cpu().numpy()

            all_labels.extend(labels.cpu().numpy())
            all_ce_scores.extend(ce_scores)
            all_oc_scores.extend(oc_scores)
            all_attacks.extend(attacks.cpu().numpy())
            all_attack_pred.extend(outputs["attack_type_logits"].float().argmax(-1).cpu().numpy())
            all_gates.extend(outputs["gate"].float().mean(dim=-1).cpu().numpy())
            all_utts.extend(utts.cpu().numpy())

            if batch_idx % 50 == 0:
                print(f"  [{label}] batch [{batch_idx}/{len(dataloader)}]")

    avg_loss = val_loss / max(n_batches, 1)

    # Gate stats are per-window and stay ungrouped; scores may be aggregated.
    gates_np = np.asarray(all_gates)
    window_labels = np.asarray(all_labels)
    window_attacks = np.asarray(all_attacks)

    ids_per_item = attack_ids if attack_ids is not None else ["" for _ in all_labels]

    if aggregate:
        agg_labels, agg_ce, agg_attacks, agg_ids = aggregate_by_utterance(
            all_utts, all_labels, all_ce_scores, all_attacks, ids_per_item)
        _, agg_oc, _, _ = aggregate_by_utterance(
            all_utts, all_labels, all_oc_scores, all_attacks, ids_per_item)
    else:
        agg_labels, agg_ce, agg_oc = all_labels, all_ce_scores, all_oc_scores
        agg_attacks, agg_ids = all_attacks, ids_per_item

    ce_eer, ce_thresh = compute_eer(agg_labels, agg_ce)
    oc_eer, oc_thresh = compute_eer(agg_labels, agg_oc)

    metrics = {
        "val_loss": avg_loss,
        "ce_eer": ce_eer, "oc_eer": oc_eer,
        "ce_thresh": ce_thresh, "oc_thresh": oc_thresh,
        "n_windows": len(all_labels), "n_utterances": len(agg_labels),
    }

    labels_np = np.asarray(agg_labels)
    attacks_np = np.asarray(agg_attacks)

    for name in ATTACK_CLASSES:
        idx = ATTACK_TO_IDX[name]
        present = int(((labels_np == 1) & (attacks_np == idx)).sum())
        metrics[f"{name.lower()}_n"] = present
        metrics[f"{name.lower()}_eer"] = (
            per_attack_eer(agg_labels, agg_ce, agg_attacks, name)
            if present else float("nan")
        )
        # Gate behaviour per family is the direct evidence that the clone branch
        # specialized rather than being ignored.
        sel = (window_labels == 1) & (window_attacks == idx)
        metrics[f"{name.lower()}_gate"] = float(gates_np[sel].mean()) if sel.any() else float("nan")

    # --- Per-attack-ID EER: does it generalize ACROSS VC systems? ---
    metrics["per_attack"] = {}
    for aid in REPORT_ATTACK_IDS:
        eer, n = per_attack_id_eer(agg_labels, agg_ce, agg_ids, aid)
        if n:
            metrics["per_attack"][aid] = {"eer": eer, "n": n}

    real_sel = window_labels == 0
    metrics["real_gate"] = float(gates_np[real_sel].mean()) if real_sel.any() else float("nan")
    metrics["gate_mean"] = float(gates_np.mean()) if len(gates_np) else float("nan")

    # --- Attack-type accuracy over the FOUR TRAINED classes only ---
    # ADVERSARIAL is never supervised, so including it would report accuracy on a
    # class the head was never taught.
    wa = np.asarray(window_attacks)
    valid = np.isin(wa, list(TRAINED_ATTACK_IDX))
    metrics["attack_acc"] = (
        float((np.asarray(all_attack_pred)[valid] == wa[valid]).mean())
        if valid.any() else float("nan")
    )
    metrics["attack_labeled_n"] = int(valid.sum())

    return metrics


def print_dashboard(epoch, train_loss, m, vc_dev=None, clone_dev=None):
    """Per-epoch dashboard. VC is reported at separate levels, never collapsed."""
    print(f"\n{'=' * 68}")
    print(f"Epoch {epoch} Summary")
    print(f"{'=' * 68}")
    print(f"Train Loss: {train_loss:.4f} | Val Loss: {m['val_loss']:.4f}")
    fam_eers = [m[f"{n.lower()}_eer"] for n in TRAINED_ATTACK_CLASSES
                if m.get(f"{n.lower()}_n", 0) >= MIN_FAMILY_N
                and not np.isnan(m[f"{n.lower()}_eer"])]
    if fam_eers:
        print(f"Macro-EER:      {np.mean(fam_eers) * 100:.2f}%  "
              f"(mean over {len(fam_eers)} families)   <-- checkpoint selection metric")
    print(f"Overall CE-EER: {m['ce_eer'] * 100:.2f}%  (thr {m['ce_thresh']:.4f})")
    print(f"Overall OC-EER: {m['oc_eer'] * 100:.2f}%  (thr {m['oc_thresh']:.4f})")
    if m.get("n_windows") != m.get("n_utterances"):
        print(f"  ({m['n_windows']:,} windows aggregated to {m['n_utterances']:,} utterances)")

    print("\n  Per-family EER (dev):")
    for name in ATTACK_CLASSES:
        key = name.lower()
        n = m[f"{key}_n"]
        if n == 0:
            note = " (eval-only class, never trained)" if name == "ADVERSARIAL" else ""
            print(f"    {name:<12}: n/a{note}")
            continue
        print(f"    {name:<12}: EER {m[f'{key}_eer'] * 100:6.2f}%   "
              f"n={n:<7} gate={m[f'{key}_gate']:.3f}")

    if m.get("per_attack"):
        print("\n  Per-attack-ID EER (does it generalize ACROSS VC systems?):")
        for aid, info in sorted(m["per_attack"].items()):
            print(f"    {aid:<5}: EER {info['eer'] * 100:6.2f}%   n={info['n']:,}")

    # The three VC levels are deliberately distinct measurements.
    if vc_dev is not None or clone_dev is not None:
        print("\n  Diagnostic sets:")
        if clone_dev is not None:
            print(f"    CLONE-DEV      : EER {clone_dev['ce_eer'] * 100:6.2f}%   "
                  f"(unseen speakers)                       <-- the V3 weakness")
        if vc_dev is not None:
            print(f"    VC-DEV         : EER {vc_dev['ce_eer'] * 100:6.2f}%   "
                  f"(A13+A15, unseen speakers, SEEN generators)")

    print(f"\n  Gate  real={m['real_gate']:.3f}  overall={m['gate_mean']:.3f}"
          f"   (high = favouring AASIST, low = favouring clone branch)")
    if m["attack_labeled_n"]:
        print(f"  Attack-type accuracy: {m['attack_acc'] * 100:.2f}% over "
              f"{m['attack_labeled_n']:,} rows in {len(TRAINED_ATTACK_CLASSES)} trained classes")
    else:
        print("  Attack-type accuracy: n/a (no labeled rows -- L_attack fully masked)")
    print(f"{'=' * 68}\n")


# ============================================================================
# 14. CHECKPOINTING
# ============================================================================
def collect_trainable_state(model):
    """State dict of trainable parameters PLUS buffers of trainable modules.

    V2 saved only entries present in named_parameters() with requires_grad=True,
    which silently dropped every buffer. That was safe only by accident (V2 uses
    GroupNorm everywhere); any module with running statistics would reload as
    mean 0 / var 1 and quietly lose accuracy. V3 keeps buffers belonging to
    modules that have at least one trainable parameter.

    Frozen WavLM backbone and ECAPA are still excluded -- their parameters have
    requires_grad=False, and ECAPA is not even in the module registry.
    """
    named_params = dict(model.named_parameters())
    state = {
        k: v for k, v in model.state_dict().items()
        if k in named_params and named_params[k].requires_grad
    }

    trainable_modules = {
        name for name, mod in model.named_modules()
        if any(p.requires_grad for p in mod.parameters(recurse=False))
    }
    for name, buf in model.named_buffers():
        parent = name.rsplit(".", 1)[0] if "." in name else ""
        if parent in trainable_modules:
            state[name] = buf
    return state


# ============================================================================
# 15. TRAINING PIPELINE
# ============================================================================
def run_training_pipeline():
    # Explicitly cuda:0, not a bare "cuda": DataParallel's src_device_obj is
    # cuda:0 and its forward asserts every parameter is already there.
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Initializing CloneAwareDeepfakeDetector (v3) on {device} ...")

    # Fixed input shapes throughout, so autotuning the conv algorithms pays off.
    torch.backends.cudnn.benchmark = True

    model = CloneAwareDeepfakeDetector(device=device).to(device)

    # Single-GPU on purpose. nn.DataParallel was tried and REMOVED: it
    # re-replicates the whole module on every forward call, which here means
    # broadcasting 95.8M parameters (~383 MB) across PCIe per step to
    # parallelize work on 1.4M trainable ones -- the model is 98.5% frozen, so
    # DP's overhead scales with the part that never changes. It measurably slowed
    # training down. DDP would not have this problem (it replicates once, then
    # all-reduces only trainable gradients, ~5.6 MB/step) if the second GPU is
    # ever worth the notebook complexity.
    #
    # `model_core` is kept as an explicit alias so re-enabling DP/DDP stays a
    # 3-line change: everything touching PARAMETERS (counts, optimizer groups,
    # gradient clipping, checkpointing) already goes through it, and routing
    # those through a wrapper instead would silently prefix every state_dict key
    # with "module." and produce checkpoints no single-GPU path can load.
    model_core = model

    trainable = sum(p.numel() for p in model_core.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model_core.parameters())
    print(f"Model loaded: {trainable:,} trainable / {total:,} total parameters "
          f"(ECAPA is frozen and held outside the module registry)")

    wandb.init(
        project=WANDB_PROJECT,
        name=WANDB_RUN_NAME,
        config={
            "num_epochs": NUM_EPOCHS, "batch_size": BATCH_SIZE, "use_amp": USE_AMP,
            "epoch_fraction": EPOCH_FRACTION,
            "architecture": ("WavLM(LoRA)+LFCC+Raw -> BiCrossAttn -> HeteroGAT(160) "
                             "|| ECAPA+Prosody+Raw -> CloneSpecialist(128) "
                             "-> GatedFusion(160)"),
            "lora_r": LORA_R, "lora_alpha": LORA_ALPHA,
            "cross_attn_heads": CROSS_ATTN_HEADS, "gat_hidden": GAT_HIDDEN,
            "embedding_dim": EMBEDDING_DIM, "clone_dim": CLONE_DIM,
            "oc_alpha": OC_ALPHA, "w_oc": W_OC, "w_clone": W_CLONE, "w_attack": W_ATTACK,
            "sample_rate": SAMPLE_RATE, "telephony_processing": False,
            "trainable_params": trainable,
        }
    )

    ce_criterion = nn.CrossEntropyLoss().to(device)
    oc_criterion = OCSoftmaxLoss(feat_dim=EMBEDDING_DIM).to(device)

    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)

    decay_params, no_decay_params = [], []
    for name, param in model_core.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or "layer_norm" in name or "norm" in name or "bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = torch.optim.AdamW([
        {'params': decay_params, 'weight_decay': 1e-4, 'lr': 1e-4, 'name': 'decay'},
        {'params': no_decay_params, 'weight_decay': 0.0, 'lr': 1e-4, 'name': 'no_decay'},
        {'params': list(oc_criterion.parameters()), 'weight_decay': 0.0, 'lr': 1e-3, 'name': 'oc_center'},
    ])

    # The OC center lives in its own param group, so building the clip list from
    # model.parameters() alone would leave it unclipped (a V2 gap).
    clip_params = [p for p in model_core.parameters() if p.requires_grad]
    clip_params += [p for p in oc_criterion.parameters() if p.requires_grad]

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    best_macro_eer = float('inf')

    def _loader(path, fraction=1.0, caps=None):
        """Deterministic evaluation loader (center crop / tiled windows)."""
        if not os.path.exists(path):
            return None, None
        ds = V3RawAudioDataset(path, fraction=fraction, train=False, family_caps=caps)
        # Eval runs forward-only under no_grad, so it fits a larger batch than
        # training. Safe for the metrics too: there is no BatchNorm anywhere in
        # the trainable graph (GroupNorm/LayerNorm by design) and ECAPA's BN is
        # frozen in eval(), so batch size cannot move a single score.
        return ds, DataLoader(ds, batch_size=EVAL_BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=True,
                              # Without this the workers are forked and torn down
                              # on every validate_epoch call -- 3x per epoch.
                              persistent_workers=NUM_WORKERS > 0,
                              prefetch_factor=4 if NUM_WORKERS > 0 else None)

    val_dataset, val_loader = _loader(VAL_MANIFEST, VAL_FRACTION, caps=DEV_EVAL_CAPS)
    if val_loader is None:
        raise FileNotFoundError(
            f"{VAL_MANIFEST} not found -- run `python build_v3_dataset.py` first.")
    val_ids = val_dataset.attack_ids()
    print(f"Validation set: {len(val_dataset):,} windows (family-capped)")

    # Diagnostic sets. These are separate measurements and are never merged into
    # a single "VC-EER" number.
    vc_dev_ds, vc_dev_loader = _loader(VC_DEV_MANIFEST, caps=DIAG_EVAL_CAPS)
    clone_dev_ds, clone_dev_loader = _loader(CLONE_DEV_MANIFEST, caps=DIAG_EVAL_CAPS)
    if vc_dev_loader is not None:
        print(f"VC-dev set:     {len(vc_dev_ds):,} windows (A13+A15, seen generators)")
    if clone_dev_loader is not None:
        print(f"Clone-dev set:  {len(clone_dev_ds):,} windows")

    for epoch in range(1, NUM_EPOCHS + 1):
        if epoch not in ACTIVE_EPOCHS:
            continue

        manifest_file = os.path.join(DATASET_DIR, f"train_epoch_{epoch:02d}.csv")
        if not os.path.exists(manifest_file):
            print(f"Epoch {epoch}: {manifest_file} not found, skipping.")
            continue

        epoch_dataset = V3RawAudioDataset(manifest_file, fraction=EPOCH_FRACTION, train=True)
        # shuffle=False on purpose: build_v3_dataset.py already emits rows in a
        # family-interleaved order so no batch is dominated by one attack family
        # or generator. Reshuffling here would destroy that balancing.
        train_loader = DataLoader(epoch_dataset, batch_size=BATCH_SIZE, shuffle=False,
                                  num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)

        print(f"\nEpoch {epoch} | Dataset size: {len(epoch_dataset):,}")

        # Time every phase separately. Without this, "is training slower than it
        # was?" is unanswerable except by feel -- which is how a DataParallel
        # regression went unnoticed until it was several epochs deep.
        t_epoch = time.perf_counter()

        t0 = time.perf_counter()
        train_loss = train_epoch(model, train_loader, optimizer, scaler,
                                 ce_criterion, oc_criterion, device, epoch, clip_params)
        t_train = time.perf_counter() - t0

        t0 = time.perf_counter()
        m = validate_epoch(model, val_loader, ce_criterion, oc_criterion, device,
                           attack_ids=val_ids, aggregate=True, label="dev")
        t_dev = time.perf_counter() - t0

        t0 = time.perf_counter()
        vc_dev_m = (validate_epoch(model, vc_dev_loader, ce_criterion, oc_criterion,
                                   device, aggregate=True, label="vc_dev")
                    if vc_dev_loader is not None else None)
        t_vc = time.perf_counter() - t0

        t0 = time.perf_counter()
        clone_dev_m = (validate_epoch(model, clone_dev_loader, ce_criterion, oc_criterion,
                                      device, aggregate=True, label="clone_dev")
                       if clone_dev_loader is not None else None)
        t_clone = time.perf_counter() - t0

        scheduler.step()
        t_total = time.perf_counter() - t_epoch

        print_dashboard(epoch, train_loss, m, vc_dev=vc_dev_m, clone_dev=clone_dev_m)
        print(f"  Timing: train {t_train:.1f}s | dev {t_dev:.1f}s | "
              f"vc_dev {t_vc:.1f}s | clone_dev {t_clone:.1f}s | "
              f"epoch {t_total:.1f}s  (eval = {(t_dev + t_vc + t_clone) / max(t_train, 1e-9):.0%} of train)")

        # Macro-average over the four supervised families. Selecting on overall
        # CE-EER instead would mean whichever per-family caps we happen to set
        # silently become the weighting of the selection metric -- and on the
        # uncapped manifest (83% CODEC) it was very nearly CODEC-EER alone.
        # Averaging per family decouples selection from the sampling policy.
        fam_eers = [m[f"{n.lower()}_eer"] for n in TRAINED_ATTACK_CLASSES
                    if m.get(f"{n.lower()}_n", 0) >= MIN_FAMILY_N
                    and not np.isnan(m[f"{n.lower()}_eer"])]
        macro_eer = float(np.mean(fam_eers)) if fam_eers else float("nan")

        log = {"epoch": epoch, "train/epoch_loss": train_loss,
               "time/train_sec": t_train, "time/dev_sec": t_dev,
               "time/vc_dev_sec": t_vc, "time/clone_dev_sec": t_clone,
               "time/epoch_sec": t_total,
               "val/macro_eer": macro_eer, "val/macro_eer_families": len(fam_eers),
               "val/epoch_loss": m["val_loss"],
               "val/ce_eer": m["ce_eer"], "val/oc_eer": m["oc_eer"],
               "val/ce_threshold": m["ce_thresh"], "val/oc_threshold": m["oc_thresh"],
               "val/attack_acc": m["attack_acc"],
               "val/gate_mean": m["gate_mean"], "val/gate_real": m["real_gate"]}
        for name in ATTACK_CLASSES:
            key = name.lower()
            log[f"val/{key}_eer"] = m[f"{key}_eer"]
            log[f"val/{key}_gate"] = m[f"{key}_gate"]
        for aid, info in m.get("per_attack", {}).items():
            log[f"val/attack_{aid}_eer"] = info["eer"]
        if vc_dev_m is not None:
            log["val/vc_dev_eer"] = vc_dev_m["ce_eer"]
        if clone_dev_m is not None:
            log["val/clone_dev_eer"] = clone_dev_m["ce_eer"]
        wandb.log(log)

        # Checkpoint on the macro-averaged per-family EER. VC-EER is the
        # diagnostic we are trying to move, but selecting on it directly would
        # let the model trade away TTS performance to win on one family. Every
        # family is logged so the tradeoff stays visible.
        selection_metric, selection_name = macro_eer, "macro-EER"

        if np.isnan(selection_metric):
            print("Warning: selection metric is NaN, skipping checkpoint save.")
        elif selection_metric < best_macro_eer:
            best_macro_eer = selection_metric
            print(f"New best {selection_name}: {selection_metric * 100:.2f}%. Saving checkpoint...")

            checkpoint = {
                'epoch': epoch,
                'model_config': {
                    'wavlm_pretrained': WAVLM_PRETRAINED,
                    'lora_r': LORA_R, 'lora_alpha': LORA_ALPHA,
                    'lora_target_modules': LORA_TARGET_MODULES, 'lora_layers': LORA_LAYERS,
                    'cross_attn_heads': CROSS_ATTN_HEADS, 'gat_hidden': GAT_HIDDEN,
                    'embedding_dim': EMBEDDING_DIM, 'clone_dim': CLONE_DIM,
                    'raw_dim': RAW_DIM, 'prosody_dim': PROSODY_DIM,
                    'ecapa_source': ECAPA_SOURCE, 'sample_rate': SAMPLE_RATE,
                    'clip_samples': CLIP_SAMPLES,
                    'attack_classes': ATTACK_CLASSES,
                    'trained_attack_classes': TRAINED_ATTACK_CLASSES,
                    'label_map': {0: "bonafide_real", 1: "spoofed_fake"},
                },
                # model_core, never the DataParallel wrapper: the wrapper would
                # prefix every key with "module." and make this unloadable.
                'model_state_dict': collect_trainable_state(model_core),
                'oc_center': oc_criterion.state_dict(),
                'ce_optimal_threshold': m["ce_thresh"], 'oc_optimal_threshold': m["oc_thresh"],
                'val_metrics': {k: float(v) for k, v in m.items()
                                if isinstance(v, (int, float))},
                'vc_dev_eer': float(vc_dev_m["ce_eer"]) if vc_dev_m else None,
                'clone_dev_eer': float(clone_dev_m["ce_eer"]) if clone_dev_m else None,
                'per_attack_eer': m.get("per_attack", {}),
                'selection_metric': selection_name,
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
            }
            torch.save(checkpoint, OUTPUT_CHECKPOINT)

            artifact = wandb.Artifact(
                name="clone-aware-detector-best-v3", type="model",
                description=f"Best V3 Checkpoint (Epoch {epoch}, {selection_name})",
                metadata={"epoch": epoch, "macro_eer": macro_eer,
                          "ce_eer": m["ce_eer"], "vc_eer": m["vc_eer"],
                          "clone_eer": m["clone_eer"]}
            )
            artifact.add_file(OUTPUT_CHECKPOINT)
            wandb.log_artifact(artifact)

        # --- Uncapped evaluation, once, at the end ---
        # Per-epoch eval runs on the family-capped subset so it is cheap and
        # comparable across epochs. This is the definitive full-manifest number
        # for reporting. It is deliberately REPORT-ONLY: folding a
        # differently-distributed metric into the selection comparison would
        # make this one epoch incomparable to the other fifteen.
        if epoch in FULL_EVAL_EPOCHS:
            print(f"\n{'=' * 68}\nFinal uncapped evaluation (full manifests)\n{'=' * 68}")
            full_ds, full_loader = _loader(VAL_MANIFEST, caps=None)
            full_vc_ds, full_vc_loader = _loader(VC_DEV_MANIFEST, caps=None)
            full_clone_ds, full_clone_loader = _loader(CLONE_DEV_MANIFEST, caps=None)
            print(f"  dev {len(full_ds):,} windows"
                  + (f" | vc_dev {len(full_vc_ds):,}" if full_vc_ds else "")
                  + (f" | clone_dev {len(full_clone_ds):,}" if full_clone_ds else ""))

            fm = validate_epoch(model, full_loader, ce_criterion, oc_criterion, device,
                                attack_ids=full_ds.attack_ids(), aggregate=True,
                                label="dev-full")
            fvc = (validate_epoch(model, full_vc_loader, ce_criterion, oc_criterion,
                                  device, aggregate=True, label="vc_dev-full")
                   if full_vc_loader is not None else None)
            fcl = (validate_epoch(model, full_clone_loader, ce_criterion, oc_criterion,
                                  device, aggregate=True, label="clone_dev-full")
                   if full_clone_loader is not None else None)

            print_dashboard(epoch, train_loss, fm, vc_dev=fvc, clone_dev=fcl)

            final_log = {f"final/{k}": v for k, v in fm.items()
                         if isinstance(v, (int, float))}
            for aid, info in fm.get("per_attack", {}).items():
                final_log[f"final/attack_{aid}_eer"] = info["eer"]
            if fvc is not None:
                final_log["final/vc_dev_eer"] = fvc["ce_eer"]
            if fcl is not None:
                final_log["final/clone_dev_eer"] = fcl["ce_eer"]
            wandb.log(final_log)

    print("\nTraining complete.")
    wandb.finish()


# ============================================================================
# 16. SELF-TESTS  (python model_trainer-v3.py --self-test)
# ============================================================================
def run_self_test(use_ecapa=True):
    """Shape contract, masked-loss safety and ECAPA isolation, without training."""
    print("=" * 62)
    print("V3 SELF-TEST")
    print("=" * 62)
    ok = True

    print("\n[1/4] Building model (CPU)...")
    model = CloneAwareDeepfakeDetector(device="cpu", use_ecapa=use_ecapa)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"      {trainable:,} trainable / {total:,} total parameters")

    print("\n[2/4] Forward pass + shape contract (spec 31)...")
    model.eval()
    x = torch.randn(2, CLIP_SAMPLES)
    with torch.no_grad():
        out = model(x)
    expected = {
        "logits": (2, 2), "final_embedding": (2, EMBEDDING_DIM),
        "clone_embedding": (2, CLONE_DIM), "aasist_embedding": (2, EMBEDDING_DIM),
        "gate": (2, EMBEDDING_DIM), "clone_aux_logits": (2, 2),
        "attack_type_logits": (2, N_ATTACK_CLASSES),
    }
    for key, shape in expected.items():
        got = tuple(out[key].shape)
        status = "PASS" if got == shape else "FAIL"
        ok = ok and (got == shape)
        print(f"      [{status}] {key:<20} {got} (expected {shape})")

    print("\n[3/4] Fully-masked L_attack must be finite, not NaN...")
    model.train()
    labels = torch.tensor([0, 1])
    attacks = torch.tensor([IGNORE_INDEX, IGNORE_INDEX])
    ce_criterion = nn.CrossEntropyLoss()
    oc_criterion = OCSoftmaxLoss()
    out = model(x)
    loss, parts = compute_losses(out, labels, attacks, ce_criterion, oc_criterion)
    finite = bool(torch.isfinite(loss))
    print(f"      [{'PASS' if finite else 'FAIL'}] total loss finite: {loss.item():.4f} "
          f"(attack term = {parts['attack'].item():.4f})")
    ok = ok and finite

    loss.backward()
    grad_ok = all(torch.isfinite(p.grad).all() for p in model.parameters()
                  if p.requires_grad and p.grad is not None)
    print(f"      [{'PASS' if grad_ok else 'FAIL'}] all gradients finite after backward")
    ok = ok and grad_ok

    print("\n[4/4] ECAPA isolation...")
    if not use_ecapa:
        print("      SKIPPED (--no-ecapa)")
    else:
        state_keys = list(model.state_dict().keys())
        leaked = [k for k in state_keys if "_ecapa" in k]
        print(f"      [{'PASS' if not leaked else 'FAIL'}] ECAPA absent from state_dict "
              f"({len(leaked)} leaked keys)")
        ok = ok and not leaked

        enc = model.ecapa_branch._ecapa
        before = [b.clone() for b in enc.buffers()]
        model.train()
        in_eval = not enc.training
        print(f"      [{'PASS' if in_eval else 'FAIL'}] ECAPA still in eval() after model.train()")
        ok = ok and in_eval

        with torch.no_grad():
            for _ in range(3):
                model.ecapa_branch(torch.randn(2, CLIP_SAMPLES))
        after = list(enc.buffers())
        unchanged = all(torch.equal(a, b) for a, b in zip(before, after))
        print(f"      [{'PASS' if unchanged else 'FAIL'}] ECAPA buffers unchanged "
              f"after 3 forward passes in train mode")
        ok = ok and unchanged

    print("\n" + "=" * 62)
    print(f"SELF-TEST {'PASSED' if ok else 'FAILED'}")
    print("=" * 62)
    return ok


if __name__ == "__main__":
    import sys
    if "--self-test" in sys.argv:
        sys.exit(0 if run_self_test(use_ecapa="--no-ecapa" not in sys.argv) else 1)
    run_training_pipeline()
