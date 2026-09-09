"""
V5: Chatterbox-specialist detector. Same architecture as V4, opposite objective.

WHAT V5 IS FOR
--------------
V4 optimizes for generalization to UNSEEN generators. V5 deliberately does the
reverse: learn what a Chatterbox clone sounds like versus what that same
speaker's real voice sounds like, as sharply as possible. Generalization is
explicitly not a goal here.

DIFFERENCES FROM V4 (the architecture is byte-identical; only training changes)

  1. DOMAIN-ADVERSARIAL HEAD IS OFF (n_generators=0, DA_LAMBDA=0.0).
     The GRL exists to make the embedding generator-INVARIANT. That is precisely
     what we do not want: V5's whole job is to key on one generator's
     fingerprint. Leaving it on would actively fight the objective. (It was also
     measurably dead in the V4 run -- DA loss sat at ln(75)=4.3175 for 9 epochs,
     never leaving chance -- so nothing is lost by removing it.)

  2. SELECTION METRIC IS OVERALL CE-EER, not macro-EER over families.
     V5's data has no VC or CODEC family, so V4's macro-EER-with-VC-constraint
     has nothing to average. The binary question -- real or fake -- is the goal,
     so it is also the selection metric.

  3. PER-GENERATOR EER replaces per-attack-ID EER as the headline diagnostic.
     The numbers that matter are chatterbox:clone (the target), chatterbox:tts,
     and the asvspoof5:* slice held in to stop "spoof" collapsing into
     "anything Chatterbox emitted".

  4. NO vc_dev / clone_dev diagnostic sets -- build_v5_dataset.py does not emit
     them.

  READ THIS BEFORE TRUSTING A NUMBER: v5_dataset's train and dev SHARE SPEAKERS
  by design (split is by utterance). A low dev EER means the model learned
  Chatterbox's fingerprint on voices it has heard. It says nothing about unseen
  generators or unseen speakers, and must not be compared against V4's dev EER.

Carried over from V4 unchanged: the full multi-branch architecture, the DA-alpha
per-step ramp fix, the CE/DA print-ordering fix, all metrics, W&B logging and
checkpointing.

--- original V4 header follows ---

V3 diagnosed:
  - Attack-type head forced generator fingerprint learning (99% attack accuracy,
    VC-EER 10-25%).
  - ECAPA speaker-consistency is flawed for modern VC (modern VC preserves
    target identity by design).
  - Raw branch destroyed phase info via MaxPool1d(4) immediately after stem.
  - Gate never specialized (stayed ~0.5 across all families).
  - LFCC 300-4000 Hz band missed high-frequency vocoder artifacts.

V4 strategy: simplify ruthlessly, focus on synthesis artifacts, suppress
generator fingerprints.

REMOVED from V3:
  - ECAPASpeakerEncoder, ProsodyExtractor, ProsodyEncoder
  - CloneSpecialistBranch, GatedFusion
  - clone_aux_head, attack_head
  - OCSoftmaxLoss (can be re-added as ablation)

REPLACED in V3:
  - LFCCFrontEnd → LogMelFrontEnd (80-bin, 0-8 kHz full-band)
  - RawWaveformEncoder → RawWaveformEncoderV4 (SincConv stem, strided conv,
    NO MaxPool anywhere)

ADDED in V4:
  - GradientReversalLayer + DomainAdversarialHead (force generator invariance)
  - Waveform augmentation (noise, gain)
  - SpecAugment on log-Mel (freq/time masking)
  - Balanced per-family per-generator sampling
  - Per-group learning rates (LoRA, branches, classifier)

KEPT from V3:
  - WavLMFrontEnd (frozen + LoRA)
  - BidirectionalCrossAttentionFusion
  - AASIST H-GAT backend (temporal_in_dim=256, spectral=64)
  - Metrics, EER computation, per-attack breakdown

Architecture:
    WavLM (128-D)  ──┐
    LogMel (64-D)  ──┤── BiCrossAttn ── concat(128+64+64=256) ── AASIST ── 160-D
    Raw    (64-D)  ──┘                                                        │
                                                                    ┌─────────┴─────────┐
                                                              Classifier(2)   DA Head(GRL)

INPUT: 16 kHz mono, 4 seconds, 64000 samples.
DATA:  Single training manifest with balanced sampler (no per-epoch curriculum).
"""

import os
import math
import time
import random
from collections import defaultdict

import numpy as np
import pandas as pd
import soundfile as sf

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.functional as aF
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from transformers import WavLMModel
from peft import LoraConfig, get_peft_model
from sklearn.metrics import roc_curve

try:
    import wandb
    _HAS_WANDB = True
except ImportError:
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
WANDB_RUN_NAME = "v5-chatterbox-specialist"

# ── Paths ──
# Built by build_v5_dataset.py. Point at v5_kaggle_export/manifests/ locally, or
# /kaggle/input/<slug>/manifests/ once uploaded -- _resolve_path_column handles
# either layout.
TRAIN_MANIFEST = "v5_kaggle_export/manifests/train_manifest.csv"
VAL_MANIFEST = "v5_kaggle_export/manifests/dev_manifest.csv"
OUTPUT_CHECKPOINT = "best_detector_v5.pth"

# ── Training schedule ──
# Fewer epochs than V4: ~34k rows on one dominant generator converges fast, and
# the point is to fit it hard rather than to survive a long schedule.
NUM_EPOCHS = 8
BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 2            # effective batch = 32
NUM_WORKERS = 4
USE_AMP = True
EARLY_STOP_PATIENCE = 3         # epochs without improvement

# ── Audio contract ──
SAMPLE_RATE = 16000
CLIP_SAMPLES = 64000            # 4 seconds
N_FRAMES = 200                  # 20 ms hop

# ── WavLM ──
WAVLM_PRETRAINED = "microsoft/wavlm-base-plus"
LORA_R = 8
LORA_ALPHA = 16
LORA_TARGET_MODULES = ["q_proj", "v_proj"]
LORA_LAYERS = [6, 7, 8, 9, 10, 11]  # ablate with [3,4,5,6,7,8] in C1

# ── Architecture ──
CROSS_ATTN_HEADS = 8
GAT_HIDDEN = 128
EMBEDDING_DIM = 160
RAW_DIM = 64                    # raw branch output width
MEL_DIM = 64                    # mel branch output width

# ── Domain-adversarial: DISABLED in V5 ──
# The GRL makes the embedding generator-INVARIANT. V5 wants the opposite -- to
# key hard on one generator's fingerprint -- so the head is switched off rather
# than fought. DA_LAMBDA=0.0 zeroes the loss term; run_training_pipeline also
# forces n_generators=0, which makes DeepfakeDetectorV4 skip building da_head
# entirely (self.da_head = None), so no GRL gradient ever flows.
DA_LAMBDA = 0.0
DA_RAMP_EPOCHS = 3              # unused while DA_LAMBDA is 0

# ── Attack taxonomy (for evaluation, not training) ──
ATTACK_CLASSES = ["TTS", "CLONE", "VC", "CODEC", "ADVERSARIAL"]
ATTACK_TO_IDX = {name: i for i, name in enumerate(ATTACK_CLASSES)}
N_ATTACK_CLASSES = len(ATTACK_CLASSES)
IGNORE_INDEX = -100
TRAINED_ATTACK_CLASSES = ["TTS", "CLONE", "VC", "CODEC"]
TRAINED_ATTACK_IDX = {ATTACK_TO_IDX[c] for c in TRAINED_ATTACK_CLASSES}

# V5 has no ASVspoof VC attacks; the per-GENERATOR breakdown below replaces this.
REPORT_ATTACK_IDS = []

# ── Evaluation ──
# V5's dev set is only ~5,800 rows, so it is scored uncapped -- capping exists to
# bound cost on V4's 225k dev pool and buys nothing here.
DEV_EVAL_CAPS = None
EVAL_CAP_DEFAULT = 4_000
EVAL_BATCH_SIZE = 128
MIN_FAMILY_N = 200
FULL_EVAL_EPOCHS = {NUM_EPOCHS}

# Generators reported individually each epoch. chatterbox:clone is the target;
# the rest are there to prove the model has not just learned "Chatterbox = fake".
REPORT_GENERATORS = ["chatterbox:clone", "chatterbox:tts"]

# ── Augmentation ──
AUG_NOISE_P = 0.30
AUG_NOISE_SNR_RANGE = (10, 25)  # dB
AUG_GAIN_P = 0.20
AUG_GAIN_DB_RANGE = (-6, 6)
AUG_SPEC_FREQ_MASK_PARAM = 12   # max freq bins to mask
AUG_SPEC_TIME_MASK_PARAM = 30   # max time frames to mask

# ── Learning rates (per group) ──
LR_LORA = 1e-5
LR_SSL_HEAD = 3e-5
LR_BRANCHES = 5e-5
LR_CLASSIFIER = 1e-4
LR_DA_HEAD = 1e-4
WEIGHT_DECAY = 1e-4


# ============================================================================
# 1. LOG-MEL SPECTRAL FRONT-END (replaces LFCC)
# ============================================================================
class LogMelFrontEnd(nn.Module):
    """80-bin log-Mel spectrogram, 20-8000 Hz. Full-band, no artificial cutoff.

    Replaces V3's LFCC (300-4000 Hz) which discarded the high-frequency band
    where neural vocoder phase artifacts (HiFi-GAN, MelGAN) reside.

    SpecAugment (freq/time masking) is applied during training only.
    """
    def __init__(self, sample_rate=SAMPLE_RATE, n_mels=80, f_min=20.0,
                 f_max=8000.0, n_fft=512, win_length=400, hop_length=160,
                 out_dim=MEL_DIM):
        super().__init__()
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            f_min=f_min,
            f_max=f_max,
            n_mels=n_mels,
            power=2.0,
        )

        self.downsampler = nn.Sequential(
            nn.Conv1d(n_mels, out_dim, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=out_dim),
            nn.GELU(),
        )

        # SpecAugment (training only)
        self.freq_masking = torchaudio.transforms.FrequencyMasking(
            freq_mask_param=AUG_SPEC_FREQ_MASK_PARAM)
        self.time_masking = torchaudio.transforms.TimeMasking(
            time_mask_param=AUG_SPEC_TIME_MASK_PARAM)

    def forward(self, x):
        # x: [B, 64000]
        mel = self.mel_transform(x)                  # [B, 80, F]
        mel = torch.log(mel.clamp_min(1e-8))         # log-mel

        # SpecAugment during training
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


# ============================================================================
# 2. WavLM FRONT-END (kept from V3)
# ============================================================================
class WavLMFrontEnd(nn.Module):
    """WavLM-base-plus with frozen backbone and LoRA adapters.

    Unchanged from V3 except the requires_grad hack is already removed.
    """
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
            nn.Linear(768, 128),
            nn.LayerNorm(128),
            nn.GELU(),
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


# ============================================================================
# 3. SINC CONV (from scratch — no external library)
# ============================================================================
class SincConv(nn.Module):
    """Learnable bandpass filters parameterized by cutoff frequencies.

    Each of the `out_channels` filters is defined by two learnable scalars:
    a low cutoff frequency and a bandwidth. The impulse response is the
    difference of two sinc functions windowed by a Hamming window.

    Follows Ravanelli & Bengio (2018), implemented from scratch to avoid
    the device-routing and state-dict headaches of pulling in SpeechBrain.

    NOTE: kernel_size must be odd (forced internally if even).
    """
    def __init__(self, out_channels, kernel_size, stride=1, padding=0,
                 sample_rate=SAMPLE_RATE, min_low_hz=50.0, min_band_hz=50.0):
        super().__init__()

        if kernel_size % 2 == 0:
            kernel_size += 1
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.sample_rate = sample_rate
        self.min_low_hz = min_low_hz
        self.min_band_hz = min_band_hz

        # --- Initialize cutoff frequencies: mel-spaced from min_low to Nyquist ---
        high_hz = sample_rate / 2.0 - (min_low_hz + min_band_hz)
        mel_low = 2595.0 * math.log10(1.0 + min_low_hz / 700.0)
        mel_high = 2595.0 * math.log10(1.0 + high_hz / 700.0)
        mel_pts = torch.linspace(mel_low, mel_high, out_channels + 1)
        hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)

        self.low_hz_ = nn.Parameter(hz_pts[:-1].unsqueeze(1))       # [C, 1]
        self.band_hz_ = nn.Parameter(torch.diff(hz_pts).unsqueeze(1))  # [C, 1]

        # --- Time axis for the right half of the symmetric filter ---
        half_k = (kernel_size - 1) // 2
        n = torch.arange(1, half_k + 1, dtype=torch.float32)
        self.register_buffer("n_", n.unsqueeze(0))                   # [1, half_k]

        # --- Hamming window (right half only, centre value = 1.0) ---
        full_window = torch.hamming_window(kernel_size, periodic=False)
        self.register_buffer("window_right_",
                             full_window[half_k + 1:].unsqueeze(0))  # [1, half_k]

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

        n = self.n_  # [1, K//2]

        sinc_high = torch.sin(2.0 * math.pi * f_high * n) / (math.pi * n)
        sinc_low = torch.sin(2.0 * math.pi * f_low * n) / (math.pi * n)

        bp_right = (sinc_high - sinc_low) * self.window_right_
        bp_center = 2.0 * (f_high - f_low)
        bp_left = torch.flip(bp_right, dims=[1])

        band_pass = torch.cat([bp_left, bp_center, bp_right], dim=1)
        band_pass = band_pass / (band_pass.abs().max(dim=1, keepdim=True).values + 1e-8)

        filters = band_pass.unsqueeze(1)
        return F.conv1d(x, filters, stride=self.stride, padding=self.padding)


# ============================================================================
# 4. RAW WAVEFORM ENCODER V4 (SincConv, strided conv, NO MaxPool)
# ============================================================================
class RawResidualBlockV4(nn.Module):
    """Residual block with strided convolution (NOT MaxPool) for downsampling.

    MaxPool is deliberately avoided: it takes the max of adjacent values, which
    is anti-phase and non-learnable. Strided convolution learns what to keep.
    """
    def __init__(self, channels, stride=2, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3,
                               padding=1, bias=False)
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(8, channels)
        self.act = nn.LeakyReLU(0.2)
        self.drop = nn.Dropout(p=dropout)
        self.shortcut = (nn.Conv1d(channels, channels, kernel_size=1,
                                   stride=stride, bias=False)
                         if stride > 1 else nn.Identity())

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.act(self.norm1(self.conv1(x)))
        out = self.drop(out)
        out = self.norm2(self.conv2(out))
        out = self.act(out + residual)
        return out


class RawWaveformEncoderV4(nn.Module):
    """Redesigned raw-waveform encoder: SincConv stem, strided convolutions.

    V3 path: 64000 → stem(s2) 32000 → MaxPool(4) 8000 → 3×pool(2) 1000 → head(s2) 500 → interp 200
    V4 path: 64000 → SincConv(s16) 4000 → 3×stride(2) 500 → interp 200

    Key differences from V3:
      1. SincConv stem (k=251) instead of Conv1d(k=25): captures spectral content.
      2. NO MaxPool anywhere: uses strided convolutions (learnable downsampling).
      3. SincConv provides learnable bandpass filters spanning 50 Hz to 8 kHz.

    The total downsampling ratio to N_FRAMES is the same (320×), but the signal
    is processed through learnable filters at every step rather than being
    crushed by MaxPool at the earliest opportunity.
    """
    def __init__(self, out_dim=RAW_DIM, n_frames=N_FRAMES):
        super().__init__()
        self.n_frames = n_frames

        self.sinc_stem = SincConv(
            out_channels=out_dim,
            kernel_size=251,
            stride=16,
            padding=125,
        )
        self.stem_norm = nn.GroupNorm(8, out_dim)
        self.stem_act = nn.LeakyReLU(0.2)

        self.blocks = nn.Sequential(
            RawResidualBlockV4(out_dim, stride=2),
            RawResidualBlockV4(out_dim, stride=2),
            RawResidualBlockV4(out_dim, stride=2),
        )

    def forward(self, x):
        # x: [B, 64000]
        h = x.unsqueeze(1)                          # [B, 1, 64000]
        h = self.sinc_stem(h)                        # [B, 64, 4000]
        h = self.stem_act(self.stem_norm(h))

        h = self.blocks(h)                           # [B, 64, 500]

        h = F.interpolate(h, size=self.n_frames,
                          mode='linear', align_corners=False)
        return h.transpose(1, 2)                     # [B, 200, 64]


# ============================================================================
# 5. BIDIRECTIONAL CROSS-ATTENTION FUSION (kept from V3)
# ============================================================================
class BidirectionalCrossAttentionFusion(nn.Module):
    """Bidirectional Multi-Head Cross-Attention with Pre-Norm residual.

    Direction 1 (Mel → WavLM):  WavLM queries Mel for spectral evidence
    Direction 2 (WavLM → Mel):  Mel queries WavLM for acoustic context
    """
    def __init__(self, wavlm_dim=128, mel_dim=MEL_DIM, num_heads=CROSS_ATTN_HEADS):
        super().__init__()
        self.wavlm_dim = wavlm_dim
        self.mel_dim = mel_dim

        # Direction 1: WavLM <- Mel
        self.w2m_k_proj = nn.Linear(mel_dim, wavlm_dim)
        self.w2m_v_proj = nn.Linear(mel_dim, wavlm_dim)
        self.w2m_attn = nn.MultiheadAttention(
            embed_dim=wavlm_dim, num_heads=num_heads, batch_first=True)

        # Direction 2: Mel <- WavLM
        self.m2w_k_proj = nn.Linear(wavlm_dim, mel_dim)
        self.m2w_v_proj = nn.Linear(wavlm_dim, mel_dim)
        self.m2w_attn = nn.MultiheadAttention(
            embed_dim=mel_dim, num_heads=4, batch_first=True)

        self.ln_wavlm = nn.LayerNorm(wavlm_dim)
        self.ln_mel = nn.LayerNorm(mel_dim)

    def forward(self, wavlm_tensor, mel_tensor):
        """
        Returns:
            wavlm_enriched: [B, T, 128]
            mel_enriched:   [B, T, 64]
            fused:          [B, T, 192]
        """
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


# ============================================================================
# 6. AASIST-STYLE GRAPH BACKEND (kept from V3)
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

    Models T->T, S->S, T->S, S->T interactions plus a learnable master node.
    NOTE: in_dim must equal out_dim (master node broadcast constraint).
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
            torch.matmul(master_att.transpose(1, 2), x))
        master_without_att = self.proj_master_without_att(master)
        master_out = master_with_att + master_without_att

        t_out = x_out[:, :Nt, :]
        s_out = x_out[:, Nt:, :]

        return t_out, s_out, master_out


class AASISTBackend(nn.Module):
    """AASIST-style heterogeneous graph backend.

    Temporal nodes: concat(wavlm_enriched 128, mel_enriched 64, raw 64) = 256
    Spectral nodes: mel_enriched 64
    Same interface as V3 but fed by LogMel instead of LFCC.
    """
    def __init__(self, temporal_in_dim=256, spectral_in_dim=MEL_DIM,
                 gat_dim=GAT_HIDDEN, embedding_dim=EMBEDDING_DIM):
        super().__init__()

        self.temporal_proj = nn.Sequential(
            nn.Linear(temporal_in_dim, gat_dim),
            nn.LayerNorm(gat_dim),
            nn.GELU(),
        )
        self.spectral_proj = nn.Sequential(
            nn.Linear(spectral_in_dim, gat_dim),
            nn.LayerNorm(gat_dim),
            nn.GELU(),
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
            nn.GELU(),
        )

    def forward(self, temporal_input, spectral_input):
        t_nodes = self.temporal_proj(temporal_input)
        s_nodes = self.spectral_proj(spectral_input)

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

        concat = torch.cat([t_max, t_mean, s_max, s_mean, master_squeeze],
                           dim=-1)
        return self.readout(concat)  # [B, 160]


# ============================================================================
# 7. GRADIENT REVERSAL LAYER + DOMAIN-ADVERSARIAL HEAD
# ============================================================================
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
    """Generator discriminator with gradient reversal.

    Forces the embedding to be UNABLE to distinguish generators — the
    opposite of V3's attack head which REWARDED generator discrimination.

    The GRL alpha ramps from 0 to 1.0 over the first few epochs so the
    adversarial signal does not destabilize early training.
    """
    def __init__(self, embed_dim=EMBEDDING_DIM, n_generators=2):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, n_generators),
        )

    def forward(self, embedding, alpha=1.0):
        reversed_emb = GradientReversalFunction.apply(embedding, alpha)
        return self.head(reversed_emb)


# ============================================================================
# 8. UNIFIED V4 MODEL
# ============================================================================
class DeepfakeDetectorV4(nn.Module):
    """Full V4 model. Returns a dict with logits, embedding, and DA logits.

    Compared to V3's CloneAwareDeepfakeDetector:
      - NO ECAPA, prosody, clone branch, gate, attack head
      - LogMel replaces LFCC
      - SincConv raw branch replaces Conv1d+MaxPool raw branch
      - Domain-adversarial head replaces attack-type head
    """
    def __init__(self, n_generators=0):
        super().__init__()
        # --- Feature branches ---
        self.mel_branch = LogMelFrontEnd()
        self.wavlm_branch = WavLMFrontEnd()
        self.raw_branch = RawWaveformEncoderV4()

        # --- Fusion + backend ---
        self.fusion = BidirectionalCrossAttentionFusion()
        # 128 (wavlm_enriched) + 64 (mel_enriched) + 64 (raw) = 256
        self.aasist_backend = AASISTBackend(
            temporal_in_dim=128 + MEL_DIM + RAW_DIM)

        # --- Classifier head ---
        self.classifier = nn.Sequential(
            nn.Linear(EMBEDDING_DIM, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

        # --- Domain-adversarial head (optional) ---
        self.da_head = (DomainAdversarialHead(EMBEDDING_DIM, n_generators)
                        if n_generators > 1 else None)
        self.da_alpha = 0.0  # ramped up during training

    def forward(self, x):
        """x: [B, 64000] -> dict of outputs."""
        x_audio = x.float()

        # --- FP32 DSP branch (mel spectrogram) ---
        with torch.amp.autocast('cuda', enabled=False):
            mel_feat = self.mel_branch(x_audio)                # [B, 200, 64]

        # --- Learned branches (AMP-safe) ---
        wavlm_feat = self.wavlm_branch(x)                     # [B, 200, 128]
        raw_feat = self.raw_branch(x)                          # [B, 200, 64]

        dt = wavlm_feat.dtype
        mel_feat = mel_feat.to(dt)

        # --- Shape contract ---
        assert wavlm_feat.shape[1:] == (N_FRAMES, 128), \
            f"wavlm_feat {wavlm_feat.shape}"
        assert mel_feat.shape[1:] == (N_FRAMES, MEL_DIM), \
            f"mel_feat {mel_feat.shape}"
        assert raw_feat.shape[1:] == (N_FRAMES, RAW_DIM), \
            f"raw_feat {raw_feat.shape}"

        # --- Bidirectional cross-attention ---
        wavlm_enriched, mel_enriched, _ = self.fusion(wavlm_feat, mel_feat)

        # --- AASIST temporal input: WavLM + Mel + Raw ---
        temporal_input = torch.cat(
            [wavlm_enriched, mel_enriched, raw_feat], dim=-1)
        assert temporal_input.shape[-1] == 256, \
            f"temporal_input {temporal_input.shape}"

        embedding = self.aasist_backend(temporal_input, mel_enriched)
        assert embedding.shape[-1] == EMBEDDING_DIM, \
            f"embedding {embedding.shape}"

        # --- Heads ---
        logits = self.classifier(embedding)

        da_logits = None
        if self.da_head is not None:
            da_logits = self.da_head(embedding, self.da_alpha)

        return {
            "logits": logits,
            "embedding": embedding,
            "da_logits": da_logits,
        }


# ============================================================================
# 9. LOSSES
# ============================================================================
def compute_da_loss(da_logits, gen_targets, ignore_index=IGNORE_INDEX):
    """Cross-entropy for generator discrimination, ignoring real samples."""
    if da_logits is None:
        return torch.tensor(0.0, requires_grad=False)
    valid = gen_targets != ignore_index
    if not valid.any():
        return torch.tensor(0.0, device=da_logits.device, requires_grad=False)
    return F.cross_entropy(da_logits[valid], gen_targets[valid])


def compute_losses(outputs, labels, gen_targets, ce_criterion):
    """L = L_CE + DA_LAMBDA * L_DA"""
    ce_loss = ce_criterion(outputs["logits"], labels)
    da_loss = compute_da_loss(outputs["da_logits"], gen_targets)
    total = ce_loss + DA_LAMBDA * da_loss
    return total, {"ce": ce_loss, "da": da_loss}


# ============================================================================
# 10. DATASET + BALANCED SAMPLER
# ============================================================================
def _resolve_path_column(paths, manifest_parent, base_dir):
    """Resolve every path in a manifest's `path` column to an on-disk path.

    Determines the resolution strategy once from a small sample, then applies
    it to the entire column with zero further filesystem calls. Critical for
    Kaggle where per-row os.path.exists() stalls for minutes.
    """
    sample = [p for p in paths.head(20) if p]

    if sample and all(os.path.isabs(p) for p in sample):
        return paths
    if base_dir is not None:
        return paths.map(
            lambda p: p if os.path.isabs(p) else os.path.join(base_dir, p))

    candidates = [
        lambda p: p,
        lambda p: os.path.join(manifest_parent, p),
        lambda p: os.path.join(os.path.dirname(manifest_parent), p),
    ]
    for fn in candidates:
        if sample and all(os.path.exists(fn(p)) for p in sample):
            return paths.map(
                lambda p: p if os.path.isabs(p) else fn(p))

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


def stratified_eval_subset(df, family_caps, default_cap=EVAL_CAP_DEFAULT,
                           seed=42):
    """Cap each attack family's rows for cost-effective evaluation.

    Deterministic (fixed seed) so every epoch scores the identical subset.
    """
    if not family_caps:
        return df.reset_index(drop=True)

    parts = []

    real = df[df["label"] == 0]
    real_cap = family_caps.get("real", default_cap)
    parts.append(real.sample(min(real_cap, len(real)), random_state=seed)
                 if len(real) > real_cap else real)

    spoof = df[df["label"] != 0]
    fam_col = (spoof["attack_type"].astype(str).str.strip()
               if "attack_type" in spoof.columns
               else pd.Series([""] * len(spoof), index=spoof.index))

    for fam, fam_rows in spoof.groupby(fam_col, sort=True):
        cap = family_caps.get(fam, default_cap)
        if len(fam_rows) <= cap:
            parts.append(fam_rows)
            continue

        if "attack_id" in fam_rows.columns:
            groups = [g for _, g in fam_rows.groupby(
                fam_rows["attack_id"].astype(str), sort=True)]
        else:
            groups = [fam_rows]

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
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def build_balanced_sampler(df, epoch_size=None):
    """Hierarchical WeightedRandomSampler:
    50% probability mass to Real, 50% to Spoofs (uniform over spoof generators).
    """
    is_real = (df["label"] == 0).values
    n_real = is_real.sum()
    n_spoof = len(df) - n_real

    weights = np.zeros(len(df), dtype=np.float64)

    # 1. Real samples share 0.5 total weight
    if n_real > 0:
        weights[is_real] = 0.5 / n_real

    # 2. Spoof generators share 0.5 total weight evenly
    if n_spoof > 0:
        spoof_df = df[~is_real]
        gen_col = spoof_df["generator_id"].astype(str) if "generator_id" in spoof_df.columns \
            else spoof_df.get("attack_type", pd.Series(["unknown"] * len(spoof_df))).astype(str)

        gen_counts = gen_col.value_counts()
        n_unique_gens = len(gen_counts)

        # Weight per sample in generator g = 0.5 / (n_unique_gens * count(g))
        spoof_sample_weights = gen_col.map(lambda g: 0.5 / (n_unique_gens * gen_counts[g])).values
        weights[~is_real] = spoof_sample_weights

    n = epoch_size or len(df)
    return WeightedRandomSampler(torch.from_numpy(weights), num_samples=n, replacement=True)


def build_v5_sampler(df, epoch_size=None):
    """50% real / 50% spoof, with the spoof MIX left exactly as built.

    This replaces V4's build_balanced_sampler, which spreads the spoof half
    uniformly over generators. That is right when you want every generator seen
    equally, but wrong here: V5's manifest is deliberately 65% chatterbox:clone /
    25% chatterbox:tts / 10% asvspoof5:*, and uniform-over-generators would
    flatten that to ~10% each across the 10 generators — handing the target
    generator a sixth of its intended weight and undoing the dataset build.
    """
    is_real = (df["label"] == 0).values
    n_real = int(is_real.sum())
    n_spoof = len(df) - n_real

    weights = np.zeros(len(df), dtype=np.float64)
    if n_real > 0:
        weights[is_real] = 0.5 / n_real
    if n_spoof > 0:
        weights[~is_real] = 0.5 / n_spoof

    n = epoch_size or len(df)
    return WeightedRandomSampler(
        torch.from_numpy(weights), num_samples=n, replacement=True)


class V4RawAudioDataset(Dataset):
    """V4 dataset: single manifest, waveform augmentation, generator_id.

    Returns (waveform, label, attack_idx, gen_idx, utterance_idx).

    Augmentation is applied on-the-fly during training:
      - Additive Gaussian noise (p=0.30, SNR 10-25 dB)
      - Gain variation (p=0.20, ±6 dB)
    """
    def __init__(self, manifest_csv, base_dir=None, fraction=1.0,
                 train=True, multi_window=None, max_windows=4,
                 family_caps=None, augment=True):
        super().__init__()
        if not os.path.exists(manifest_csv):
            raise FileNotFoundError(f"Manifest not found: {manifest_csv}")

        full_df = pd.read_csv(manifest_csv, keep_default_na=False)
        manifest_parent = os.path.dirname(os.path.abspath(manifest_csv))

        full_df['path'] = _resolve_path_column(
            full_df['path'], manifest_parent, base_dir)
        if 'attack_type' not in full_df.columns:
            full_df['attack_type'] = ""

        if fraction >= 1.0:
            self.df = full_df.reset_index(drop=True)
        else:
            real_df = full_df[full_df['label'] == 0]
            fake_df = full_df[full_df['label'] == 1]
            n_samples = max(
                int(min(len(real_df), len(fake_df)) * fraction), 1)
            self.df = pd.concat([
                real_df.sample(min(n_samples, len(real_df)),
                               random_state=42),
                fake_df.sample(min(n_samples, len(fake_df)),
                               random_state=42),
            ]).sample(frac=1.0, random_state=42).reset_index(drop=True)

        if family_caps:
            self.df = stratified_eval_subset(self.df, family_caps)

        self.train = train
        self.augment = augment and train
        self.max_windows = max_windows
        self.multi_window = (not train) if multi_window is None \
            else multi_window

        # --- Generator ID mapping (for DA head) ---
        if 'generator_id' in self.df.columns:
            spoof_mask = self.df['label'] == 1
            spoof_gens = sorted(
                self.df.loc[spoof_mask, 'generator_id'].unique().tolist())
            self.gen_to_idx = {g: i for i, g in enumerate(spoof_gens)}
            self.n_generators = len(self.gen_to_idx)
        else:
            self.gen_to_idx = None
            self.n_generators = 0

        # --- Expand rows into (row_index, window_index) items ---
        self.items = []
        if self.multi_window and "duration_sec" in self.df.columns:
            durations = pd.to_numeric(
                self.df["duration_sec"], errors="coerce")
            for i, dur in enumerate(durations):
                n_win = 1
                if pd.notna(dur) and dur > 2 * (CLIP_SAMPLES / SAMPLE_RATE):
                    n_win = min(
                        int(dur // (CLIP_SAMPLES / SAMPLE_RATE)),
                        self.max_windows)
                self.items.extend((i, w) for w in range(max(n_win, 1)))
        else:
            self.items = [(i, 0) for i in range(len(self.df))]

    def __len__(self):
        return len(self.items)

    @staticmethod
    def _tile_to_length(wav, target_len, fade_ms=10.0, sr=SAMPLE_RATE):
        """Loop a short clip up to target_len instead of zero-padding it.

        V5's dataset is 53% Chatterbox clips under 4s vs 9% of real clips (real
        audio runs long: LibriSpeech/ASVspoof5/ITW). F.pad's trailing zeros are
        an exact, bit-identical digital-silence run -- a trivially learnable
        shortcut standing in for "is this a Chatterbox clip", worth ~17.6% EER
        on its own by duration alone. Looping removes that artifact: the
        waveform never touches true zero, so there is no silence run to key on.

        The loop point itself would introduce a NEW artifact (an audible click
        at the seam, present on every repeat) if done as a raw concatenation.
        Equal-power crossfading the clip's tail into its head first makes the
        looped unit seamless, so tiling it does not hand the model a periodic
        click to key on instead of the padding shortcut it replaces.
        """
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

    def _standardize(self, data, sr, train, window=0):
        """-> float32 [64000] mono @ 16 kHz."""
        wav = torch.from_numpy(np.asarray(data, dtype=np.float32))
        if wav.dim() > 1:
            wav = wav.mean(dim=-1)

        if sr != SAMPLE_RATE:
            wav = aF.resample(wav, sr, SAMPLE_RATE)

        n = wav.shape[0]
        if n < CLIP_SAMPLES:
            return self._tile_to_length(wav, CLIP_SAMPLES)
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
        """Apply training-time waveform augmentation."""
        if not self.augment:
            return wav

        # Additive Gaussian noise
        if random.random() < AUG_NOISE_P:
            snr_db = random.uniform(*AUG_NOISE_SNR_RANGE)
            noise = torch.randn_like(wav)
            signal_power = wav.norm()
            noise_power = noise.norm()
            if noise_power > 1e-8:
                scale = signal_power / (noise_power * (10 ** (snr_db / 20)))
                wav = wav + noise * scale

        # Gain variation
        if random.random() < AUG_GAIN_P:
            gain_db = random.uniform(*AUG_GAIN_DB_RANGE)
            wav = wav * (10 ** (gain_db / 20))

        return wav

    def __getitem__(self, idx):
        row_idx, window = self.items[idx]
        row = self.df.iloc[row_idx]
        label = int(row['label'])

        # Attack family index (for per-family EER, not for training)
        attack_idx = ATTACK_TO_IDX.get(
            str(row.get('attack_type', "")).strip(), IGNORE_INDEX)
        if label == 0:
            attack_idx = IGNORE_INDEX

        # Generator index (for DA head)
        gen_idx = IGNORE_INDEX
        if self.gen_to_idx is not None and label == 1:
            gen_id = str(row.get('generator_id', ''))
            gen_idx = self.gen_to_idx.get(gen_id, IGNORE_INDEX)

        try:
            data, sr = sf.read(row['path'], dtype='float32', always_2d=False)
            wav = self._standardize(data, sr, self.train, window)
        except Exception as e:
            # V4: skip corrupt files by returning silence + printing a warning.
            # A future improvement: resample a different item instead.
            print(f"Warning: unreadable file ({row['path']}): {e}")
            wav = torch.zeros(CLIP_SAMPLES, dtype=torch.float32)

        wav = self._augment_waveform(wav)

        return wav, label, attack_idx, gen_idx, row_idx

    def attack_ids(self):
        """Per-item ASVspoof attack_id for per-attack EER breakdown."""
        if "attack_id" not in self.df.columns:
            return ["" for _ in self.items]
        col = self.df["attack_id"].astype(str).to_numpy()
        return [col[i] for i, _ in self.items]

    def generator_ids(self):
        """Per-item generator_id string, for V5's per-generator EER breakdown.

        Returned as strings rather than the DA head's integer indices, because
        V5 disables the DA head (gen_to_idx is None) but still wants to know how
        the model scores chatterbox:clone versus everything else.
        """
        if "generator_id" not in self.df.columns:
            return ["" for _ in self.items]
        col = self.df["generator_id"].astype(str).to_numpy()
        return [col[i] for i, _ in self.items]


# ============================================================================
# 11. METRICS (kept from V3)
# ============================================================================
def compute_eer(labels, scores):
    """Equal Error Rate + threshold."""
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
    """EER for one attack FAMILY, scored against ALL real samples."""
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
    """EER for one specific ASVspoof attack ID (e.g. A13), vs all real."""
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    attack_ids = np.asarray(attack_ids, dtype=object)

    keep = (labels == 0) | ((labels == 1) & (attack_ids == target_id))
    n_spoof = int(((labels == 1) & (attack_ids == target_id)).sum())
    if n_spoof == 0 or len(np.unique(labels[keep])) < 2:
        return float("nan"), 0
    eer, _ = compute_eer(labels[keep], scores[keep])
    return eer, n_spoof


def per_generator_eer(labels, scores, generator_ids, target_gen):
    """EER for one generator (e.g. chatterbox:clone), scored against ALL real.

    V5's headline diagnostic. Per-FAMILY EER is too coarse here: chatterbox:clone
    and the asvspoof5:A0x slice are both CLONE-family, but only the first is the
    thing V5 is supposed to memorize, so they have to be reported apart.
    """
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    generator_ids = np.asarray(generator_ids, dtype=object)

    keep = (labels == 0) | ((labels == 1) & (generator_ids == target_gen))
    n_spoof = int(((labels == 1) & (generator_ids == target_gen)).sum())
    if n_spoof == 0 or len(np.unique(labels[keep])) < 2:
        return float("nan"), 0
    eer, _ = compute_eer(labels[keep], scores[keep])
    return eer, n_spoof


def aggregate_by_utterance(utt_ids, labels, scores, attacks, attack_ids):
    """Collapse per-window scores to ONE score per utterance (mean)."""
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
# 12. INSTRUMENTATION HELPERS
# ============================================================================
def grad_norm(params):
    """L2 norm of gradients for a parameter group."""
    total = 0.0
    for p in params:
        if p.grad is not None:
            total += p.grad.data.norm(2).item() ** 2
    return total ** 0.5


# ============================================================================
# 13. TRAIN / VALIDATE
# ============================================================================
def train_epoch(model, dataloader, optimizer, scaler, scheduler, ce_criterion,
                device, epoch, clip_params, param_groups_for_logging):
    model.train()
    running_loss = 0.0
    n_batches = 0
    n_skipped = 0

    model_core = model.module if hasattr(model, 'module') else model

    # DA alpha ramp: 0 → 1 over DA_RAMP_EPOCHS, advanced per OPTIMIZER STEP.
    #
    # This used to be computed once per epoch from a 1-indexed counter:
    #     progress = min(epoch / DA_RAMP_EPOCHS, 1.0)
    # which put epoch 1 at progress 1/3 → alpha 0.931. The "ramp" therefore
    # started at ~93% strength on the very first batch and was a 3-value
    # staircase (0.931 → 0.997 → 0.9999), so the embedding took essentially
    # full adversarial pressure while it was still randomly initialized —
    # exactly what the ramp exists to prevent. DANN's schedule is a function of
    # total training progress, not of epoch index, so it is now stepped with the
    # optimizer and starts at a true 0.0.
    steps_per_epoch = max(len(dataloader) // GRAD_ACCUM_STEPS, 1)
    ramp_total = max(DA_RAMP_EPOCHS * steps_per_epoch, 1)
    step_offset = (epoch - 1) * steps_per_epoch

    accum_loss = torch.tensor(0.0, device=device)
    accum_parts = {"ce": 0.0, "da": 0.0}
    accum_count = 0
    da_alpha = 0.0

    for batch_idx, (audio, labels, attacks, gen_ids, _utt) in enumerate(
            dataloader):
        audio = audio.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        gen_ids = gen_ids.to(device, non_blocking=True)

        # Must be set BEFORE the forward pass: the GRL reads model.da_alpha.
        progress = min((step_offset + n_batches) / ramp_total, 1.0)
        da_alpha = 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0
        model_core.da_alpha = da_alpha

        with torch.amp.autocast('cuda', enabled=USE_AMP):
            outputs = model(audio)
            loss, parts = compute_losses(
                outputs, labels, gen_ids, ce_criterion)
            loss = loss / GRAD_ACCUM_STEPS

        if not torch.isfinite(loss):
            n_skipped += 1
            print(f"  [warn] epoch {epoch} batch {batch_idx}: "
                  f"non-finite loss, batch skipped")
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

            # --- Per-step instrumentation ---
            log = {
                "train/batch_total_loss": step_loss,
                "train/batch_ce_loss": accum_parts["ce"],
                "train/batch_da_loss": accum_parts["da"],
                "train/da_alpha": da_alpha,
                "train/lr_lora": optimizer.param_groups[0]['lr'],
                "epoch_progress": epoch + (batch_idx / max(
                    len(dataloader), 1)),
            }

            # Gradient norms per branch (every 200 steps)
            if n_batches % 200 == 0:
                for name, params in param_groups_for_logging.items():
                    log[f"grad/{name}"] = grad_norm(params)

                # Embedding statistics
                emb = outputs["embedding"].float().detach()
                log["feat/embedding_norm"] = emb.norm(
                    dim=-1).mean().item()
                log["feat/embedding_std"] = emb.std().item()

                # DA effectiveness
                if outputs["da_logits"] is not None:
                    valid = gen_ids != IGNORE_INDEX
                    if valid.any():
                        da_pred = outputs["da_logits"][valid].argmax(-1)
                        da_acc = (
                            da_pred == gen_ids[valid]).float().mean().item()
                        log["da/generator_acc"] = da_acc
                        log["da/domain_confusion"] = 1.0 - da_acc

            wandb.log(log)

            # NOTE: print BEFORE clearing accum_parts. Resetting first made the
            # console always report "CE: 0.0000, DA: 0.0000" even though both
            # components were real and nonzero (W&B, logged above, had the
            # correct values all along).
            # V5 drops the DA/alpha columns: the head is off, so they are
            # constant zero and only clutter the log.
            if n_batches % 50 == 0:
                print(
                    f"Epoch [{epoch}] Step [{n_batches}] "
                    f"Loss: {step_loss:.4f} "
                    f"(CE: {accum_parts['ce']:.4f})")

            accum_loss = torch.tensor(0.0, device=device)
            accum_parts = {"ce": 0.0, "da": 0.0}

    if n_skipped:
        print(f"  [warn] epoch {epoch}: skipped {n_skipped} "
              f"non-finite batch(es)")
    return running_loss / max(n_batches, 1)


def validate_epoch(model, dataloader, ce_criterion, device,
                   attack_ids=None, aggregate=False, label="val",
                   generator_ids=None):
    """Returns overall, per-family and (V5) per-generator metrics."""
    model.eval()
    val_loss = 0.0
    n_batches = 0

    all_labels, all_scores = [], []
    all_attacks, all_utts = [], []

    with torch.no_grad():
        for batch_idx, batch_data in enumerate(dataloader):
            # Handle both 4-tuple (v3 compat) and 5-tuple (v4)
            if len(batch_data) == 5:
                audio, labels, attacks, _gen, utts = batch_data
            else:
                audio, labels, attacks, utts = batch_data

            audio = audio.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast('cuda', enabled=USE_AMP):
                outputs = model(audio)

            ce_loss = ce_criterion(outputs["logits"], labels)
            if torch.isfinite(ce_loss):
                val_loss += ce_loss.item()
                n_batches += 1

            probs = F.softmax(outputs["logits"].float(), dim=-1)
            scores = probs[:, 1].cpu().numpy()

            all_labels.extend(labels.cpu().numpy())
            all_scores.extend(scores)
            all_attacks.extend(attacks.cpu().numpy())
            all_utts.extend(utts.cpu().numpy())

            if batch_idx % 50 == 0:
                print(f"  [{label}] batch [{batch_idx}/{len(dataloader)}]")

    avg_loss = val_loss / max(n_batches, 1)

    ids_per_item = attack_ids if attack_ids is not None \
        else ["" for _ in all_labels]
    gens_per_item = generator_ids if generator_ids is not None \
        else ["" for _ in all_labels]

    if aggregate:
        agg_labels, agg_scores, agg_attacks, agg_ids = \
            aggregate_by_utterance(
                all_utts, all_labels, all_scores, all_attacks, ids_per_item)
        # Same grouping, same order -- reuse it to collapse generator ids too.
        _, _, _, agg_gens = aggregate_by_utterance(
            all_utts, all_labels, all_scores, all_attacks, gens_per_item)
    else:
        agg_labels, agg_scores = all_labels, all_scores
        agg_attacks, agg_ids = all_attacks, ids_per_item
        agg_gens = gens_per_item

    eer, thresh = compute_eer(agg_labels, agg_scores)

    metrics = {
        "val_loss": avg_loss,
        "ce_eer": eer,
        "ce_thresh": thresh,
        "n_windows": len(all_labels),
        "n_utterances": len(agg_labels),
    }

    labels_np = np.asarray(agg_labels)
    attacks_np = np.asarray(agg_attacks)

    for name in ATTACK_CLASSES:
        idx = ATTACK_TO_IDX[name]
        present = int(((labels_np == 1) & (attacks_np == idx)).sum())
        metrics[f"{name.lower()}_n"] = present
        metrics[f"{name.lower()}_eer"] = (
            per_attack_eer(agg_labels, agg_scores, agg_attacks, name)
            if present else float("nan"))

    # Per-attack-ID EER: generalization ACROSS VC systems
    metrics["per_attack"] = {}
    for aid in REPORT_ATTACK_IDS:
        eer_val, n = per_attack_id_eer(agg_labels, agg_scores, agg_ids, aid)
        if n:
            metrics["per_attack"][aid] = {"eer": eer_val, "n": n}

    # V5 headline: per-generator EER. Every generator actually present is
    # reported, not just REPORT_GENERATORS, so the asvspoof5:* control slice
    # shows up without having to be enumerated.
    metrics["per_generator"] = {}
    present_gens = sorted({g for g, lb in zip(agg_gens, agg_labels)
                           if lb == 1 and str(g)})
    for gen in present_gens:
        eer_val, n = per_generator_eer(agg_labels, agg_scores, agg_gens, gen)
        if n:
            metrics["per_generator"][gen] = {"eer": eer_val, "n": n}

    return metrics


def print_dashboard(epoch, train_loss, m, vc_dev=None, clone_dev=None):
    """Per-epoch dashboard. V5 leads with per-GENERATOR EER."""
    print(f"\n{'=' * 68}")
    print(f"Epoch {epoch} Summary")
    print(f"{'=' * 68}")
    print(f"Train Loss: {train_loss:.4f} | Val Loss: {m['val_loss']:.4f}")
    print(f"Overall CE-EER: {m['ce_eer'] * 100:.2f}%  "
          f"(thr {m['ce_thresh']:.4f})   <- selection metric")
    if m.get("n_windows") != m.get("n_utterances"):
        print(f"  ({m['n_windows']:,} windows aggregated to "
              f"{m['n_utterances']:,} utterances)")

    if m.get("per_generator"):
        print("\n  Per-generator EER (vs all real):")
        for gen, info in sorted(m["per_generator"].items()):
            star = "  <- TARGET" if gen == "chatterbox:clone" else ""
            print(f"    {gen:<22}: EER {info['eer'] * 100:6.2f}%   "
                  f"n={info['n']:<7}{star}")

    print("\n  Per-family EER:")
    for name in ATTACK_CLASSES:
        key = name.lower()
        n = m.get(f"{key}_n", 0)
        if n == 0:
            continue
        print(f"    {name:<12}: EER {m[f'{key}_eer'] * 100:6.2f}%   "
              f"n={n:<7}")

    print("\n  NOTE: dev shares speakers with train by design. This is an "
          "overfit check,\n        not a generalization measurement.")
    print(f"{'=' * 68}\n")


# ============================================================================
# 14. CHECKPOINTING
# ============================================================================
def collect_trainable_state(model):
    """State dict of trainable parameters plus buffers of trainable modules."""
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
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Initializing V5 Chatterbox specialist on {device} ...")

    torch.backends.cudnn.benchmark = True

    if not os.path.exists(TRAIN_MANIFEST):
        raise FileNotFoundError(
            f"{TRAIN_MANIFEST} not found. Run build_v5_dataset.py first.")
    train_full_df = pd.read_csv(TRAIN_MANIFEST, keep_default_na=False)

    if 'generator_id' in train_full_df.columns:
        gens = train_full_df[train_full_df['label'] == 1]['generator_id'].unique()
        print(f"Training manifest holds {len(gens)} spoof generators: "
              f"{sorted(gens)[:4]}{' ...' if len(gens) > 4 else ''}")

    # DA head OFF. n_generators=0 makes DeepfakeDetectorV4 set da_head = None,
    # so no gradient-reversal path is built at all. V5 wants to LEARN the
    # Chatterbox fingerprint; the GRL exists to erase exactly that.
    n_generators = 0
    print("DA head disabled (V5 optimizes for generator specificity, "
          "not invariance)")

    model = DeepfakeDetectorV4(n_generators=n_generators).to(device)
    model_core = model

    trainable = sum(p.numel() for p in model_core.parameters()
                    if p.requires_grad)
    total = sum(p.numel() for p in model_core.parameters())
    print(f"Model loaded: {trainable:,} trainable / {total:,} total "
          f"parameters")

    wandb.init(
        project=WANDB_PROJECT,
        name=WANDB_RUN_NAME,
        config={
            "num_epochs": NUM_EPOCHS, "batch_size": BATCH_SIZE,
            "grad_accum": GRAD_ACCUM_STEPS, "use_amp": USE_AMP,
            "objective": "overfit Chatterbox clone detection (no generalization)",
            "architecture": (
                "WavLM(LoRA)+LogMel+SincRaw → BiCrossAttn → "
                "HeteroGAT(160), DA head OFF"),
            "lora_r": LORA_R, "lora_alpha": LORA_ALPHA,
            "lora_layers": LORA_LAYERS,
            "cross_attn_heads": CROSS_ATTN_HEADS,
            "gat_hidden": GAT_HIDDEN,
            "embedding_dim": EMBEDDING_DIM,
            "da_lambda": DA_LAMBDA, "da_ramp_epochs": DA_RAMP_EPOCHS,
            "n_generators": n_generators,
            "sample_rate": SAMPLE_RATE,
            "augmentation": {
                "noise_p": AUG_NOISE_P, "gain_p": AUG_GAIN_P,
                "spec_freq_mask": AUG_SPEC_FREQ_MASK_PARAM,
                "spec_time_mask": AUG_SPEC_TIME_MASK_PARAM,
            },
            "lr": {
                "lora": LR_LORA, "ssl_head": LR_SSL_HEAD,
                "branches": LR_BRANCHES, "classifier": LR_CLASSIFIER,
                "da_head": LR_DA_HEAD,
            },
            "trainable_params": trainable,
        },
    )

    ce_criterion = nn.CrossEntropyLoss().to(device)
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)

    # --- Per-group parameter organization ---
    lora_params, ssl_head_params = [], []
    raw_params, mel_params = [], []
    classifier_params, da_params = [], []
    other_params = []

    for name, param in model_core.named_parameters():
        if not param.requires_grad:
            continue
        if "wavlm" in name and "lora" in name:
            lora_params.append(param)
        elif "wavlm" in name:
            ssl_head_params.append(param)
        elif "raw_branch" in name or "sinc" in name:
            raw_params.append(param)
        elif "mel_branch" in name:
            mel_params.append(param)
        elif "classifier" in name:
            classifier_params.append(param)
        elif "da_head" in name:
            da_params.append(param)
        else:
            other_params.append(param)

    # Separate decay/no-decay within each group
    def _split_decay(params, lr, name):
        decay, no_decay = [], []
        for p in params:
            if p.ndim <= 1:
                no_decay.append(p)
            else:
                decay.append(p)
        groups = []
        if decay:
            groups.append({"params": decay, "lr": lr,
                           "weight_decay": WEIGHT_DECAY, "name": f"{name}"})
        if no_decay:
            groups.append({"params": no_decay, "lr": lr,
                           "weight_decay": 0.0,
                           "name": f"{name}_nodecay"})
        return groups

    opt_groups = []
    opt_groups.extend(_split_decay(lora_params, LR_LORA, "lora"))
    opt_groups.extend(_split_decay(ssl_head_params, LR_SSL_HEAD, "ssl_head"))
    opt_groups.extend(_split_decay(raw_params, LR_BRANCHES, "raw"))
    opt_groups.extend(_split_decay(mel_params, LR_BRANCHES, "mel"))
    opt_groups.extend(_split_decay(
        classifier_params, LR_CLASSIFIER, "classifier"))
    opt_groups.extend(_split_decay(da_params, LR_DA_HEAD, "da"))
    opt_groups.extend(_split_decay(
        other_params, LR_CLASSIFIER, "other"))

    optimizer = torch.optim.AdamW(opt_groups)

    clip_params = [p for p in model_core.parameters() if p.requires_grad]

    # For gradient norm logging
    param_groups_for_logging = {
        "wavlm_lora": lora_params,
        "raw_branch": raw_params,
        "mel_branch": mel_params,
        "classifier": classifier_params,
    }
    if da_params:
        param_groups_for_logging["da_head"] = da_params

    # --- Scheduler ---
    total_steps = NUM_EPOCHS * (len(train_full_df) // (
        BATCH_SIZE * GRAD_ACCUM_STEPS))
    warmup_steps = int(0.05 * total_steps)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(
            total_steps - warmup_steps, 1)
        return max(1e-6 / LR_CLASSIFIER,
                   0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_eer = float('inf')
    patience_counter = 0

    # --- Eval loaders ---
    def _loader(path, fraction=1.0, caps=None):
        if not os.path.exists(path):
            return None, None
        ds = V4RawAudioDataset(
            path, fraction=fraction, train=False, family_caps=caps,
            augment=False)
        return ds, DataLoader(
            ds, batch_size=EVAL_BATCH_SIZE, shuffle=False,
            num_workers=NUM_WORKERS, pin_memory=True,
            persistent_workers=NUM_WORKERS > 0,
            prefetch_factor=4 if NUM_WORKERS > 0 else None)

    val_dataset, val_loader = _loader(
        VAL_MANIFEST, caps=DEV_EVAL_CAPS)
    if val_loader is None:
        raise FileNotFoundError(
            f"{VAL_MANIFEST} not found — run build_v5_dataset.py first.")
    val_ids = val_dataset.attack_ids()
    val_gens = val_dataset.generator_ids()
    print(f"Validation set: {len(val_dataset):,} windows")

    # --- Training dataset + sampler (real/spoof balance, spoof mix preserved) ---
    train_dataset = V4RawAudioDataset(
        TRAIN_MANIFEST, train=True, augment=True)
    sampler = build_v5_sampler(train_dataset.df)
    print(f"Training set: {len(train_dataset):,} samples")
    spoof_mix = train_dataset.df[
        train_dataset.df["label"] == 1]["generator_id"].value_counts()
    for gen, n in spoof_mix.items():
        print(f"    {gen:<24} {n:>7,}  ({100 * n / spoof_mix.sum():.1f}% of spoof)")

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, sampler=sampler,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)

    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch} | Training samples: {len(train_dataset):,}")

        t_epoch = time.perf_counter()

        t0 = time.perf_counter()
        train_loss = train_epoch(
            model, train_loader, optimizer, scaler, scheduler, ce_criterion,
            device, epoch, clip_params, param_groups_for_logging)
        t_train = time.perf_counter() - t0

        t0 = time.perf_counter()
        m = validate_epoch(
            model, val_loader, ce_criterion, device,
            attack_ids=val_ids, aggregate=True, label="dev",
            generator_ids=val_gens)
        t_dev = time.perf_counter() - t0

        vc_dev_m = clone_dev_m = None   # V5 emits no diagnostic sub-sets
        t_total = time.perf_counter() - t_epoch

        print_dashboard(epoch, train_loss, m)
        print(f"  Timing: train {t_train:.1f}s | dev {t_dev:.1f}s | "
              f"epoch {t_total:.1f}s")

        # --- Checkpoint selection: overall CE-EER ---
        # V4 selected on macro-EER across four families with a VC guard. V5's
        # data has no VC or CODEC family, so that average would run over one or
        # two entries and the guard over none. The binary real/fake question IS
        # the objective here, so it is also the selection metric.
        selection_eer = m["ce_eer"]
        clone_info = m.get("per_generator", {}).get("chatterbox:clone")
        clone_eer = clone_info["eer"] if clone_info else float("nan")

        # W&B logging
        log = {
            "epoch": epoch, "train/epoch_loss": train_loss,
            "time/train_sec": t_train, "time/dev_sec": t_dev,
            "time/epoch_sec": t_total,
            "val/epoch_loss": m["val_loss"],
            "val/ce_eer": m["ce_eer"],
            "val/ce_threshold": m["ce_thresh"],
            "val/chatterbox_clone_eer": clone_eer,
        }
        for name in ATTACK_CLASSES:
            key = name.lower()
            log[f"val/{key}_eer"] = m[f"{key}_eer"]
        for gen, info in m.get("per_generator", {}).items():
            log[f"val/gen_{gen.replace(':', '_')}_eer"] = info["eer"]
        wandb.log(log)

        # --- Save checkpoint ---
        if np.isnan(selection_eer):
            print("Warning: selection metric is NaN, skipping.")
        elif selection_eer < best_eer:
            best_eer = selection_eer
            patience_counter = 0
            print(f"New best CE-EER: {selection_eer * 100:.2f}%  "
                  f"(chatterbox:clone {clone_eer * 100:.2f}%). "
                  f"Saving checkpoint...")

            checkpoint = {
                'epoch': epoch,
                'model_config': {
                    'wavlm_pretrained': WAVLM_PRETRAINED,
                    'lora_r': LORA_R, 'lora_alpha': LORA_ALPHA,
                    'lora_target_modules': LORA_TARGET_MODULES,
                    'lora_layers': LORA_LAYERS,
                    'cross_attn_heads': CROSS_ATTN_HEADS,
                    'gat_hidden': GAT_HIDDEN,
                    'embedding_dim': EMBEDDING_DIM,
                    'raw_dim': RAW_DIM, 'mel_dim': MEL_DIM,
                    'n_generators': n_generators,
                    'da_lambda': DA_LAMBDA,
                    'sample_rate': SAMPLE_RATE,
                    'clip_samples': CLIP_SAMPLES,
                    'attack_classes': ATTACK_CLASSES,
                    'label_map': {0: "bonafide_real", 1: "spoofed_fake"},
                },
                'model_state_dict': collect_trainable_state(model_core),
                'ce_optimal_threshold': m["ce_thresh"],
                'val_metrics': {k: float(v) for k, v in m.items()
                                if isinstance(v, (int, float))},
                'per_generator_eer': m.get("per_generator", {}),
                'selection_metric': 'overall CE-EER',
                'caveat': ('v5_dataset train/dev share speakers by design; '
                           'these EERs are an overfit check on the Chatterbox '
                           'generator, NOT a generalization measurement'),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
            }
            torch.save(checkpoint, OUTPUT_CHECKPOINT)

            artifact = wandb.Artifact(
                name="detector-best-v5", type="model",
                description=f"Best V5 Chatterbox specialist (Epoch {epoch})",
                metadata={"epoch": epoch, "ce_eer": m["ce_eer"],
                          "chatterbox_clone_eer": clone_eer},
            )
            artifact.add_file(OUTPUT_CHECKPOINT)
            wandb.log_artifact(artifact)
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"\nEarly stopping: no improvement for "
                      f"{EARLY_STOP_PATIENCE} epochs.")
                break

    # V5's dev set is scored uncapped every epoch already (DEV_EVAL_CAPS=None),
    # so there is no separate "final uncapped evaluation" pass to run.

    print("\nTraining complete.")
    print(f"Best dev CE-EER: {best_eer * 100:.2f}%  -> {OUTPUT_CHECKPOINT}")
    print("Reminder: train and dev share speakers by design. This measures how "
          "well the\nmodel memorized the Chatterbox fingerprint, not whether it "
          "generalizes.")
    wandb.finish()


# ============================================================================
# 16. SELF-TEST  (python model_trainer-v4.py --self-test)
# ============================================================================
def run_self_test():
    """Shape contract, loss finiteness, gradient reversal, SincConv check."""
    print("=" * 62)
    print("V4 SELF-TEST")
    print("=" * 62)
    ok = True

    print("\n[1/5] Building model (CPU, n_generators=4)...")
    model = DeepfakeDetectorV4(n_generators=4)
    trainable = sum(p.numel() for p in model.parameters()
                    if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"      {trainable:,} trainable / {total:,} total parameters")

    print("\n[2/5] Forward pass + shape contract...")
    model.eval()
    model.da_alpha = 1.0
    x = torch.randn(2, CLIP_SAMPLES)
    with torch.no_grad():
        out = model(x)
    expected = {
        "logits": (2, 2),
        "embedding": (2, EMBEDDING_DIM),
        "da_logits": (2, 4),
    }
    for key, shape in expected.items():
        got = tuple(out[key].shape) if out[key] is not None else None
        status = "PASS" if got == shape else "FAIL"
        ok = ok and (got == shape)
        print(f"      [{status}] {key:<20} {got} (expected {shape})")

    print("\n[3/5] Loss finiteness (CE + DA)...")
    model.train()
    model.da_alpha = 1.0
    labels = torch.tensor([0, 1])
    gen_ids = torch.tensor([IGNORE_INDEX, 2])
    ce_criterion = nn.CrossEntropyLoss()
    out = model(x)
    loss, parts = compute_losses(out, labels, gen_ids, ce_criterion)
    finite = bool(torch.isfinite(loss))
    print(f"      [{'PASS' if finite else 'FAIL'}] total loss: "
          f"{loss.item():.4f} (CE: {parts['ce'].item():.4f}, "
          f"DA: {parts['da'].item():.4f})")
    ok = ok and finite

    loss.backward()
    grad_ok = all(torch.isfinite(p.grad).all()
                  for p in model.parameters()
                  if p.requires_grad and p.grad is not None)
    print(f"      [{'PASS' if grad_ok else 'FAIL'}] all gradients finite")
    ok = ok and grad_ok

    print("\n[4/5] Gradient reversal layer check...")
    # The DA head should produce REVERSED gradients on the embedding
    model.zero_grad()
    model.da_alpha = 1.0
    out2 = model(x)
    da_loss = compute_da_loss(out2["da_logits"], torch.tensor([0, 1]))
    da_loss.backward()
    # Check that at least some grads exist on the classifier head
    has_da_grads = any(p.grad is not None and p.grad.abs().sum() > 0
                       for p in model.classifier.parameters()
                       if p.requires_grad)
    # GRL should flow gradients through the embedding
    print(f"      [{'PASS' if has_da_grads else 'WARN'}] "
          f"DA gradients reach classifier layers")

    print("\n[5/5] SincConv filter check...")
    sinc = model.raw_branch.sinc_stem
    low = sinc.min_low_hz + torch.abs(sinc.low_hz_)
    high = torch.clamp(
        low + sinc.min_band_hz + torch.abs(sinc.band_hz_),
        max=sinc.sample_rate / 2.0)
    freq_ok = bool((low > 0).all() and (high > low).all()
                   and (high <= sinc.sample_rate / 2.0).all())
    print(f"      [{'PASS' if freq_ok else 'FAIL'}] "
          f"SincConv: {sinc.out_channels} filters, "
          f"freq range [{low.min().item():.0f}, "
          f"{high.max().item():.0f}] Hz")
    ok = ok and freq_ok

    print("\n" + "=" * 62)
    print(f"SELF-TEST {'PASSED' if ok else 'FAILED'}")
    print("=" * 62)
    return ok


if __name__ == "__main__":
    import sys
    if "--self-test" in sys.argv:
        sys.exit(0 if run_self_test() else 1)
    run_training_pipeline()
