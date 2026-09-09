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

