"""Frozen constants shared by the audio front end, calibrators and metrics."""
from __future__ import annotations

import math

SAMPLE_RATE = 16000
CLIP_SECONDS = 4.0
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)
EVAL_MAX_WINDOWS = 4

# ASVspoof 5 Track 1 detection cost: prior of spoof, cost of a miss, cost of a false accept.
DCF_P_SPOOF = 0.05
DCF_C_MISS = 1.0
DCF_C_FA = 10.0
DCF_LLR_THRESHOLD = math.log((1.0 - DCF_P_SPOOF) * DCF_C_MISS / (DCF_P_SPOOF * DCF_C_FA))

BACKBONE_ALIASES = {
    "wavlm_base_plus": "microsoft/wavlm-base-plus",
    "wavlm_large": "microsoft/wavlm-large",
    "xlsr_300m": "facebook/wav2vec2-xls-r-300m",
    "hubert_large": "facebook/hubert-large-ll60k",
}

SUPPORTED_ARCHS = ("mhfa_disp", "sls_aasist", "nes2net_x")
