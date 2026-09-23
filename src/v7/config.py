"""Shared constants for the V7 ASVspoof5 detector candidate.

V6 inverted V5's objective. V5 deliberately overfit one generator (Chatterbox) and
its dev set shared speakers with train by design, so its numbers measured
memorization, not generalization. V7 uses the same ASVspoof5 partitions as V6,
which are disjoint on every axis that matters.

Verified against the protocol files on disk (zero overlap on all three pairs):

    split  partition  attacks      speakers  codecs   role
    train  train      A01-A08 (8)  400       none     fit
    dev    dev        A09-A16 (8)  785       none     model selection (UNSEEN)
    eval   eval       A17-A32 (16) 737       C01-C11  final test (UNSEEN)

Every dev and eval number is therefore a real generalization measurement: unseen
attacks, unseen speakers, and -- on eval -- unseen codecs too.
"""

import os
from pathlib import Path

# V7 reads the already-built V6 export. Raw corpus/protocol paths and capping
# budgets belong to src/v6/build_dataset.py, not this training configuration.

def _manifest_dir():
    """Use an explicit input root or discover the single mounted export on Kaggle."""
    if os.environ.get("V7_MANIFEST_DIR"):
        return Path(os.environ["V7_MANIFEST_DIR"])
    local = Path("v6_kaggle_export/manifests")
    if local.exists():
        return local
    matches = list(Path("/kaggle/input").glob("*/manifests/train_manifest.csv"))
    if len(matches) == 1:
        return matches[0].parent
    if len(matches) > 1:
        raise RuntimeError("Multiple Kaggle manifests found; set V7_MANIFEST_DIR")
    return local


_MANIFEST_DIR = _manifest_dir()
TRAIN_MANIFEST = str(_MANIFEST_DIR / "train_manifest.csv")
VAL_MANIFEST = str(_MANIFEST_DIR / "dev_manifest.csv")
EVAL_MANIFEST = str(_MANIFEST_DIR / "eval_manifest.csv")
OUTPUT_CHECKPOINT = "best_detector_v7.pth"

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
# That is precisely the inductive bias the A09-A32 generalization claim needs --
# and precisely what V5 did NOT want, since V5 was built to memorize one generator.
DA_ENABLED = False
DA_LAMBDA = 0.0
DA_RAMP_EPOCHS = 3              # alpha 0 -> 1, stepped per optimizer step

# -- Sampling --
# 50% real / 50% spoof, with the spoof half spread UNIFORMLY over the 8 training
# attacks so no single generator dominates the gradient.
SAMPLER_REAL_SHARE = 0.5

# -- Augmentation --
AUG_NOISE_P = 0.30
AUG_NOISE_SNR_RANGE = (10, 25)  # dB
AUG_GAIN_P = 0.20
AUG_GAIN_DB_RANGE = (-6, 6)
AUG_SPEC_FREQ_MASK_PARAM = 12
AUG_SPEC_TIME_MASK_PARAM = 30

# Channel/codec augmentation. train and dev carry NO codec; eval applies 11
# (C01-C11) to ~75% of its rows, so an un-augmented model meets compression for
# the first time at test. Real codec round-trips are used when FFmpeg is present
# (typical on Kaggle); otherwise dependency-free DSP approximations stand in --
# see dataset.py, which reports which path it took rather than pretending.
AUG_CODEC_P = 0.35
AUG_CODEC_FORMATS = ["mp3", "ogg"]
AUG_MULAW_P = 0.15
AUG_BANDLIMIT_P = 0.20
AUG_BANDLIMIT_RATES = [8000, 11025]

# -- Evaluation --
EVAL_BATCH_SIZE = 128
MIN_ATTACK_N = 100              # below this an attack's EER is reported but flagged

# -- Learning rates (per parameter group) --
LR_LORA = 1e-5
LR_SSL_HEAD = 3e-5
LR_BRANCHES = 5e-5
LR_CLASSIFIER = 1e-4
LR_DA_HEAD = 1e-4
WEIGHT_DECAY = 1e-4

# -- W&B --
WANDB_PROJECT = "telephony-deepfake-detector"
WANDB_RUN_NAME = "v7-asvspoof5-robust-selection"
WANDB_ENTITY = None  # Set to your W&B username/team (e.g. "my-user" or "my-team"), or None for default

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
