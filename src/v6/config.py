"""Shared constants for the V6 ASVspoof5 attack-generalization detector.

V6 inverts V5's objective. V5 deliberately overfit one generator (Chatterbox) and
its dev set shared speakers with train by design, so its numbers measured
memorization, not generalization. V6 trains and evaluates on ASVspoof5 ONLY, using
that corpus's canonical partitions, which are disjoint on every axis that matters.

Verified against the protocol files on disk (zero overlap on all three pairs):

    split  partition  attacks      speakers  codecs   role
    train  train      A01-A08 (8)  400       none     fit
    dev    dev        A09-A16 (8)  785       none     model selection (UNSEEN)
    eval   eval       A17-A32 (16) 737       C01-C11  final test (UNSEEN)

Every dev and eval number is therefore a real generalization measurement: unseen
attacks, unseen speakers, and -- on eval -- unseen codecs too.
"""

from pathlib import Path

# -- Corpus layout --
DATA_ROOT = Path("audio_deepfake_datasets")
ASV5_ROOT = DATA_ROOT / "ASVspoof_5"
PROTOCOL_DIR = ASV5_ROOT / "protocols"

# partition -> (protocol file, audio directory)
PARTITIONS = {
    "train": ("ASVspoof5.train.tsv", ASV5_ROOT / "train" / "flac_T"),
    "dev": ("ASVspoof5.dev.track_1.tsv", ASV5_ROOT / "dev" / "flac_D"),
    "eval": ("ASVspoof5.eval.track_1.tsv", ASV5_ROOT / "eval" / "flac_E_eval"),
}

# Protocol columns (10, space-separated):
#   0 speaker  1 utt_id  2 gender  3 codec_id  4 codec_quality
#   5 pre-codec source id (eval only)  6 acoustic_condition  7 attack_id
#   8 label  9 unused
#
# WARNING -- acoustic_condition is a PERFECT label giveaway: it is "-" for 100% of
# bonafide rows and AC1/AC2/AC3 for 100% of spoof rows, in every partition
# (measured). It is carried into the manifest for auditing only and must NEVER
# reach the model as a feature. Same for attack_id and codec_id: reporting keys,
# never inputs.
PROTO_COLS = {
    "speaker": 0, "utt": 1, "gender": 2, "codec": 3, "codec_quality": 4,
    "source_utt": 5, "acoustic_condition": 6, "attack": 7, "label": 8,
}

# -- Output layout --
OUT_ROOT = Path("v6_dataset")
MANIFEST_DIR = OUT_ROOT / "manifests"
REPORT_DIR = OUT_ROOT / "reports"
EXPORT_ROOT = Path("v6_kaggle_export")

TRAIN_MANIFEST = "v6_kaggle_export/manifests/train_manifest.csv"
VAL_MANIFEST = "v6_kaggle_export/manifests/dev_manifest.csv"
EVAL_MANIFEST = "v6_kaggle_export/manifests/eval_manifest.csv"
OUTPUT_CHECKPOINT = "best_detector_v6.pth"

MANIFEST_COLUMNS = [
    "path", "label", "attack_id", "attack_family", "speaker_id", "codec_id",
    "acoustic_condition", "partition", "duration_sec", "sample_rate",
]

# -- Dataset budgets --
# The full corpus is ~142 GB (train 37.3 / dev 19.6 / eval 85.6), far past what is
# practical to upload. These budgets are the main knob; build_dataset.py prints the
# projected export size so they can be retuned in one pass.
RANDOM_SEED = 1337
TRAIN_REAL_BUDGET = 18_000      # of 18,797 available -- effectively all of them
TRAIN_SPOOF_BUDGET = 20_000     # spread evenly over A01-A08 -> 2,500 each
DEV_REAL_BUDGET = 4_000
DEV_SPOOF_BUDGET = 6_000        # over A09-A16 -> 750 each
EVAL_REAL_BUDGET = 6_000
EVAL_SPOOF_BUDGET = 12_000      # over A17-A32 -> 750 each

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
DA_ENABLED = True
DA_LAMBDA = 0.2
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
WANDB_RUN_NAME = "v6-asvspoof5-generalization"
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
