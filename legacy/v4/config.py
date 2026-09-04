"""Shared constants for the V4 artifact-focused, generator-invariant detector.

V4 vs V3: LFCC -> LogMel (full-band), Conv1d+MaxPool raw branch -> SincConv+strided
conv, attack-type head -> domain-adversarial head (GRL), single flat training
manifest -> per-epoch curriculum manifests, balanced sampler moved into the trainer.
"""

from pathlib import Path

# -- Paths (single flat manifest; no per-epoch curriculum) --
TRAIN_MANIFEST = "v4_dataset/manifests/train_manifest.csv"
VAL_MANIFEST = "v4_dataset/manifests/dev_manifest.csv"
VC_DEV_MANIFEST = "v4_dataset/manifests/vc_dev_manifest.csv"
CLONE_DEV_MANIFEST = "v4_dataset/manifests/clone_dev_manifest.csv"
OUTPUT_CHECKPOINT = "best_detector_v4.pth"

# -- Training schedule --
NUM_EPOCHS = 16
BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 2            # effective batch = 32
NUM_WORKERS = 4
USE_AMP = True
EARLY_STOP_PATIENCE = 3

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

# -- Domain-adversarial head (forces generator-invariance via gradient reversal) --
DA_LAMBDA = 0.1                 # max weight for L_DA
DA_RAMP_EPOCHS = 3               # ramp alpha 0 -> 1 over this many epochs

# -- Attack taxonomy (evaluation only; not a training target) --
ATTACK_CLASSES = ["TTS", "CLONE", "VC", "CODEC", "ADVERSARIAL"]
ATTACK_TO_IDX = {name: i for i, name in enumerate(ATTACK_CLASSES)}
N_ATTACK_CLASSES = len(ATTACK_CLASSES)
IGNORE_INDEX = -100
TRAINED_ATTACK_CLASSES = ["TTS", "CLONE", "VC", "CODEC"]
TRAINED_ATTACK_IDX = {ATTACK_TO_IDX[c] for c in TRAINED_ATTACK_CLASSES}

# Per-attack-ID EER breakdown, for VC-generalization analysis.
REPORT_ATTACK_IDS = ["A13", "A15", "A16", "A24", "A25", "A26"]

# -- Evaluation --
DEV_EVAL_CAPS = {"real": 3_000, "TTS": 1_000, "CLONE": 4_000,
                "VC": 2_000, "CODEC": 1_000, "ADVERSARIAL": 1_000, "": 1_000}
DIAG_EVAL_CAPS = {"real": 1_000, "TTS": 1_000, "CLONE": 1_000,
                  "VC": 1_000, "CODEC": 1_000, "ADVERSARIAL": 1_000, "": 1_000}
EVAL_CAP_DEFAULT = 4_000
EVAL_BATCH_SIZE = 128
MIN_FAMILY_N = 200
FULL_EVAL_EPOCHS = {NUM_EPOCHS}

# -- Augmentation --
AUG_NOISE_P = 0.30
AUG_NOISE_SNR_RANGE = (10, 25)  # dB
AUG_GAIN_P = 0.20
AUG_GAIN_DB_RANGE = (-6, 6)
AUG_SPEC_FREQ_MASK_PARAM = 12
AUG_SPEC_TIME_MASK_PARAM = 30

# -- Learning rates (per parameter group) --
LR_LORA = 1e-5
LR_SSL_HEAD = 3e-5
LR_BRANCHES = 5e-5
LR_CLASSIFIER = 1e-4
LR_DA_HEAD = 1e-4
WEIGHT_DECAY = 1e-4

# -- W&B --
WANDB_PROJECT = "telephony-deepfake-detector"
WANDB_RUN_NAME = "v4-artifact-focused"

# -- Dataset builder --
DATA_ROOT = Path("audio_deepfake_datasets")
CHATTERBOX_ROOT = DATA_ROOT / "Chatterbox"
OUT_ROOT = Path("v4_dataset")
MANIFEST_DIR = OUT_ROOT / "manifests"
METADATA_DIR = OUT_ROOT / "metadata"
REPORT_DIR = OUT_ROOT / "reports"

RANDOM_SEED = 1337
SPEAKER_SPLIT_SEED = 20260831
ATTACK_MAPPING_VERSION = "v4.0"
GENERATOR_MAPPING_VERSION = "v4.0"

# The uncapped train pool is ~1.66M files / ~230 GB, dominated by CodecFake+ CoRS
# (1.42M codec resyntheses). The trainer's WeightedRandomSampler draws uniformly
# over generators, so CoRS's 31 codecs get 31/N of the spoof mass whether they
# contribute 1.42M rows or 14k -- the extra 1.4M files buy nothing at training
# time. These budgets are the main knob; the build prints the projected export
# size so they can be retuned in one pass.
TRAIN_REAL_BUDGET = 30_000
TRAIN_SPOOF_BUDGET = 30_000
MAX_CLIPS_PER_GENERATOR = 1_200      # ceiling; the budget normally binds first
DEV_BUDGET = 40_000                  # comfortably above DEV_EVAL_CAPS

REAL_SOURCE_MIX = {"asvspoof5": 0.45, "librispeech": 0.35, "asvspoof2019": 0.20}
ASV5_DEV_SPLIT_FRACTIONS = {"train": 0.70, "dev": 0.15, "test": 0.15}

TTS, CLONE, VC, CODEC, ADVERSARIAL = "TTS", "CLONE", "VC", "CODEC", "ADVERSARIAL"
UNLABELED = ""  # -> IGNORE_INDEX in the trainer

MASTER_COLUMNS = [
    "path", "label", "attack_type", "source_dataset", "speaker_id",
    "generator_id", "attack_id", "codec_id", "language", "split",
    "group_id", "lineage_id", "duration_sec", "sample_rate", "sha256",
    "content_id", "original_utterance_id", "generation_model",
    "generation_condition", "is_derived",
]

# Indexer-private columns assign_splits() needs but that aren't part of the
# published schema; must survive make_rows() so are listed explicitly.
HELPER_COLUMNS = ["asv5_partition", "asv19_partition", "df21_subset"]

# -- Attack mapping, keyed on (source_dataset, attack_id), never attack_id alone --
# ASVspoof5 and ASVspoof2019 both use the strings A01..A08 for unrelated systems;
# a flat map would silently mislabel roughly half of all spoof rows.

# ASVspoof2019 LA, from the authoritative local README.LA.txt:
#   A01-A04,A07-A12,A16 TTS variants -> TTS   A05,A06,A17-A19 VC variants -> VC
#   A13/A14/A15 are hybrid "TTS_VC" and left UNLABELED rather than forced binary.
ASV2019_ATTACKS = {
    "A01": TTS, "A02": TTS, "A03": TTS, "A04": TTS,
    "A05": VC,  "A06": VC,
    "A07": TTS, "A08": TTS, "A09": TTS, "A10": TTS, "A11": TTS, "A12": TTS,
    "A13": UNLABELED, "A14": UNLABELED, "A15": UNLABELED,
    "A16": TTS,
    "A17": VC, "A18": VC, "A19": VC,
}

# ASVspoof5, from the ASVspoof 5 paper (arXiv 2502.08857, Table 2):
#   train A01-A08 zero-shot cloning TTS -> CLONE   dev A09/A10 ToucanTTS -> UNLABELED
#   dev A11/A12 TTS -> TTS   dev A13/A15/A16 VC -> VC   dev A14 YourTTS -> CLONE
#   eval attacks split similarly across TTS/VC/CLONE/ADVERSARIAL (Malafide/Malacopula)
ASV5_ATTACKS = {
    "A01": CLONE, "A02": CLONE, "A03": CLONE, "A04": CLONE,
    "A05": CLONE, "A06": CLONE, "A07": CLONE, "A08": CLONE,
    "A09": UNLABELED, "A10": UNLABELED,
    "A11": TTS, "A12": TTS,
    "A13": VC, "A14": CLONE, "A15": VC, "A16": VC,
    "A17": TTS, "A18": ADVERSARIAL, "A19": TTS, "A20": ADVERSARIAL,
    "A21": TTS, "A22": TTS, "A23": ADVERSARIAL, "A24": VC,
    "A25": VC, "A26": VC, "A27": ADVERSARIAL, "A28": CLONE,
    "A29": CLONE, "A30": ADVERSARIAL, "A31": ADVERSARIAL, "A32": ADVERSARIAL,
}

# Human-readable system names, for the generator-mapping report.
ASV5_SYSTEMS = {
    "A01": "Glow-TTS", "A02": "Glow-TTS", "A03": "Glow-TTS",
    "A04": "Grad-TTS", "A05": "Grad-TTS", "A06": "Grad-TTS",
    "A07": "FastPitch", "A08": "VITS",
    "A09": "ToucanTTS", "A10": "ToucanTTS", "A11": "Tacotron2",
    "A12": "Unit-selection", "A13": "StarGAN-ZSVC", "A14": "YourTTS",
    "A15": "CycleGAN-based", "A16": "Disentanglement-based",
    "A17": "ZMM-TTS", "A18": "Malafide", "A19": "MaryTTS", "A20": "Malafide",
    "A21": "ToucanTTS-variant", "A22": "ToucanTTS-variant", "A23": "Malafide",
    "A24": "RNN-CNN-PPG", "A25": "DiffVC", "A26": "Disentanglement-variant",
    "A27": "Malacopula", "A28": "YourTTS-pretrained", "A29": "XTTS",
    "A30": "Malafide+Malacopula", "A31": "Malacopula", "A32": "Malacopula",
}

ATTACK_MAP = {"asvspoof2019": ASV2019_ATTACKS, "asvspoof5": ASV5_ATTACKS}

# V4 holds out BOTH A15 and A16 (V3 held out only A16), leaving A13 (StarGAN-ZSVC)
# as the only trainable modern VC generator -- A15/A16 are architecturally distinct
# from A13, so keeping either in training made "unseen" mean "one unseen system in
# a family we already knew".
ASV5_TRAIN_VC_ATTACKS = {"A13"}
ASV5_UNSEEN_VC_ATTACKS = {"A15", "A16"}

# Chatterbox manifests record their reference speaker under that corpus's own id
# scheme; mapping those onto this builder's namespaces is what lets the leakage
# audit see cross-corpus reference-speaker overlap at all.
CHATTERBOX_SPEAKER_NAMESPACES = {
    "asvspoof5": "asvspoof5",
    "asvspoof_la_pool": "asvspoof2019",
    "librispeech": "librispeech",
    "in_the_wild": "in_the_wild",
    "asvspoof2021_df": "asvspoof2021df",
}

# synthetic_type -> (attack family, generator suffix). `tts` rows carry no
# reference speaker (plain non-cloning TTS, not voice cloning).
CHATTERBOX_TYPES = {
    "clone": (CLONE, "chatterbox-nano-clone"),
    "tts": (TTS, "chatterbox-nano-tts"),
}


def map_attack(source_dataset: str, attack_id: str) -> str:
    """(corpus, attack_id) -> family, or UNLABELED when not confidently known."""
    if not attack_id or attack_id in ("-", "bonafide"):
        return UNLABELED
    return ATTACK_MAP.get(source_dataset, {}).get(attack_id, UNLABELED)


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
