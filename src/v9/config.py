"""V9 training defaults. Labels: 0 bona fide, 1 spoof; scores increase for spoof."""
import os
from pathlib import Path


def manifest_dir():
    if os.environ.get("V9_MANIFEST_DIR"):
        return Path(os.environ["V9_MANIFEST_DIR"])
    for local in (Path("v8_kaggle_export/manifests"), Path("v8_dataset/manifests")):
        if local.exists():
            return local
    matches = list(Path("/kaggle/input").glob("*/manifests/train_manifest.csv"))
    if len(matches) == 1:
        return matches[0].parent
    if len(matches) > 1:
        raise RuntimeError("Multiple mounted manifests; set V9_MANIFEST_DIR")
    return Path("v8_kaggle_export/manifests")


MANIFEST_DIR = manifest_dir()
TRAIN_MANIFEST = str(MANIFEST_DIR / "train_manifest.csv")
DEV_MANIFEST = str(MANIFEST_DIR / "dev_manifest.csv")
EVAL_MANIFEST = str(MANIFEST_DIR / "eval_manifest.csv")
CHECKPOINT = "best_detector_v9.pth"
SAMPLE_RATE = 16000
CLIP_SAMPLES = 64000
TRAIN_ATTACKS = tuple(f"A{i:02d}" for i in range(1, 9))
DEV_ATTACKS = tuple(f"A{i:02d}" for i in range(9, 17))
EVAL_ATTACKS = tuple(f"A{i:02d}" for i in range(17, 33))
DEV_FAMILIES = {
    "A09": "TTS", "A10": "TTS", "A11": "TTS", "A12": "TTS",
    "A13": "VC", "A14": "CLONE", "A15": "VC", "A16": "VC",
}
EVAL_FAMILIES = {
    "A17": "TTS", "A18": "ADVERSARIAL", "A19": "TTS", "A20": "ADVERSARIAL",
    "A21": "TTS", "A22": "TTS", "A23": "ADVERSARIAL", "A24": "VC",
    "A25": "VC", "A26": "VC", "A27": "ADVERSARIAL", "A28": "CLONE",
    "A29": "CLONE", "A30": "ADVERSARIAL", "A31": "ADVERSARIAL",
    "A32": "ADVERSARIAL",
}

# V9 reuses the V8 export: 18,797 bona fide + 8,000 x 8 spoof files.
TRAIN_EPOCH_SPOOF = 32_000   # 4,000 different clips per attack each epoch
EPOCHS = 16
PATIENCE = 3
BATCH_SIZE = 16
ACCUM_STEPS = 2
EVAL_BATCH_SIZE = 32
NUM_WORKERS = 4
SEED = 1337

# ASVspoof5 is the only labelled fine-tuning corpus. Base Plus is a stronger
# general-purpose pretrained speech backbone used by V6/V7 too.
WAVLM_NAME = os.environ.get("V9_WAVLM_MODEL", "microsoft/wavlm-base-plus")
LORA_R = 8
LORA_ALPHA = 16
LORA_LAYERS = [8, 9, 10, 11]
SSL_FEATURE_LAYERS = [6, 9, 10, 11, 12]
LR_LORA = 1e-5
LR_HEAD = 1e-4
WEIGHT_DECAY = 1e-2
LABEL_SMOOTHING = 0.04
AUX_WEIGHT = 0.25

WANDB_PROJECT = "telephony-deepfake-detector"
WANDB_NAME = "v9-general-clone-detection"
WANDB_ENTITY = os.environ.get("V9_WANDB_ENTITY", "sih-telephoney-audio-deepfake-detection")

MODEL_VARIANT = os.environ.get("V9_VARIANT", "fusion")
if MODEL_VARIANT not in {"fusion", "ssl"}:
    raise ValueError("V9_VARIANT must be fusion or ssl")
CHANNEL_CACHE = os.environ.get("V9_CHANNEL_CACHE", "/kaggle/working/v9_channels" if Path("/kaggle/working").is_dir() else "v9_channels")
