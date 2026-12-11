"""Frozen V16 experiment constants, dataset guards, and ledger schema."""
from __future__ import annotations

from pathlib import Path

from src.v15.config import (
    ASVSPOOF5_CODEC_GRID,
    BOOT_SEED,
    C07_MATRIX,
    CLIP_SAMPLES,
    CLIP_SECONDS,
    DCF_C_FA,
    DCF_C_MISS,
    DCF_LLR_THRESHOLD,
    DCF_P_SPOOF,
    DEFAULT_WANDB_ENTITY,
    DEFAULT_WANDB_PROJECT,
    DEV_ATTACKS,
    DEV_FAMILIES,
    ENCODEC_MODEL_SHA256,
    EVAL_ATTACKS,
    EVAL_FAMILIES,
    EVAL_MAX_WINDOWS,
    EVAL_SUBGROUP_REL_MAX,
    IN_THE_WILD_DATASET_ID,
    IN_THE_WILD_REVISION,
    KAGGLE_RESERVE_HOURS_PER_ACCOUNT,
    MIMI_MODEL_ID,
    MIMI_MODEL_REVISION,
    MIN_VALID_BOOT_DRAWS,
    N_BOOT_DRAWS,
    OPERATIONAL_MIL_ALPHA as _V15_MIL_ALPHA,
    REQUIRED_EVAL_CODECS,
    REQUIRED_EVAL_FAMILIES,
    SAMPLE_RATE,
    TRAIN_ATTACKS,
    V12_PANEL_IDS_PATH,
    V14_CALIBRATOR_PATH,
    V14_CALIBRATOR_SHA256,
    V14_FROZEN_SPECS,
    V8_DEV_IDS_PATH,
    load_id_set,
    load_table,
    save_table,
)
from src.v14.config import BACKBONE_ALIASES as _V14_BACKBONE_ALIASES, SUPPORTED_ARCHS as _V14_SUPPORTED_ARCHS

REPO_ROOT = Path(__file__).resolve().parents[2]
V15_SCRATCH_ROOT = Path("<EXTERNAL_VOLUME> volume/v15")
V16_SCRATCH_ROOT = Path("<EXTERNAL_VOLUME> volume/v16")
V16_BANKS_DIR = V16_SCRATCH_ROOT / "banks"
V16_DOWNLOADS_DIR = V16_SCRATCH_ROOT / "kaggle_downloads"
V16_STAGES_DIR = V16_SCRATCH_ROOT / "kaggle_stages"
V16_EXPERIMENTS_DIR = REPO_ROOT / "experiments" / "v16"
V16_LEDGER_PATH = V16_EXPERIMENTS_DIR / "experiments.tsv"
V16_QUOTA_LOG_PATH = V16_EXPERIMENTS_DIR / "quota_log.jsonl"
V16_RUNS_DIR = V16_EXPERIMENTS_DIR / "runs"

BACKBONE_ALIASES = {
    **_V14_BACKBONE_ALIASES,
    "mms_300m": "facebook/mms-300m",
    "w2v_bert_2": "facebook/w2v-bert-2.0",
}

SUPPORTED_ARCHS = _V14_SUPPORTED_ARCHS
OPERATIONAL_MIL_ALPHA = {
    **_V15_MIL_ALPHA,
    "non_ssl_cqt_phase": 0.0,
}

V16_VERIFIED_FAMILIES = (
    "C01", "C02", "C03", "C04", "C05", "C06", "C07", "C08", "C09", "C10",
    "C11_v2",
    "encodec_48k",
    "snac_24k",
    "speechtokenizer",
)
BANNED_TRAIN_CODECS = ("dac", "mimi")
BANNED_EXT_GENERATORS = ("xtts", "yourtts", "sesame_csm", "sesame-csm", "sesame")

CONFIRM_QUOTA_RESERVE_TOTAL_HOURS = 14.0
CONFIRM_QUOTA_RESERVE_PER_ACCOUNT_HOURS = 6.0

V16_LEDGER_COLUMNS = [
    "exp_id", "parent_exp_id", "timestamp", "git_sha", "config_sha256",
    "kaggle_account", "kaggle_slug", "wandb_run_id", "wandb_dir",
    "hypothesis", "mechanism", "cheapest_disproof",
    "dev_macro_min_dcf", "dev_clean_min_dcf", "dev_codec_macro_min_dcf", "dev_rir_min_dcf",
    "dev_cal_min_dcf", "dev_cal_act_dcf", "dev_a13_min_dcf", "dev_mimi_min_dcf",
    "eval_18k_min_dcf", "eval_18k_eer", "latency_p95_ms", "peak_vram_gb_dec",
    "charged_gpu_hours", "decision", "notes",
]

# Sealed manifest digests (never touch audio until Phase 4 confirmation)
DEV_SPLIT_PATH = REPO_ROOT / "experiments/v15/dev_split.json"
DEV_SPLIT_SHA256 = "caedfa3b54bbe93ee520e918eb84c86a8bd053953462f7b81696b429d37933b6"
F1_MANIFEST_PATH = REPO_ROOT / "experiments/v15-council/analysis/orchestrator/F1_v15_confirm.csv"
F1_MANIFEST_SHA256 = "9a3cef86810c61519be2679db5e5192c7e908ef96dcebcb9f83b17427ac8bbab"
F2_MANIFEST_PATH = REPO_ROOT / "experiments/v15-council/analysis/orchestrator/F2_reserve.csv"
ITW_MANIFEST_PATH = REPO_ROOT / "experiments/v15/external_itw_frozen_manifest.csv"
ITW_MANIFEST_SHA256 = "c2bfe9a26a31e6e03e2a5bc6357634205a32010c6048e0fa80fede165f06370e"
CORRUPT_ASVSPOOF5_TRAIN_ROOTS = ("T_0000000502",)
