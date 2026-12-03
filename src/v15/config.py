"""Frozen V15 experiment constants and the ASVspoof 5 codec grid."""

from pathlib import Path

from src.v14.config import (
    CLIP_SAMPLES, CLIP_SECONDS, DCF_C_FA, DCF_C_MISS, DCF_LLR_THRESHOLD,
    DCF_P_SPOOF, DEFAULT_WANDB_ENTITY, DEFAULT_WANDB_PROJECT, DEV_ATTACKS,
    DEV_FAMILIES, EVAL_ATTACKS, EVAL_FAMILIES, EVAL_MAX_WINDOWS, SAMPLE_RATE,
    TRAIN_ATTACKS, V8_DEV_IDS_PATH, V12_PANEL_IDS_PATH, load_id_set, load_table,
    save_table,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
V15_SCRATCH_ROOT = Path("<EXTERNAL_VOLUME> volume/v15")
V15_CKPT_CACHE_DIR = V15_SCRATCH_ROOT / "v14_frozen_ckpts"
V15_BANKS_DIR = V15_SCRATCH_ROOT / "v14_banks"
V15_VENV_CODECS_PYTHON = V15_SCRATCH_ROOT / "venv_codecs" / "bin" / "python"
V15_EXPERIMENTS_DIR = REPO_ROOT / "experiments" / "v15"
V15_LEDGER_PATH = V15_EXPERIMENTS_DIR / "experiments.tsv"
V15_QUOTA_LOG_PATH = V15_EXPERIMENTS_DIR / "quota_log.jsonl"
V15_RUNS_DIR = V15_EXPERIMENTS_DIR / "runs"

OPERATIONAL_MIL_ALPHA = {
    "sls_aasist": 0.15, "nes2net_x": 0.15, "mhfa_disp": 0.0, "non_ssl_cqt_phase": 0.0,
}
REQUIRED_EVAL_FAMILIES = ("ADVERSARIAL", "CLONE", "TTS", "VC")
REQUIRED_EVAL_CODECS = ("uncompressed", *(f"C{i:02d}" for i in range(1, 12)))
PILOT_GATE_CODECS = ("C04", "C07", "C08", "C10")
PILOT_CLEAN_DELTA_MAX = 0.0015
PILOT_RIR_REL_MAX = 1.10
EVAL_SUBGROUP_REL_MAX = 1.10
MIN_VALID_BOOT_DRAWS = 950
N_BOOT_DRAWS = 1000
BOOT_SEED = 1337

# Rows index MP3 quality and columns index EnCodec quality, both starting at 1.
C07_MATRIX = {
    (mp3_q, encodec_q): c07_q
    for mp3_q, row in enumerate((
        (1, 2, 2, 2, 3),
        (2, 2, 2, 3, 4),
        (2, 2, 3, 4, 4),
        (2, 3, 4, 4, 4),
        (3, 4, 4, 4, 5),
    ), start=1)
    for encodec_q, c07_q in enumerate(row, start=1)
}
ASVSPOOF5_CODEC_GRID = {
    "C01": {"codec": "opus_wb", "bitrate_kbps": (6, 12, 18, 24, 30)},
    "C02": {"codec": "arm_wb", "bitrate_kbps": (6.6, 8.85, 14.25, 18.25, 23.05)},
    "C03": {"codec": "speex_wb", "bitrate_kbps": (5.75, 9.8, 16.8, 23.8, 34.2)},
    "C04": {"codec": "encodec_wb", "bitrate_kbps": (1.5, 3, 6, 12, 24)},
    "C05": {"codec": "mp3_wb", "bitrate_kbps": ("45-85", "80-120", "120-150", "170-210", "220-260")},
    "C06": {"codec": "m4a_wb", "bitrate_kbps": (16, 32, 64, 96, 128)},
    "C07": {"codec": "mp3_encodec_wb", "bitrate_kbps": ("See combination below",) * 5},
    "C08": {"codec": "opus_nb", "bitrate_kbps": (4, 8, 12, 16, 20)},
    "C09": {"codec": "arm_nb", "bitrate_kbps": (4.75, 6.7, 8.85, 10.2, 12.2)},
    "C10": {"codec": "speex_nb", "bitrate_kbps": (3.95, 5.95, 11, 18.2, 24.6)},
    "C07_MATRIX": C07_MATRIX,
    "C11_proxy": {"codec": "C11_proxy", "role": "physical_channel_proxy"},
    "dac": {"codec": "dac", "role": "held_out_neural"},
    "mimi": {"codec": "mimi", "role": "held_out_neural"},
}

ENCODEC_MODEL_SHA256 = "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf"
MIMI_MODEL_ID = "kyutai/mimi"
MIMI_MODEL_REVISION = "89091b3e466eb6a9d11e537bf26b144f194978f7"
IN_THE_WILD_DATASET_ID = "SpeechAntiSpoofingBenchmarks/InTheWild"
IN_THE_WILD_REVISION = "de7a37f6f222afbce26f96cc99390343c82b9645"
V14_CALIBRATOR_PATH = REPO_ROOT / "src/v14/data/stage4_calibrator_frozen.json"
V14_CALIBRATOR_SHA256 = "3b185d81e8d80f531bfc5e6deaa24a00c1d47ce319f372de309bd975bc09ba2d"
V14_FROZEN_SPECS = {
    "v14-w2-xlsr-aasist": {
        "kernel_slug": "v14-w2-xls-r-300m-sls-aasist-v2",
        "ckpt_sha256": "7093fcb47ef7869c4694399ac53802fdb151793a3fce2e1889deccf4337ccbfd",
    },
    "v14-w2-wavlmlarge-mhfa": {
        "kernel_slug": "v14-w2-wavlm-large-mhfa-disp",
        "ckpt_sha256": "1d3c088fbc2fef55fb3babe41f13b8b8957b94978f7b76a1ed95a0bf3c298711",
    },
    "v14-w3-xlsr-nes2net-hard": {
        "kernel_slug": "v14-w3-xls-r-300m-nes2net-x-hard",
        "ckpt_sha256": "35544b38a5bdf73c04d95ce673c7bb8381509bdaaee5ae5e82cf8aab40669260",
    },
}

KAGGLE_RESERVE_HOURS_PER_ACCOUNT = 1.0
KAGGLE_CAPS_HOURS = {
    "dev_scoring": 1.50, "matched_pilot": 1.50, "full_train": 5.80, "runtime_bench": 0.40,
    "confirm_18k": 1.25, "confirm_f1_per_system": 1.75, "confirm_ext_per_system": 0.80,
}
V15_LEDGER_COLUMNS = [
    "exp_id", "parent_exp_id", "timestamp", "git_sha", "config_sha256", "kaggle_account",
    "kaggle_slug", "wandb_run_id", "wandb_dir", "hypothesis", "mechanism", "cheapest_disproof",
    "dev_macro_min_dcf", "dev_clean_min_dcf", "dev_codec_macro_min_dcf", "dev_rir_min_dcf",
    "eval_18k_min_dcf", "eval_18k_eer", "latency_p95_ms", "peak_vram_gb_dec", "charged_gpu_hours",
    "decision", "notes",
]
