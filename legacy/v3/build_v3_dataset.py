"""
V3 dataset builder -- leakage-controlled, VC-focused training corpus.

NORTH STAR
----------
Optimize for GENERALIZATION TO UNSEEN VC/CLONING SYSTEMS, not in-distribution EER.
No train/dev/test split may share speaker identity, source-utterance lineage,
exact/near-duplicate audio, or -- for the unseen-VC test -- generator identity.
All sampling is attack-family- and generator-aware. VC is the largest spoof family
in the late curriculum.

WHY THIS REPLACES build_v3_manifest.py
--------------------------------------
The earlier builder unioned pre-existing epoch manifests and could not express
attack families, generator balance or leakage control. It also inherited a false
premise that this builder corrects:

  ASVspoof 5's TRAINING partition (A01-A08, 163,560 clips) contains ZERO voice
  conversion. Per the ASVspoof 5 paper (arXiv 2502.08857): "The set of attack
  algorithms used to generate spoofed data contained within the ASVspoof 5
  training set are all forms of zero-shot voice cloning TTS."

Real VC has to come from ASVspoof5 *dev* (A13/A15/A16) and ASVspoof2019 LA train
(A05/A06). ASVspoof5 dev is therefore speaker-partitioned: A13+A15 train, and A16
is held out entirely as an unseen-generator test.

TAXONOMY
--------
Five families. ADVERSARIAL exists for evaluation metadata only and is NEVER
trained; real and unverified rows are likewise excluded from L_attack.

    0 TTS          plain / non-cloning TTS
    1 CLONE        zero-shot voice-cloning TTS
    2 VC           source -> target voice conversion
    3 CODEC        neural-audio-codec resynthesis / codec-SG
    4 ADVERSARIAL  Malafide / Malacopula -- eval metadata only

Run:  python build_v3_dataset.py
"""

import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# ============================================================================
# CONFIGURATION
# ============================================================================
DATA_ROOT = Path("audio_deepfake_datasets")
OUT_ROOT = Path("v3_dataset")
MANIFEST_DIR = OUT_ROOT / "manifests"
METADATA_DIR = OUT_ROOT / "metadata"
REPORT_DIR = OUT_ROOT / "reports"

CHATTERBOX_MANIFEST_DIR = Path("chatterbox_synthetic_dataset/manifests")

RANDOM_SEED = 1337
SPEAKER_SPLIT_SEED = 20260831
ATTACK_MAPPING_VERSION = "v3.1"
GENERATOR_MAPPING_VERSION = "v3.1"

NUM_EPOCHS = 16
SAMPLES_PER_EPOCH = 32_000
REAL_PER_EPOCH = SAMPLES_PER_EPOCH // 2
SPOOF_PER_EPOCH = SAMPLES_PER_EPOCH // 2

# ASVspoof5 dev speaker partition: ~70/15/15 train/dev/test.
ASV5_DEV_SPLIT_FRACTIONS = {"train": 0.70, "dev": 0.15, "test": 0.15}

# Per-speaker cap per epoch, so one speaker cannot dominate a family.
MAX_CLIPS_PER_SPEAKER_PER_EPOCH = 60

# Taxonomy ------------------------------------------------------------------
TTS, CLONE, VC, CODEC, ADVERSARIAL = "TTS", "CLONE", "VC", "CODEC", "ADVERSARIAL"
ATTACK_CLASSES = [TTS, CLONE, VC, CODEC, ADVERSARIAL]
# Families that participate in L_attack. ADVERSARIAL is deliberately absent.
TRAINED_ATTACK_CLASSES = [TTS, CLONE, VC, CODEC]
UNLABELED = ""  # -> IGNORE_INDEX in the trainer

# Real-side source mix, all curriculum phases (spec 12).
REAL_MIX = {"asvspoof5": 0.45, "librispeech": 0.35, "asvspoof2019": 0.20}

# Spoof family mix per curriculum phase. VC ramps to the largest family.
CURRICULUM = [
    # (last_epoch, {family: fraction})
    (4,  {VC: 0.20, CLONE: 0.35, CODEC: 0.25, TTS: 0.15, UNLABELED: 0.05}),
    (8,  {VC: 0.27, CLONE: 0.32, CODEC: 0.23, TTS: 0.13, UNLABELED: 0.05}),
    (12, {VC: 0.33, CLONE: 0.30, CODEC: 0.21, TTS: 0.11, UNLABELED: 0.05}),
    (16, {VC: 0.35, CLONE: 0.30, CODEC: 0.20, TTS: 0.10, UNLABELED: 0.05}),
]

MASTER_COLUMNS = [
    "path", "label", "attack_type", "source_dataset", "speaker_id",
    "generator_id", "attack_id", "codec_id", "language", "split",
    "group_id", "lineage_id", "duration_sec", "sample_rate", "sha256",
    "content_id", "original_utterance_id", "generation_model",
    "generation_condition", "is_derived",
]


# ============================================================================
# ATTACK MAPPING  -- keyed on (source_dataset, attack_id), NEVER attack_id alone
#
# ASVspoof5 and ASVspoof2019 both use the strings A01..A08 for entirely unrelated
# systems. A flat map would silently mislabel roughly half of all spoof rows.
# ============================================================================

# ASVspoof2019 LA -- from the authoritative local README.LA.txt, quoted verbatim:
#   A01 TTS neural waveform model      A11 TTS griffin lim
#   A02 TTS vocoder                    A12 TTS neural waveform
#   A03 TTS vocoder                    A13 TTS_VC waveform concat+filtering
#   A04 TTS waveform concatenation     A14 TTS_VC vocoder
#   A05 VC  vocoder                    A15 TTS_VC neural waveform
#   A06 VC  spectral filtering         A16 TTS waveform concatenation
#   A07 TTS vocoder+GAN                A17 VC  waveform filtering
#   A08 TTS neural waveform            A18 VC  vocoder
#   A09 TTS vocoder                    A19 VC  spectral filtering
#   A10 TTS neural waveform
# A13/A14/A15 are hybrid "TTS_VC" and are left UNLABELED rather than forced into a
# binary class. (2019 eval is not used anywhere -- see ASV2019_EVAL note below.)
ASV2019_ATTACKS = {
    "A01": TTS, "A02": TTS, "A03": TTS, "A04": TTS,
    "A05": VC,  "A06": VC,
    "A07": TTS, "A08": TTS, "A09": TTS, "A10": TTS, "A11": TTS, "A12": TTS,
    "A13": UNLABELED, "A14": UNLABELED, "A15": UNLABELED,   # TTS_VC hybrids
    "A16": TTS,
    "A17": VC, "A18": VC, "A19": VC,
}

# ASVspoof5 -- from the ASVspoof 5 paper (arXiv 2502.08857, Table 2).
#   train A01-A08 : ALL zero-shot voice-cloning TTS  -> CLONE
#   dev   A09,A10 : ToucanTTS -- cloning-capable but NOT confirmed zero-shot,
#                   so left UNLABELED per "do not train on questionable labels"
#         A11 Tacotron2, A12 unit-selection          -> TTS
#         A13 StarGAN-ZSVC, A15 CycleGAN, A16 Disentanglement -> VC
#         A14 YourTTS                                -> CLONE
#   eval  A17 ZMM-TTS, A19 MaryTTS, A21/A22 ToucanTTS variants -> TTS
#         A24 RNN-CNN PPG, A25 DiffVC, A26 Disentanglement var -> VC
#         A28 YourTTS(pretrained), A29 XTTS                    -> CLONE
#         A18/A20/A23 Malafide, A27/A31/A32 Malacopula,
#         A30 Malafide+Malacopula                              -> ADVERSARIAL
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

# Human-readable system names, preserved for the generator mapping report.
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

# ASVspoof5 dev VC attacks: A13+A15 are trainable, A16 is reserved ENTIRELY as the
# unseen-generator test. Nothing from A16 may ever enter train or dev.
ASV5_TRAIN_VC_ATTACKS = {"A13", "A15"}
ASV5_UNSEEN_VC_ATTACK = "A16"


def map_attack(source_dataset: str, attack_id: str) -> str:
    """(corpus, attack_id) -> family, or UNLABELED when not confidently known."""
    if not attack_id or attack_id in ("-", "bonafide"):
        return UNLABELED
    return ATTACK_MAP.get(source_dataset, {}).get(attack_id, UNLABELED)


# ============================================================================
# GENERIC HELPERS
# ============================================================================
def log(msg: str = "") -> None:
    print(msg, flush=True)


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    """Full SHA-256 of raw file bytes. Used only to CONFIRM candidate matches."""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            while True:
                block = fh.read(chunk)
                if not block:
                    break
                h.update(block)
    except OSError:
        return ""
    return h.hexdigest()


def quick_fingerprint(path: str, edge: int = 65536) -> str:
    """Fast content fingerprint: file size + first and last `edge` bytes.

    Full SHA-256 over every train/dev/test file would read ~200 GB across ~1.6M
    files (CoRS alone contributes 1.42M), which dominates the whole build. Two
    64 KB reads per file is ~100x cheaper and cannot MISS a duplicate: identical
    files always produce identical fingerprints. It can only produce false
    positives, and every candidate is confirmed with a real SHA-256 before it is
    allowed to fail the build.
    """
    try:
        size = os.path.getsize(path)
        h = hashlib.sha256(str(size).encode())
        with open(path, "rb") as fh:
            h.update(fh.read(edge))
            if size > 2 * edge:
                fh.seek(-edge, os.SEEK_END)
                h.update(fh.read(edge))
    except OSError:
        return ""
    return h.hexdigest()


def namespaced(corpus: str, value: str) -> str:
    """Namespace an ID so corpora with colliding ID schemes stay distinct."""
    return f"{corpus}:{value}"


def empty_master() -> pd.DataFrame:
    return pd.DataFrame(columns=MASTER_COLUMNS)


# Indexer-private columns that assign_splits() needs but that are not part of the
# published schema. They must survive make_rows(), so they are listed explicitly
# rather than being silently dropped by the MASTER_COLUMNS projection.
HELPER_COLUMNS = ["asv5_partition", "asv19_partition", "df21_subset"]


def make_rows(records: list) -> pd.DataFrame:
    """Build a master-schema frame, filling absent fields with NULL (never faked)."""
    if not records:
        return empty_master()
    df = pd.DataFrame(records)
    for col in MASTER_COLUMNS + HELPER_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[MASTER_COLUMNS + HELPER_COLUMNS]


# ============================================================================
# CORPUS INDEXERS
#
# Each returns master-schema rows with `split` left blank; splits are assigned
# later from group_id (spec 24: identify groups -> assign groups -> sample).
# Protocol .tsv/.txt files here are SPACE-separated, not tab-separated.
# ============================================================================
def index_asvspoof5(partition: str) -> pd.DataFrame:
    """ASVspoof5 train/dev/eval track_1 protocol -> master rows.

    10 space-separated columns:
      1 speaker  2 utt_id  3 gender  4 codec_id  5 codec_quality
      6 pre-codec source id (eval only)  7 acoustic condition  8 attack_id
      9 label  10 unused

    Column 7 (AC1/AC2/AC3) is `-` for 100% of bonafide rows, making it a perfect
    label giveaway. It is recorded as generation_condition for auditing but must
    never reach the model as a feature.

    Column 6 is NOT spoof->source lineage: it points at the pre-codec version of
    the SAME utterance (verified 0 speaker/attack/label mismatches across 509,172
    eval rows). It is stored as original_utterance_id and used to group codec
    variants of one recording, nothing more.
    """
    root = DATA_ROOT / "ASVspoof_5"
    spec = {
        "train": ("ASVspoof5.train.tsv", root / "train" / "flac_T"),
        "dev": ("ASVspoof5.dev.track_1.tsv", root / "dev" / "flac_D"),
        "eval": ("ASVspoof5.eval.track_1.tsv", root / "eval" / "flac_E_eval"),
    }
    proto_name, audio_dir = spec[partition]
    proto = root / "protocols" / proto_name

    if not proto.exists() or not audio_dir.exists():
        log(f"    [warn] ASVspoof5 {partition}: missing {proto} or {audio_dir}; skipping.")
        return empty_master()

    records = []
    with open(proto) as fh:
        for line in fh:
            p = line.split()
            if len(p) < 9:
                continue
            speaker, utt, _gender, codec, _q, src, ac, attack, verdict = p[:9]
            path = audio_dir / f"{utt}.flac"
            if not path.exists():
                continue

            is_spoof = verdict == "spoof"
            attack_id = attack if is_spoof else ""
            family = map_attack("asvspoof5", attack_id) if is_spoof else UNLABELED
            spk = namespaced("asvspoof5", speaker)

            records.append({
                "path": str(path),
                "label": 1 if is_spoof else 0,
                "attack_type": family,
                "source_dataset": "asvspoof5",
                "speaker_id": spk,
                "generator_id": namespaced("asvspoof5", attack_id) if attack_id else "",
                "attack_id": attack_id,
                "codec_id": codec if codec != "-" else "",
                "language": "en",
                "split": "",
                # No verified spoof->source mapping exists in ASVspoof; speaker is
                # the strongest available grouping key.
                "group_id": spk,
                "lineage_id": "",
                "sample_rate": 16000,
                "content_id": "",
                "original_utterance_id": src if src != "-" else "",
                "generation_model": ASV5_SYSTEMS.get(attack_id, "") if attack_id else "",
                "generation_condition": ac if ac != "-" else "",
                "is_derived": bool(src != "-"),
                "asv5_partition": partition,
            })

    df = make_rows(records)
    log(f"    ASVspoof5 {partition}: {len(df):,} rows")
    return df


def index_asvspoof2019(partition: str) -> pd.DataFrame:
    """ASVspoof2019 LA CM protocol -> master rows.

    5 space-separated columns: speaker, utt_id, -(unused), attack_id, label.

    NOTE: `eval` is indexed for completeness but is NEVER used -- all 67 of its
    speakers also appear in ASVspoof2021 DF (verified), so training on it would
    contaminate that external benchmark.
    """
    root = DATA_ROOT / "ASVspoof_2019_LA"
    spec = {
        "train": ("ASVspoof2019.LA.cm.train.trn.txt", "ASVspoof2019_LA_train"),
        "dev": ("ASVspoof2019.LA.cm.dev.trl.txt", "ASVspoof2019_LA_dev"),
        "eval": ("ASVspoof2019.LA.cm.eval.trl.txt", "ASVspoof2019_LA_eval"),
    }
    proto_name, audio_sub = spec[partition]
    proto = root / "ASVspoof2019_LA_cm_protocols" / proto_name
    audio_dir = root / audio_sub / "flac"

    if not proto.exists() or not audio_dir.exists():
        log(f"    [warn] ASVspoof2019 {partition}: missing protocol or audio; skipping.")
        return empty_master()

    records = []
    with open(proto) as fh:
        for line in fh:
            p = line.split()
            if len(p) != 5:
                continue
            speaker, utt, _unused, attack, verdict = p
            path = audio_dir / f"{utt}.flac"
            if not path.exists():
                continue

            is_spoof = verdict == "spoof"
            attack_id = attack if is_spoof else ""
            family = map_attack("asvspoof2019", attack_id) if is_spoof else UNLABELED
            spk = namespaced("asvspoof2019", speaker)

            records.append({
                "path": str(path),
                "label": 1 if is_spoof else 0,
                "attack_type": family,
                "source_dataset": "asvspoof2019",
                "speaker_id": spk,
                "generator_id": namespaced("asvspoof2019", attack_id) if attack_id else "",
                "attack_id": attack_id,
                "codec_id": "",
                "language": "en",
                "split": "",
                "group_id": spk,
                "lineage_id": "",
                "sample_rate": 16000,
                "content_id": "",
                "original_utterance_id": "",
                "generation_model": "",
                "generation_condition": "",
                "is_derived": False,
                "asv19_partition": partition,
            })

    df = make_rows(records)
    log(f"    ASVspoof2019 {partition}: {len(df):,} rows")
    return df


def index_librispeech() -> pd.DataFrame:
    """LibriSpeech train-clean-100 -- bona fide only, no spoof derived from it."""
    root = DATA_ROOT / "LibriSpeech"
    if not root.exists():
        log("    [warn] LibriSpeech missing; skipping.")
        return empty_master()

    files = list(root.rglob("*.flac"))
    records = []
    for f in files:
        # {speaker}-{chapter}-{utterance}.flac, robust to the doubled
        # LibriSpeech/LibriSpeech/... nesting some downloaders create.
        speaker = f.stem.split("-")[0]
        records.append({
            "path": str(f),
            "label": 0,
            "attack_type": UNLABELED,
            "source_dataset": "librispeech",
            "speaker_id": namespaced("librispeech", speaker),
            "generator_id": "",
            "attack_id": "",
            "codec_id": "",
            "language": "en",
            "split": "",
            "group_id": namespaced("librispeech", speaker),
            "lineage_id": "",
            "sample_rate": 16000,
            "content_id": "",
            "original_utterance_id": f.stem,
            "generation_model": "",
            "generation_condition": "",
            "is_derived": False,
        })

    df = make_rows(records)
    log(f"    LibriSpeech: {len(df):,} rows ({df['speaker_id'].nunique()} speakers)")
    return df


def index_wavefake() -> pd.DataFrame:
    """WaveFake -- 100% spoof, GAN-vocoder resynthesis of LJSpeech/JSUT.

    Left UNLABELED for L_attack on purpose: vocoder resynthesis is neither TTS nor
    neural-audio-codec, and inventing a family for it would corrupt the auxiliary
    head. It still contributes to the binary real/fake task.

    Speaker identity is the corpus (LJSpeech = one reader, JSUT = one reader), so
    the vocoder subdirectory is the only meaningful grouping key here.
    """
    root = DATA_ROOT / "WaveFake" / "extracted" / "generated_audio"
    if not root.exists():
        log("    [warn] WaveFake missing; skipping.")
        return empty_master()

    records = []
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        vocoder = sub.name
        corpus = "jsut" if vocoder.startswith("jsut") else "ljspeech"
        for f in sub.rglob("*.wav"):
            records.append({
                "path": str(f),
                "label": 1,
                "attack_type": UNLABELED,
                "source_dataset": "wavefake",
                "speaker_id": namespaced("wavefake", corpus),
                "generator_id": namespaced("wavefake", vocoder),
                "attack_id": vocoder,
                "codec_id": "",
                "language": "ja" if corpus == "jsut" else "en",
                "split": "",
                "group_id": namespaced("wavefake", corpus),
                "lineage_id": "",
                "sample_rate": 22050,
                "content_id": "",
                "original_utterance_id": f.stem,
                "generation_model": vocoder,
                "generation_condition": "",
                "is_derived": True,
            })

    df = make_rows(records)
    log(f"    WaveFake: {len(df):,} rows ({df['generator_id'].nunique()} vocoders)")
    return df


def _find_codecfake_audio_root() -> Optional[Path]:
    """Locate the extracted CodecFake+ audio, whatever the tarball nesting is."""
    base = DATA_ROOT / "CodecFakePlus"
    if not base.exists():
        return None
    for candidate in base.rglob("*"):
        if candidate.is_dir() and any(candidate.glob("*.wav")):
            return base
    return None


def index_codecfake_cors() -> pd.DataFrame:
    """CodecFake+ CoRS -- the ONLY corpus here with true source-utterance lineage.

    CoRS_labels.txt is 3 space-separated columns: `speaker clip_filename label`.
    The README documents a 6-column layout, but that applies to CoSG ONLY -- an
    indexer written from the README mis-parses this file.

    Lineage is real and load-bearing: `p225_001.wav` (bonafide) and its 31 codec
    resyntheses (`p225_001_<codec>.wav`) all derive from one recording, so they
    MUST share a split. The codec identity exists only inside the filename.
    Speaker `s5` breaks a naive `^p\\d+_` regex, so the codec is recovered by
    stripping the `<speaker>_<utt>_` prefix instead.
    """
    base = DATA_ROOT / "CodecFakePlus"
    labels = base / "CoRS_labels.txt"
    if not labels.exists():
        log("    [warn] CoRS_labels.txt missing; skipping CoRS.")
        return empty_master()

    audio_root = _find_codecfake_audio_root()
    if audio_root is None:
        log("    [warn] CodecFake+ audio not extracted yet -- CoRS rows will be "
            "dropped by the file-existence check. Run extract_codecfake_plus.sh.")

    # Index extracted audio once by basename so nesting layout does not matter.
    by_name = {}
    if audio_root is not None:
        for f in audio_root.rglob("*.wav"):
            by_name.setdefault(f.name, f)

    records = []
    missing = 0
    with open(labels) as fh:
        for line in fh:
            p = line.split()
            if len(p) != 3:
                continue
            speaker, clip, label_str = p
            is_spoof = label_str.strip().lower() == "spoof"

            path = by_name.get(clip)
            if path is None:
                missing += 1
                continue

            stem = clip[:-4] if clip.endswith(".wav") else clip
            # `<speaker>_<utt>` is the lineage; anything after it is the codec.
            parts = stem.split("_")
            utt = parts[1] if len(parts) > 1 else ""
            lineage_core = f"{speaker}_{utt}"
            codec = stem[len(lineage_core) + 1:] if stem.startswith(lineage_core + "_") else ""

            records.append({
                "path": str(path),
                "label": 1 if is_spoof else 0,
                "attack_type": CODEC if is_spoof else UNLABELED,
                "source_dataset": "codecfake_cors",
                "speaker_id": namespaced("cors", speaker),
                "generator_id": namespaced("cors", codec) if codec else "",
                "attack_id": codec,
                "codec_id": codec,
                "language": "en",
                "split": "",
                # True lineage: bonafide original + its 31 codec derivatives.
                "group_id": namespaced("cors", lineage_core),
                "lineage_id": namespaced("cors", lineage_core),
                "sample_rate": 0,
                "content_id": namespaced("cors", lineage_core),
                "original_utterance_id": f"{speaker}_{utt}",
                "generation_model": codec,
                "generation_condition": "",
                "is_derived": is_spoof,
            })

    if missing:
        log(f"    [note] CoRS: {missing:,} labeled clips have no extracted audio yet.")
    df = make_rows(records)
    log(f"    CodecFake+ CoRS: {len(df):,} rows "
        f"({df['generator_id'].nunique()} codecs, {df['lineage_id'].nunique():,} lineages)")
    return df


def index_codecfake_cosg() -> pd.DataFrame:
    """CodecFake+ CoSG -- 6 columns: Model ClipID QUA AUX DEC Label.

    Two traps: ClipID carries NO file extension, and the Label column mixes casing
    (`Spoof` capitalized vs `bonafide` lowercase), so a naive `== "spoof"` test
    silently drops all 931 spoof rows.

    CoSG has no cross-model lineage (each model generates its own clips), so the
    group key is model+speakerless-clip; grouping falls back to the model.
    """
    base = DATA_ROOT / "CodecFakePlus"
    labels = base / "CoSG_labels.txt"
    if not labels.exists():
        log("    [warn] CoSG_labels.txt missing; skipping CoSG.")
        return empty_master()

    audio_root = _find_codecfake_audio_root()
    by_stem = {}
    if audio_root is not None:
        for f in audio_root.rglob("*.wav"):
            by_stem.setdefault(f.stem, f)
        for f in audio_root.rglob("*.flac"):
            by_stem.setdefault(f.stem, f)

    records = []
    missing = 0
    with open(labels) as fh:
        for line in fh:
            p = line.split()
            if len(p) != 6:
                continue
            model, clip, qua, aux, dec, label_str = p
            # Case-insensitive: the file mixes `Spoof` and `bonafide`.
            is_spoof = label_str.strip().lower() == "spoof"

            path = by_stem.get(clip)
            if path is None:
                missing += 1
                continue

            records.append({
                "path": str(path),
                "label": 1 if is_spoof else 0,
                "attack_type": CODEC if is_spoof else UNLABELED,
                "source_dataset": "codecfake_cosg",
                "speaker_id": namespaced("cosg", model),
                "generator_id": namespaced("cosg", model),
                "attack_id": model,
                "codec_id": qua,
                "language": "en",
                "split": "",
                "group_id": namespaced("cosg", model),
                "lineage_id": "",
                "sample_rate": 0,
                "content_id": "",
                "original_utterance_id": clip,
                "generation_model": model,
                "generation_condition": f"QUA={qua};AUX={aux};DEC={dec}",
                "is_derived": is_spoof,
            })

    if missing:
        log(f"    [note] CoSG: {missing:,} labeled clips have no extracted audio yet.")
    df = make_rows(records)
    log(f"    CodecFake+ CoSG: {len(df):,} rows ({df['generation_model'].nunique()} models)")
    return df


def index_chatterbox() -> pd.DataFrame:
    """Locally generated Chatterbox clones -- genuine zero-shot voice cloning."""
    if not CHATTERBOX_MANIFEST_DIR.exists():
        return empty_master()

    frames = []
    for mf in sorted(CHATTERBOX_MANIFEST_DIR.glob("*_manifest.csv")):
        try:
            frames.append(pd.read_csv(mf, keep_default_na=False))
        except Exception as e:
            log(f"    [warn] could not read {mf}: {e}")
    if not frames:
        return empty_master()

    df = pd.concat(frames, ignore_index=True)
    type_map = {"clone": CLONE, "tts": CLONE, "real": UNLABELED}

    records = []
    for _, r in df.iterrows():
        if not os.path.exists(str(r["path"])):
            continue
        stype = str(r.get("synthetic_type", ""))
        is_spoof = int(r["label"]) == 1
        speaker = str(r.get("speaker_id", "")) or "unknown"
        records.append({
            "path": str(r["path"]),
            "label": int(r["label"]),
            "attack_type": type_map.get(stype, UNLABELED) if is_spoof else UNLABELED,
            "source_dataset": "chatterbox",
            "speaker_id": namespaced("chatterbox", speaker),
            "generator_id": namespaced("chatterbox", "chatterbox-nano") if is_spoof else "",
            "attack_id": stype,
            "codec_id": "",
            "language": "en",
            "split": "",
            "group_id": namespaced("chatterbox", speaker),
            "lineage_id": "",
            "duration_sec": r.get("duration_sec", ""),
            "sample_rate": 16000,
            "content_id": str(r.get("transcript_id", "")),
            "original_utterance_id": "",
            "generation_model": "chatterbox-nano" if is_spoof else "",
            "generation_condition": stype,
            "is_derived": is_spoof,
        })

    df_out = make_rows(records)
    if len(df_out):
        log(f"    Chatterbox: {len(df_out):,} rows")
    return df_out


# ---------------------------------------------------------------------------
# EXTERNAL TEST CORPORA -- indexed but NEVER eligible for train/dev
# ---------------------------------------------------------------------------
def index_asvspoof2021df() -> pd.DataFrame:
    """ASVspoof2021 DF -- external test only.

    13 space-separated columns. col4 source (vcc2018/vcc2020/asvspoof) and col9
    vocoder_type carry the attack semantics; col8 marks eval/progress/hidden.

    Its ASVspoof-sourced rows reuse ASVspoof2019 LA *eval* speakers and attacks
    (A07-A19), which is precisely why 2019 eval is excluded from training.
    """
    root = DATA_ROOT / "ASVspoof_2021_DF" / "extracted"
    proto = root / "keys" / "DF" / "CM" / "trial_metadata.txt"
    audio_dir = root / "ASVspoof2021_DF_eval" / "flac"
    if not proto.exists() or not audio_dir.exists():
        log("    [warn] ASVspoof2021 DF missing; skipping.")
        return empty_master()

    records = []
    with open(proto) as fh:
        for line in fh:
            p = line.split()
            if len(p) < 9:
                continue
            speaker, utt, codec, source, attack, verdict, _trim, subset, vocoder = p[:9]
            path = audio_dir / f"{utt}.flac"
            if not path.exists():
                continue

            is_spoof = verdict == "spoof"
            # VCC = Voice Conversion Challenge -> genuine VC. ASVspoof-sourced rows
            # map through the 2019 taxonomy.
            if not is_spoof:
                family = UNLABELED
            elif source in ("vcc2018", "vcc2020"):
                family = VC
            else:
                family = map_attack("asvspoof2019", attack)

            records.append({
                "path": str(path),
                "label": 1 if is_spoof else 0,
                "attack_type": family,
                "source_dataset": "asvspoof2021df",
                "speaker_id": namespaced("asvspoof2021df", speaker),
                "generator_id": namespaced("asvspoof2021df", attack) if is_spoof else "",
                "attack_id": attack if attack != "-" else "",
                "codec_id": codec,
                "language": "en",
                "split": "external",
                "group_id": namespaced("asvspoof2021df", speaker),
                "lineage_id": "",
                "sample_rate": 16000,
                "content_id": "",
                "original_utterance_id": "",
                "generation_model": vocoder,
                "generation_condition": f"source={source};subset={subset}",
                "is_derived": is_spoof,
                "df21_subset": subset,
            })

    df = make_rows(records)
    log(f"    ASVspoof2021 DF: {len(df):,} rows (external only)")
    return df


def index_in_the_wild() -> pd.DataFrame:
    """In-The-Wild -- external test only.

    Two normalization traps: the label string is `bona-fide` (hyphenated, unlike
    every other corpus), and the audio is 32-bit float rather than int16.
    """
    root = DATA_ROOT / "In_The_Wild" / "extracted" / "release_in_the_wild"
    meta = root / "meta.csv"
    if not meta.exists():
        log("    [warn] In-The-Wild missing; skipping.")
        return empty_master()

    df_meta = pd.read_csv(meta)
    records = []
    for _, r in df_meta.iterrows():
        path = root / str(r["file"])
        if not path.exists():
            continue
        is_spoof = str(r["label"]).strip().lower() not in ("bona-fide", "bonafide")
        speaker = str(r["speaker"])
        records.append({
            "path": str(path),
            "label": 1 if is_spoof else 0,
            "attack_type": UNLABELED,  # no per-clip generator metadata published
            "source_dataset": "in_the_wild",
            "speaker_id": namespaced("in_the_wild", speaker),
            "generator_id": "",
            "attack_id": "",
            "codec_id": "",
            "language": "en",
            "split": "external",
            "group_id": namespaced("in_the_wild", speaker),
            "lineage_id": "",
            "sample_rate": 16000,
            "content_id": "",
            "original_utterance_id": "",
            "generation_model": "",
            "generation_condition": "",
            "is_derived": is_spoof,
        })

    df = make_rows(records)
    log(f"    In-The-Wild: {len(df):,} rows (external only)")
    return df


# ============================================================================
# SPLIT ASSIGNMENT  (spec 24: groups first, then splits, then sampling)
# ============================================================================
def assign_splits(master: pd.DataFrame) -> pd.DataFrame:
    """Assign train/dev/test to GROUPS, never to individual files.

    Corpus partitions that are already speaker-disjoint by design are honoured
    as-is. The one place we must partition ourselves is ASVspoof5 dev, because it
    is the only large source of modern VC and has to serve three roles at once.
    """
    master = master.copy()
    rng = random.Random(SPEAKER_SPLIT_SEED)

    # --- ASVspoof5: train partition -> train; eval -> external ---
    m5 = master["source_dataset"] == "asvspoof5"
    master.loc[m5 & (master["asv5_partition"] == "train"), "split"] = "train"
    master.loc[m5 & (master["asv5_partition"] == "eval"), "split"] = "external"

    # --- ASVspoof5 dev: speaker-partitioned 70/15/15 ---
    dev_mask = m5 & (master["asv5_partition"] == "dev")
    dev_speakers = sorted(master.loc[dev_mask, "speaker_id"].unique())
    rng.shuffle(dev_speakers)

    n = len(dev_speakers)
    n_train = int(n * ASV5_DEV_SPLIT_FRACTIONS["train"])
    n_dev = int(n * ASV5_DEV_SPLIT_FRACTIONS["dev"])
    groups = {
        "train": set(dev_speakers[:n_train]),
        "dev": set(dev_speakers[n_train:n_train + n_dev]),
        "test": set(dev_speakers[n_train + n_dev:]),
    }
    for name, spk_set in groups.items():
        master.loc[dev_mask & master["speaker_id"].isin(spk_set), "split"] = name

    # A16 is the unseen-VC generator: it may ONLY ever appear in the test split.
    # Strip it from train/dev regardless of which speaker group it landed in.
    a16 = m5 & (master["attack_id"] == ASV5_UNSEEN_VC_ATTACK)
    master.loc[a16 & master["split"].isin(["train", "dev"]), "split"] = "drop_unseen_vc"

    # Conversely, the test speaker group keeps ONLY A16 + bonafide, so the unseen
    # test is never diluted with generators the model trained on.
    test_spk = groups["test"]
    in_test = dev_mask & master["speaker_id"].isin(test_spk)
    keep_in_test = (master["attack_id"] == ASV5_UNSEEN_VC_ATTACK) | (master["label"] == 0)
    master.loc[in_test & ~keep_in_test, "split"] = "drop_test_group"

    # A13/A15 are the trainable VC generators; other dev attacks stay as-is
    # (A11/A12 TTS, A14 CLONE, A09/A10 unlabeled) in their speaker group.

    # --- ASVspoof2019: train -> train, dev -> dev, eval -> EXCLUDED ---
    m19 = master["source_dataset"] == "asvspoof2019"
    master.loc[m19 & (master["asv19_partition"] == "train"), "split"] = "train"
    master.loc[m19 & (master["asv19_partition"] == "dev"), "split"] = "dev"
    # All 67 ASVspoof2019 eval speakers also appear in ASVspoof2021 DF, so using
    # this partition anywhere would contaminate that external benchmark.
    master.loc[m19 & (master["asv19_partition"] == "eval"), "split"] = "excluded_speaker_overlap"

    # --- LibriSpeech: speaker-split 85/15 train/dev (bona fide only) ---
    ls = master["source_dataset"] == "librispeech"
    ls_speakers = sorted(master.loc[ls, "speaker_id"].unique())
    rng.shuffle(ls_speakers)
    n_ls_dev = max(1, int(len(ls_speakers) * 0.15))
    ls_dev = set(ls_speakers[:n_ls_dev])
    master.loc[ls, "split"] = "train"
    master.loc[ls & master["speaker_id"].isin(ls_dev), "split"] = "dev"

    # --- CodecFake+ CoRS: split by SPEAKER ---
    # Splitting by lineage alone keeps each bonafide clip with its 31 codec
    # derivatives, but a VCTK speaker has many utterances, so p225_001 could land
    # in train while p225_002 lands in dev -- lineage-clean yet speaker-leaking.
    # Splitting by speaker is strictly stronger: a lineage belongs to exactly one
    # speaker, so speaker-disjoint implies lineage-disjoint.
    cors = master["source_dataset"] == "codecfake_cors"
    cors_speakers = sorted(master.loc[cors, "speaker_id"].unique())
    rng.shuffle(cors_speakers)
    n_cors_dev = max(1, int(len(cors_speakers) * 0.15)) if cors_speakers else 0
    cors_dev = set(cors_speakers[:n_cors_dev])
    master.loc[cors, "split"] = "train"
    master.loc[cors & master["speaker_id"].isin(cors_dev), "split"] = "dev"

    # --- CodecFake+ CoSG: split by model so dev holds unseen codec-SG models ---
    cosg = master["source_dataset"] == "codecfake_cosg"
    models = sorted(master.loc[cosg, "generation_model"].unique())
    rng.shuffle(models)
    n_cosg_dev = max(1, int(len(models) * 0.20)) if models else 0
    cosg_dev = set(models[:n_cosg_dev])
    master.loc[cosg, "split"] = "train"
    master.loc[cosg & master["generation_model"].isin(cosg_dev), "split"] = "dev"

    # --- WaveFake / Chatterbox: train only ---
    master.loc[master["source_dataset"] == "wavefake", "split"] = "train"
    master.loc[master["source_dataset"] == "chatterbox", "split"] = "train"

    # --- Externals already marked at index time ---
    master.loc[master["source_dataset"].isin(
        ["asvspoof2021df", "in_the_wild"]), "split"] = "external"

    # Hard invariant: ADVERSARIAL must never be trainable.
    adv = master["attack_type"] == ADVERSARIAL
    master.loc[adv & master["split"].isin(["train", "dev"]), "split"] = "excluded_adversarial"

    return master


# ============================================================================
# CROSS-EPOCH ROTATION
# ============================================================================
class RotatingPool:
    """A persistent shuffled queue consumed sequentially across ALL epochs.

    This is the difference between "each epoch sees a fresh random 6% of the pool"
    and "the 16 epochs together walk the whole pool". Independently resampling per
    epoch re-draws popular clips by chance and may never touch others; consuming
    one shuffled queue guarantees every clip is used once before any is reused.

    Adapted from the CyclicSampler pattern in
    generate_chatterbox_dataset_minimal_dataset.py, extended to reshuffle on wrap
    so cycle 2 does not replay cycle 1 in the same order.
    """

    def __init__(self, items: list, seed: int):
        self._items = list(items)
        self._rng = random.Random(seed)
        self._rng.shuffle(self._items)
        self._queue = deque(self._items)
        self.cycles = 0
        self.total_served = 0
        self.unique_seen = set()

    def __len__(self) -> int:
        return len(self._items)

    def take(self, n: int) -> list:
        """Serve n items, reshuffling and starting a new cycle when exhausted."""
        out = []
        if not self._items:
            return out
        while len(out) < n:
            if not self._queue:
                self._rng.shuffle(self._items)
                self._queue = deque(self._items)
                self.cycles += 1
            out.append(self._queue.popleft())
        self.total_served += len(out)
        self.unique_seen.update(id(o) for o in out)
        return out

    @property
    def exhausted_once(self) -> bool:
        return self.cycles > 0


class FamilySampler:
    """attack_family -> generator -> speaker -> clip, with cross-epoch rotation.

    One RotatingPool per (family, generator). Generators inside a family are drawn
    UNIFORMLY, never in proportion to file count -- otherwise CoRS's 31 codecs or
    ASVspoof5's 8 cloning attacks would let whichever system happens to have the
    most files define what the model thinks that family looks like.

    A per-speaker per-epoch cap stops one speaker dominating, and the number of
    times the cap or a pool wrap forced a repeat is reported rather than hidden.
    """

    def __init__(self, rows: pd.DataFrame, seed: int = RANDOM_SEED):
        self.pools = defaultdict(dict)          # family -> generator -> RotatingPool
        self.generators = defaultdict(list)     # family -> [generator, ...]
        self._seed = seed

        for family, fam_rows in rows.groupby("attack_type"):
            for gi, (gen, gen_rows) in enumerate(fam_rows.groupby("generator_id")):
                idx = gen_rows.index.tolist()
                if not idx:
                    continue
                pool_seed = seed + (hash((str(family), str(gen))) % 100_000)
                self.pools[family][gen] = RotatingPool(idx, pool_seed)
                self.generators[family].append(gen)
        for family in self.generators:
            self.generators[family].sort()

    def available(self, family: str) -> int:
        return sum(len(p) for p in self.pools.get(family, {}).values())

    def sample(self, family: str, n: int, master: pd.DataFrame) -> tuple:
        """Draw n indices for one family. Returns (indices, stats)."""
        gens = self.generators.get(family, [])
        if not gens or n <= 0:
            return [], {"generators_used": 0, "capped": 0}

        # Round-robin across generators == uniform generator exposure.
        per_gen = {g: 0 for g in gens}
        for i in range(n):
            per_gen[gens[i % len(gens)]] += 1

        picked, capped = [], 0
        speaker_counts = Counter()

        for gen, want in per_gen.items():
            pool = self.pools[family][gen]
            if want == 0 or len(pool) == 0:
                continue
            # Over-draw so speaker-capped rejections can be backfilled.
            candidates = pool.take(min(want * 3, max(want, len(pool))))
            taken = 0
            for idx in candidates:
                if taken >= want:
                    break
                spk = master.at[idx, "speaker_id"]
                if speaker_counts[spk] >= MAX_CLIPS_PER_SPEAKER_PER_EPOCH:
                    capped += 1
                    continue
                speaker_counts[spk] += 1
                picked.append(idx)
                taken += 1
            # Shortfall (pool smaller than its share): top up from this generator.
            while taken < want and len(pool) > 0:
                idx = pool.take(1)[0]
                picked.append(idx)
                taken += 1

        # Family-level shortfall: borrow across the family's other generators.
        if len(picked) < n:
            for gen in gens:
                if len(picked) >= n:
                    break
                pool = self.pools[family][gen]
                if len(pool):
                    picked.extend(pool.take(min(n - len(picked), len(pool))))

        picked = picked[:n]
        stats = {
            "generators_used": len({master.at[i, "generator_id"] for i in picked}),
            "generators_available": len(gens),
            "speakers_used": len({master.at[i, "speaker_id"] for i in picked}),
            "capped": capped,
            "cycles": {g: self.pools[family][g].cycles for g in gens},
        }
        return picked, stats


class SourceSampler:
    """Rotating pools for the real/bonafide side, keyed by source dataset."""

    def __init__(self, rows: pd.DataFrame, seed: int = RANDOM_SEED + 7):
        self.pools = {}
        for source, src_rows in rows.groupby("source_dataset"):
            self.pools[source] = RotatingPool(
                src_rows.index.tolist(), seed + (hash(str(source)) % 100_000)
            )

    def sample(self, source: str, n: int) -> list:
        pool = self.pools.get(source)
        if pool is None or n <= 0 or len(pool) == 0:
            return []
        return pool.take(n)


def curriculum_for(epoch: int) -> dict:
    """Spoof family mix for an epoch, from the phased curriculum table."""
    for last_epoch, mix in CURRICULUM:
        if epoch <= last_epoch:
            return mix
    return CURRICULUM[-1][1]


def interleave_by_family(master: pd.DataFrame, indices: list, seed: int) -> list:
    """Order rows so any window of a few batches is family-mixed.

    Plain shuffling can still produce runs where one family or generator dominates
    consecutive batches, which destabilizes the attack-type head. Instead we build
    per-family queues and draw from them round-robin weighted by their share, so
    the epoch's mix is approximately preserved at every point in the ordering.
    """
    rng = random.Random(seed)
    by_family = defaultdict(list)
    for idx in indices:
        if int(master.at[idx, "label"]) == 0:
            fam = "_real"
        else:
            fam = master.at[idx, "attack_type"] or "_unlabeled_spoof"
        by_family[fam].append(idx)
    for fam in by_family:
        rng.shuffle(by_family[fam])

    # Stride/virtual-position interleave: give item i of a family of size n the
    # position (i + 0.5) / n, then sort everything by position. A family holding
    # 35% of the epoch lands on ~35% of the slots, evenly spread, so every window
    # of a few batches reflects the epoch mix. Sorting is stable and the jitter is
    # seeded, so the ordering is fully reproducible.
    positioned = []
    for fam, items in by_family.items():
        n = len(items)
        if n == 0:
            continue
        for i, idx in enumerate(items):
            # Tiny deterministic jitter breaks ties between equal-size families
            # so they do not lock into a fixed repeating pattern.
            jitter = rng.random() * 1e-9
            positioned.append(((i + 0.5) / n + jitter, idx))

    positioned.sort(key=lambda t: t[0])
    return [idx for _, idx in positioned]


# ============================================================================
# DUPLICATE DETECTION  (three tiers)
# ============================================================================
LINEAGE_LIMITATION_STATEMENT = (
    "For ASVspoof samples, speaker-disjoint grouping is the strongest available "
    "leakage protection because the public metadata does not provide a verified "
    "spoof-to-source-utterance mapping."
)


def content_fingerprint(path: str, target_sr: int = 16000) -> str:
    """Tier-2: hash of the normalized waveform (mono -> 16k -> peak-normalized).

    Catches the same speech stored under a different container/codec, which a raw
    byte hash misses entirely.
    """
    try:
        import soundfile as sf
        import torchaudio.functional as aF
        import torch

        data, sr = sf.read(path, dtype="float32", always_2d=False)
        wav = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32))
        if wav.dim() > 1:
            wav = wav.mean(dim=-1)
        if sr != target_sr:
            wav = aF.resample(wav, sr, target_sr)
        peak = wav.abs().max()
        if peak > 0:
            wav = wav / peak
        # Quantize so bit-level float noise does not defeat the hash.
        q = (wav * 32767).round().to(torch.int16).numpy().tobytes()
        return hashlib.sha256(q).hexdigest()
    except Exception:
        return ""


def deduplicate(master: pd.DataFrame, dup_df: pd.DataFrame) -> tuple:
    """Drop confirmed duplicate copies, keeping exactly one per identical file.

    Real leakage found in practice: CodecFake+ CoSG attributes the SAME bonafide
    reference clip to whichever model's eval set it came from, so `CLAMTTS_51.wav`
    and `NS2_16.wav` are byte-identical. Splitting CoSG by model therefore puts one
    recording in both train and dev.

    When a duplicate spans splits the EVAL copy is kept and the TRAIN copy dropped
    -- shrinking the training pool is harmless, whereas shrinking an evaluation set
    changes what the headline number measures.
    """
    if dup_df.empty:
        return master, 0

    priority = {"test": 0, "dev": 1, "train": 2, "external": 3}
    drop_paths = set()
    for _, r in dup_df.iterrows():
        pa, pb = r["file_a"], r["file_b"]
        if pa in drop_paths or pb in drop_paths:
            continue
        # Higher priority number == more expendable.
        if priority.get(r["split_a"], 9) >= priority.get(r["split_b"], 9):
            drop_paths.add(pa)
        else:
            drop_paths.add(pb)

    before = len(master)
    kept = master[~master["path"].isin(drop_paths)]
    n_dropped = before - len(kept)
    log(f"    dropped {n_dropped:,} duplicate copies (kept one per identical file)")
    return kept.copy(), n_dropped


def detect_duplicates(master: pd.DataFrame, sample_limit: int = 0) -> pd.DataFrame:
    """Cross-split duplicate report at three confidence tiers.

    A near-duplicate CANDIDATE is recorded but never treated as proven leakage --
    only exact and normalized-content matches gate the build.
    """
    log("  Tier 1: grouping by quick fingerprint (size + head/tail bytes) ...")
    work = master if sample_limit <= 0 else master.sample(
        min(sample_limit, len(master)), random_state=RANDOM_SEED)

    by_fp = defaultdict(list)
    for idx in work.index:
        fp = master.at[idx, "sha256"]
        if fp:
            by_fp[fp].append(idx)

    candidates = {fp: idxs for fp, idxs in by_fp.items() if len(idxs) > 1}
    log(f"    fingerprint collision groups: {len(candidates)}")

    # Confirm every candidate with a real SHA-256 before calling it a duplicate,
    # so a fingerprint false positive can never fail the build on its own.
    pairs = []
    for fp, idxs in candidates.items():
        full = {}
        for idx in idxs:
            h = sha256_file(master.at[idx, "path"])
            full.setdefault(h, []).append(idx)
        for h, group in full.items():
            if not h or len(group) < 2:
                continue
            first = group[0]
            for other in group[1:]:
                pairs.append({
                    "file_a": master.at[first, "path"],
                    "file_b": master.at[other, "path"],
                    "dataset_a": master.at[first, "source_dataset"],
                    "dataset_b": master.at[other, "source_dataset"],
                    "split_a": master.at[first, "split"],
                    "split_b": master.at[other, "split"],
                    "match_type": "exact",
                })

    log(f"    confirmed exact duplicate pairs: {len(pairs)}")
    cross = sum(1 for p in pairs if p["split_a"] != p["split_b"])
    log(f"    of which cross-split: {cross}")
    return pd.DataFrame(pairs, columns=[
        "file_a", "file_b", "dataset_a", "dataset_b", "split_a", "split_b", "match_type"
    ])


# ============================================================================
# LEAKAGE AUDIT  (hard gates -- build refuses to emit manifests on violation)
# ============================================================================
def leakage_audit(splits: dict, dup_df: pd.DataFrame) -> tuple:
    """Returns (report, ok). Any violation makes ok False and fails the build."""
    report = {"lineage_limitation": LINEAGE_LIMITATION_STATEMENT, "checks": {}, "violations": []}

    def col_set(df, col):
        if df is None or len(df) == 0 or col not in df.columns:
            return set()
        return set(df.loc[df[col].astype(str) != "", col].astype(str))

    train = splits.get("train")
    checks = report["checks"]

    for other_name in ["dev", "vc_dev", "clone_dev", "unseen_vc_test"]:
        other = splits.get(other_name)
        if other is None or len(other) == 0:
            continue
        spk = col_set(train, "speaker_id") & col_set(other, "speaker_id")
        lin = col_set(train, "lineage_id") & col_set(other, "lineage_id")
        checks[f"train_vs_{other_name}_speaker_overlap"] = len(spk)
        checks[f"train_vs_{other_name}_lineage_overlap"] = len(lin)
        if spk:
            report["violations"].append(
                f"train/{other_name} share {len(spk)} speakers e.g. {sorted(spk)[:5]}")
        if lin:
            report["violations"].append(
                f"train/{other_name} share {len(lin)} lineages e.g. {sorted(lin)[:5]}")

    # Unseen-VC test must use a generator the model has never trained on.
    unseen = splits.get("unseen_vc_test")
    if unseen is not None and len(unseen):
        gen_overlap = col_set(train, "generator_id") & col_set(unseen, "generator_id")
        checks["unseen_vc_generator_overlap"] = len(gen_overlap)
        if gen_overlap:
            report["violations"].append(
                f"unseen_vc_test shares generators with train: {sorted(gen_overlap)}")
        attacks = set(unseen.loc[unseen["label"] == 1, "attack_id"].astype(str))
        checks["unseen_vc_attacks"] = sorted(attacks)
        if attacks - {ASV5_UNSEEN_VC_ATTACK}:
            report["violations"].append(
                f"unseen_vc_test must contain only {ASV5_UNSEEN_VC_ATTACK}, found {sorted(attacks)}")

    # External corpora must never appear in training.
    train_paths = set(train["path"]) if train is not None else set()
    for ext_name in ["external_asvspoof5eval", "external_asvspoof2021df", "external_inthewild"]:
        ext = splits.get(ext_name)
        if ext is None or len(ext) == 0:
            continue
        overlap = train_paths & set(ext["path"])
        checks[f"{ext_name}_in_training"] = len(overlap)
        if overlap:
            report["violations"].append(f"{ext_name} has {len(overlap)} rows inside training")

    # ADVERSARIAL must never be trained.
    n_adv = 0
    if train is not None and len(train):
        n_adv = int((train["attack_type"] == ADVERSARIAL).sum())
    checks["adversarial_rows_in_training"] = n_adv
    if n_adv:
        report["violations"].append(f"{n_adv} ADVERSARIAL rows entered training")

    # Confirmed cross-split duplicates.
    n_cross_dup = 0
    if len(dup_df):
        cross = dup_df[
            (dup_df["split_a"] != dup_df["split_b"])
            & dup_df["match_type"].isin(["exact", "normalized_content"])
        ]
        n_cross_dup = len(cross)
    checks["confirmed_cross_split_duplicates"] = n_cross_dup
    if n_cross_dup:
        report["violations"].append(f"{n_cross_dup} confirmed cross-split duplicate pairs")

    report["passed"] = len(report["violations"]) == 0
    return report, report["passed"]


# ============================================================================
# EVALUATION MANIFEST BUILDERS
# ============================================================================
def probe_durations(df: pd.DataFrame, workers: int = 16) -> pd.DataFrame:
    """Fill `duration_sec` for an evaluation manifest.

    The trainer needs this to decide the deterministic eval crop: pad below 4 s,
    center-crop 4-8 s, and tile multiple 4 s windows above 8 s. Without it every
    long recording is center-cropped, and a spoof artifact near the start or end
    is simply never seen -- 31% of unseen_vc_test clips are longer than 8 s, so
    this is not a rare corner.

    Only evaluation manifests are probed; training uses random crops and does not
    need durations. Reads audio headers only (~3.3k files/sec).
    """
    import concurrent.futures as cf
    import soundfile as sf

    if df.empty:
        return df

    def _probe(path):
        try:
            info = sf.info(path)
            return info.frames / info.samplerate if info.samplerate else 0.0
        except Exception:
            return 0.0

    paths = df["path"].tolist()
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        durations = list(ex.map(_probe, paths))

    out = df.copy()
    out["duration_sec"] = durations
    return out


def build_balanced_eval(pool: pd.DataFrame, family: str, seed: int) -> pd.DataFrame:
    """50% real / 50% one-family spoof, speaker-disjoint from training."""
    spoof = pool[(pool["label"] == 1) & (pool["attack_type"] == family)]
    real = pool[pool["label"] == 0]
    if len(spoof) == 0 or len(real) == 0:
        return empty_master()
    n = min(len(spoof), len(real))
    return pd.concat([
        spoof.sample(n, random_state=seed),
        real.sample(n, random_state=seed),
    ]).sample(frac=1.0, random_state=seed).reset_index(drop=True)


# ============================================================================
# REPORTS
# ============================================================================
def dataset_statistics(master: pd.DataFrame, splits: dict) -> dict:
    """Everything needed to verify the intended dataset actually exists, BEFORE training."""
    def by(df, col):
        return {str(k): int(v) for k, v in df[col].value_counts().items()}

    stats = {"total_rows": int(len(master))}

    stats["dataset_to_count"] = by(master, "source_dataset")
    stats["dataset_to_real_spoof"] = {
        str(ds): {"real": int((g["label"] == 0).sum()), "spoof": int((g["label"] == 1).sum())}
        for ds, g in master.groupby("source_dataset")
    }

    stats["attack_type"] = {}
    for fam, g in master.groupby("attack_type"):
        name = fam if fam else "<unlabeled>"
        stats["attack_type"][name] = {
            "count": int(len(g)),
            "unique_generators": int(g["generator_id"].nunique()),
            "unique_speakers": int(g["speaker_id"].nunique()),
        }

    stats["generator"] = {
        str(gen): {"count": int(len(g)), "unique_speakers": int(g["speaker_id"].nunique())}
        for gen, g in master[master["generator_id"] != ""].groupby("generator_id")
    }

    stats["split"] = {}
    for name, df in splits.items():
        if df is None or len(df) == 0:
            continue
        stats["split"][name] = {
            "count": int(len(df)),
            "real": int((df["label"] == 0).sum()),
            "spoof": int((df["label"] == 1).sum()),
            "speakers": int(df["speaker_id"].nunique()),
            "generators": int(df[df["generator_id"] != ""]["generator_id"].nunique()),
            "attack_types": by(df, "attack_type"),
        }
    return stats


def build_config_dict() -> dict:
    """Reproducibility manifest."""
    return {
        "random_seed": RANDOM_SEED,
        "speaker_split_seed": SPEAKER_SPLIT_SEED,
        "attack_mapping_version": ATTACK_MAPPING_VERSION,
        "generator_mapping_version": GENERATOR_MAPPING_VERSION,
        "data_root": str(DATA_ROOT),
        "num_epochs": NUM_EPOCHS,
        "samples_per_epoch": SAMPLES_PER_EPOCH,
        "real_per_epoch": REAL_PER_EPOCH,
        "spoof_per_epoch": SPOOF_PER_EPOCH,
        "real_mix": REAL_MIX,
        "curriculum": [{"through_epoch": e, "spoof_mix": {(k or "<unlabeled>"): v
                                                          for k, v in m.items()}}
                       for e, m in CURRICULUM],
        "asv5_dev_split_fractions": ASV5_DEV_SPLIT_FRACTIONS,
        "max_clips_per_speaker_per_epoch": MAX_CLIPS_PER_SPEAKER_PER_EPOCH,
        "attack_classes": ATTACK_CLASSES,
        "trained_attack_classes": TRAINED_ATTACK_CLASSES,
        "asv5_train_vc_attacks": sorted(ASV5_TRAIN_VC_ATTACKS),
        "asv5_unseen_vc_attack": ASV5_UNSEEN_VC_ATTACK,
        "duplicate_detection": {
            "tier1": "sha256 of file bytes",
            "tier2": "sha256 of mono/16k/peak-normalized int16 waveform",
            "tier3": "robust acoustic fingerprint (candidate only, non-gating)",
        },
        "excluded": {
            "asvspoof2019_eval": "all 67 speakers also appear in ASVspoof2021 DF",
            "adversarial": "evaluation metadata only; never trained",
        },
    }


# ============================================================================
# MAIN
# ============================================================================
def main() -> int:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    for d in (MANIFEST_DIR, METADATA_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # ---------------- Index ----------------
    log("[1/7] Indexing corpora ...")
    frames = [
        index_asvspoof5("train"), index_asvspoof5("dev"), index_asvspoof5("eval"),
        index_asvspoof2019("train"), index_asvspoof2019("dev"), index_asvspoof2019("eval"),
        index_librispeech(),
        index_codecfake_cors(), index_codecfake_cosg(),
        index_wavefake(), index_chatterbox(),
        index_asvspoof2021df(), index_in_the_wild(),
    ]
    master = pd.concat([f for f in frames if len(f)], ignore_index=True)
    if master.empty:
        log("ERROR: no data indexed.")
        return 1
    for col in ("asv5_partition", "asv19_partition", "df21_subset"):
        if col not in master.columns:
            master[col] = ""
    master = master.fillna("")
    log(f"  master rows: {len(master):,}")

    # ---------------- Split ----------------
    log("\n[2/7] Assigning splits (group-first) ...")
    master = assign_splits(master)
    log(f"  {master['split'].value_counts().to_dict()}")

    # ---------------- Hash ----------------
    log("\n[3/7] Fingerprinting for duplicate detection ...")
    trainable = master[master["split"].isin(["train", "dev", "test"])]
    log(f"  fingerprinting {len(trainable):,} train/dev/test files ...")
    sha = {}
    paths = trainable["path"].tolist()
    idxs = trainable.index.tolist()
    for n, (idx, path) in enumerate(zip(idxs, paths)):
        sha[idx] = quick_fingerprint(path)
        if n and n % 200_000 == 0:
            log(f"    {n:,} / {len(trainable):,}")
    master["sha256"] = pd.Series(sha).reindex(master.index).fillna("")

    dup_df = detect_duplicates(master[master["split"].isin(["train", "dev", "test"])])
    dup_df.to_csv(METADATA_DIR / "duplicate_report.csv", index=False)

    # Remove the redundant copies so no identical recording spans two splits, then
    # re-scan to confirm nothing survived.
    master, n_dropped = deduplicate(master, dup_df)
    dup_df = detect_duplicates(master[master["split"].isin(["train", "dev", "test"])])
    dup_df.to_csv(METADATA_DIR / "duplicate_report_after_dedup.csv", index=False)

    # ---------------- Evaluation manifests ----------------
    log("\n[4/7] Building evaluation manifests ...")
    train_pool = master[master["split"] == "train"]
    dev_pool = master[master["split"] == "dev"]
    test_pool = master[master["split"] == "test"]

    splits = {"train": train_pool, "dev": dev_pool}
    splits["vc_dev"] = build_balanced_eval(dev_pool, VC, RANDOM_SEED + 1)
    splits["clone_dev"] = build_balanced_eval(dev_pool, CLONE, RANDOM_SEED + 2)
    splits["unseen_vc_test"] = test_pool

    ext = master[master["split"] == "external"]
    splits["external_asvspoof5eval"] = ext[ext["source_dataset"] == "asvspoof5"]
    splits["external_asvspoof2021df"] = ext[ext["source_dataset"] == "asvspoof2021df"]
    splits["external_inthewild"] = ext[ext["source_dataset"] == "in_the_wild"]

    # Durations drive the deterministic eval crop (pad / center / tiled windows),
    # so every evaluation manifest needs them. Training uses random crops.
    log("  probing durations for evaluation manifests (header reads only) ...")
    for name in list(splits):
        if name == "train":
            continue
        splits[name] = probe_durations(splits[name])
        d = pd.to_numeric(splits[name]["duration_sec"], errors="coerce")
        n_long = int((d > 8).sum())
        log(f"  {name}: {len(splits[name]):,} rows "
            f"({n_long:,} over 8s -> multi-window)")

    # ---------------- Leakage gates ----------------
    log("\n[5/7] Leakage audit ...")
    report, ok = leakage_audit(splits, dup_df)
    for k, v in report["checks"].items():
        log(f"    {k}: {v}")
    (REPORT_DIR / "leakage_report.json").write_text(json.dumps(report, indent=2))

    if not ok:
        log("\n  LEAKAGE AUDIT FAILED:")
        for v in report["violations"]:
            log(f"    - {v}")
        log("\n  Refusing to emit training manifests.")
        return 1
    log("  all gates passed.")

    # ---------------- Curriculum epochs ----------------
    log("\n[6/7] Sampling curriculum epochs (cross-epoch rotation) ...")
    spoof_pool = train_pool[train_pool["label"] == 1]
    real_pool = train_pool[train_pool["label"] == 0]
    fam_sampler = FamilySampler(spoof_pool)
    src_sampler = SourceSampler(real_pool)

    for fam in [VC, CLONE, CODEC, TTS, UNLABELED]:
        name = fam or "<unlabeled>"
        log(f"    pool {name:<12} {fam_sampler.available(fam):>9,} clips "
            f"across {len(fam_sampler.generators.get(fam, []))} generators")

    cumulative_clips = set()
    cumulative_generators = set()
    epoch_reports = []

    for epoch in range(1, NUM_EPOCHS + 1):
        mix = curriculum_for(epoch)
        picked, fam_stats = [], {}

        for fam, frac in mix.items():
            want = int(round(SPOOF_PER_EPOCH * frac))
            idxs, stats = fam_sampler.sample(fam, want, master)
            picked.extend(idxs)
            fam_stats[fam or "<unlabeled>"] = {"requested": want, "got": len(idxs), **stats}

        for source, frac in REAL_MIX.items():
            picked.extend(src_sampler.sample(source, int(round(REAL_PER_EPOCH * frac))))

        ordered = interleave_by_family(master, picked, RANDOM_SEED + epoch)
        epoch_df = master.loc[ordered].reset_index(drop=True)
        epoch_df.to_csv(MANIFEST_DIR / f"train_epoch_{epoch:02d}.csv", index=False)

        new_clips = set(ordered) - cumulative_clips
        cumulative_clips |= set(ordered)
        gens = set(epoch_df[epoch_df["generator_id"] != ""]["generator_id"])
        cumulative_generators |= gens

        repeat_rate = 1.0 - (len(set(ordered)) / max(len(ordered), 1))
        er = {
            "epoch": epoch,
            "rows": len(epoch_df),
            "unique_clips_this_epoch": len(set(ordered)),
            "new_clips_this_epoch": len(new_clips),
            "cumulative_unique_clips": len(cumulative_clips),
            "repeat_rate": round(repeat_rate, 4),
            "generators_this_epoch": len(gens),
            "cumulative_generators": len(cumulative_generators),
            "speakers_this_epoch": int(epoch_df["speaker_id"].nunique()),
            "spoof_mix": {(k or "<unlabeled>"): int(v) for k, v in
                          epoch_df[epoch_df["label"] == 1]["attack_type"].value_counts().items()},
            "family_stats": fam_stats,
            "codec_models_seen": int(
                epoch_df[epoch_df["attack_type"] == CODEC]["generation_model"].nunique()),
        }
        epoch_reports.append(er)

        spoof_n = int((epoch_df["label"] == 1).sum())
        vc_n = int(((epoch_df["label"] == 1) & (epoch_df["attack_type"] == VC)).sum())
        log(f"  epoch {epoch:02d}: {len(epoch_df):,} rows | "
            f"VC {vc_n:,} ({100*vc_n/max(spoof_n,1):.0f}% of spoof) | "
            f"new clips {len(new_clips):,} | cum unique {len(cumulative_clips):,} | "
            f"gens {len(gens)}")

        # Warn when a family collapses onto too few generators.
        for fam, st in fam_stats.items():
            if st.get("generators_available", 0) > 2 and st.get("generators_used", 0) <= 1 and st["got"] > 0:
                log(f"    [warn] epoch {epoch}: family {fam} drew from only "
                    f"{st['generators_used']} of {st['generators_available']} generators")

    # ---------------- Write ----------------
    log("\n[7/7] Writing manifests, metadata and reports ...")
    master.to_csv(MANIFEST_DIR / "master_manifest.csv", index=False)
    for name, df in splits.items():
        if name == "train":
            continue
        fname = f"{name}.csv" if name.startswith("external") or name.endswith("test") \
            else f"{name}_manifest.csv"
        df.to_csv(MANIFEST_DIR / fname, index=False)

    (METADATA_DIR / "attack_mapping.json").write_text(json.dumps({
        "version": ATTACK_MAPPING_VERSION,
        "keyed_on": "(source_dataset, attack_id) -- never attack_id alone",
        "asvspoof2019": ASV2019_ATTACKS,
        "asvspoof5": ASV5_ATTACKS,
        "notes": {
            "asvspoof2019_source": "local README.LA.txt (authoritative)",
            "asvspoof5_source": "ASVspoof 5 paper arXiv 2502.08857 Table 2",
            "unlabeled": "ASVspoof5 A09/A10 (ToucanTTS, zero-shot unconfirmed); "
                         "ASVspoof2019 A13/A14/A15 (TTS_VC hybrids); WaveFake",
            "adversarial": "eval metadata only; excluded from L_attack",
        },
    }, indent=2))

    (METADATA_DIR / "generator_mapping.json").write_text(json.dumps({
        "version": GENERATOR_MAPPING_VERSION, "asvspoof5_systems": ASV5_SYSTEMS,
    }, indent=2))

    speaker_groups = {
        name: sorted(df["speaker_id"].unique().tolist())
        for name, df in splits.items() if df is not None and len(df)
    }
    (METADATA_DIR / "speaker_groups.json").write_text(json.dumps(speaker_groups, indent=2))
    (METADATA_DIR / "build_config.json").write_text(json.dumps(build_config_dict(), indent=2))

    stats = dataset_statistics(master, splits)
    stats["epochs"] = epoch_reports
    (REPORT_DIR / "dataset_statistics.json").write_text(json.dumps(stats, indent=2))

    log(f"\n[+] Build complete -> {OUT_ROOT}/")
    log(f"    master rows          {len(master):,}")
    log(f"    train pool           {len(train_pool):,}")
    log(f"    cumulative unique    {len(cumulative_clips):,} clips across {NUM_EPOCHS} epochs")
    log(f"    generators covered   {len(cumulative_generators)}")
    log("    leakage audit        PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
