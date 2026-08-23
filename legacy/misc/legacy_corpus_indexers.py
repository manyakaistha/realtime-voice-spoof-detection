"""
Dead code parked from generate_chatterbox_dataset_minimal_dataset.py.

This is the raw-corpus indexing subsystem from the original (non-minimal)
generate_chatterbox_dataset.py pipeline: it scans ASVspoof 5 / ASVspoof 2019 LA /
ASVspoof 2021 DF / In-The-Wild / LibriSpeech / IndicVoices protocol files directly
and normalizes speaker ids across corpora. The minimal-dataset variant never calls
any of this -- its build_source_index() reads a pre-built minimal_audio_index.csv
(which already has a speaker_id column) instead of scanning raw corpora.

Kept here for reference in case a future run needs to rebuild minimal_audio_index.csv
from scratch by re-scanning the raw datasets. Not imported or executed by default.
"""

import glob
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from generate_chatterbox_dataset_minimal_dataset import Config

log = logging.getLogger("chatterbox_dataset")


def index_asvspoof5(cfg: "Config") -> pd.DataFrame:
    """Speaker id = column 0, label = column 8 (verified: both train.tsv and
    dev.track_1.tsv are uniformly 10 columns wide for bonafide AND spoof rows).
    The dev.track_2.trial.tsv file is intentionally NOT used here: its columns encode
    ASV trial semantics (target/nontarget/spoof), not a clean CM bonafide/spoof key."""
    root = cfg.datasets_root / "ASVspoof_5"
    specs = [
        (root / "protocols" / "ASVspoof5.train.tsv", root / "train", "train"),
        (root / "protocols" / "ASVspoof5.dev.track_1.tsv", root / "dev", "dev"),
    ]
    records = []
    for proto_path, audio_dir, split_name in specs:
        if not proto_path.exists() or not audio_dir.exists():
            log.warning(f"[ASVspoof5] missing {proto_path} or {audio_dir}; skipping {split_name} split.")
            continue
        log.info(f"[ASVspoof5] indexing {split_name} split ...")
        lookup = {Path(f).stem: f for f in glob.glob(str(audio_dir / "**" / "*.flac"), recursive=True)}
        with open(proto_path) as fh:
            for line in fh:
                parts = line.strip().split()
                if len(parts) != 10 or parts[8] != "bonafide":
                    continue
                path = lookup.get(parts[1])
                if path:
                    records.append({"path": path, "raw_speaker_id": parts[0], "source_corpus": "asvspoof5", "original_split": split_name})
    df = pd.DataFrame(records, columns=["path", "raw_speaker_id", "source_corpus", "original_split"])
    log.info(f"[ASVspoof5] genuine files indexed: {len(df)}")
    return df


def index_asvspoof2019_la(cfg: "Config") -> pd.DataFrame:
    """Speaker id = column 0, label = column 4 (5-column CM protocol format)."""
    root = cfg.datasets_root / "ASVspoof_2019_LA"
    proto_dir = root / "ASVspoof2019_LA_cm_protocols"
    specs = [
        (proto_dir / "ASVspoof2019.LA.cm.train.trn.txt", root / "ASVspoof2019_LA_train" / "flac", "train"),
        (proto_dir / "ASVspoof2019.LA.cm.dev.trl.txt", root / "ASVspoof2019_LA_dev" / "flac", "dev"),
        (proto_dir / "ASVspoof2019.LA.cm.eval.trl.txt", root / "ASVspoof2019_LA_eval" / "flac", "eval"),
    ]
    records = []
    for proto_path, audio_dir, split_name in specs:
        if not proto_path.exists() or not audio_dir.exists():
            log.warning(f"[ASVspoof2019LA] missing {proto_path} or {audio_dir}; skipping {split_name} split.")
            continue
        log.info(f"[ASVspoof2019LA] indexing {split_name} split ...")
        with open(proto_path) as fh:
            for line in fh:
                parts = line.strip().split()
                if len(parts) != 5 or parts[4] != "bonafide":
                    continue
                path = audio_dir / f"{parts[1]}.flac"
                if path.exists():
                    records.append({"path": str(path), "raw_speaker_id": parts[0], "source_corpus": "asvspoof2019_la", "original_split": split_name})
    df = pd.DataFrame(records, columns=["path", "raw_speaker_id", "source_corpus", "original_split"])
    log.info(f"[ASVspoof2019LA] genuine files indexed: {len(df)}")
    return df


def index_asvspoof2021_df(cfg: "Config") -> pd.DataFrame:
    """Speaker id = column 0, label = column 5 (trial_metadata.txt).
    NOTE: ASVspoof2021 DF reuses the ASVspoof2019 LA source speaker pool -- many
    bonafide rows here carry the exact same "LA_####" codes as 2019 LA. That overlap
    is handled centrally in normalize_speaker_id(), not here."""
    root = cfg.datasets_root / "ASVspoof_2021_DF"
    proto_path = root / "extracted" / "keys" / "DF" / "CM" / "trial_metadata.txt"
    audio_dir = root / "extracted" / "ASVspoof2021_DF_eval" / "flac"
    columns = ["path", "raw_speaker_id", "source_corpus", "original_split"]
    if not proto_path.exists() or not audio_dir.exists():
        log.warning(f"[ASVspoof2021DF] missing {proto_path} or {audio_dir}; excluding this corpus.")
        return pd.DataFrame(columns=columns)
    log.info("[ASVspoof2021DF] indexing eval split ...")
    records = []
    with open(proto_path) as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 6 or parts[5] != "bonafide":
                continue
            path = audio_dir / f"{parts[1]}.flac"
            if path.exists():
                records.append({"path": str(path), "raw_speaker_id": parts[0], "source_corpus": "asvspoof2021_df", "original_split": "eval"})
    df = pd.DataFrame(records, columns=columns)
    log.info(f"[ASVspoof2021DF] genuine files indexed: {len(df)}")
    return df


def index_in_the_wild(cfg: "Config") -> pd.DataFrame:
    """meta.csv has an explicit 'speaker' column (real names of ~54 public figures) --
    the most reliable speaker id of any corpus here."""
    root = cfg.datasets_root / "In_The_Wild" / "extracted" / "release_in_the_wild"
    meta_path = root / "meta.csv"
    columns = ["path", "raw_speaker_id", "source_corpus", "original_split"]
    if not meta_path.exists():
        log.warning(f"[InTheWild] missing {meta_path}; excluding this corpus.")
        return pd.DataFrame(columns=columns)
    log.info("[InTheWild] indexing ...")
    meta = pd.read_csv(meta_path)
    records = []
    for _, row in meta.iterrows():
        if str(row["label"]).strip() != "bona-fide":
            continue
        path = root / str(row["file"])
        if path.exists():
            records.append({"path": str(path), "raw_speaker_id": str(row["speaker"]), "source_corpus": "in_the_wild", "original_split": "all"})
    df = pd.DataFrame(records, columns=columns)
    log.info(f"[InTheWild] genuine files indexed: {len(df)}")
    return df


def index_librispeech(cfg: "Config") -> pd.DataFrame:
    """LibriSpeech is clean read speech with no spoof content at all, so every file
    found is genuine. Speaker id comes from the filename convention
    {speaker}-{chapter}-{utterance}.flac, which is robust to the extra nested
    'LibriSpeech/LibriSpeech/...' folder some downloaders (incl. torchaudio) create."""
    root = cfg.datasets_root / "LibriSpeech"
    columns = ["path", "raw_speaker_id", "source_corpus", "original_split"]
    if not root.exists():
        log.warning(f"[LibriSpeech] missing {root}; excluding this corpus.")
        return pd.DataFrame(columns=columns)
    log.info("[LibriSpeech] indexing (recursive glob) ...")
    files = glob.glob(str(root / "**" / "*.flac"), recursive=True)
    records = [{"path": f, "raw_speaker_id": Path(f).stem.split("-")[0], "source_corpus": "librispeech", "original_split": "train-clean-100"} for f in files]
    df = pd.DataFrame(records, columns=columns)
    log.info(f"[LibriSpeech] genuine files indexed: {len(df)}")
    return df


def index_indicvoices(cfg: "Config") -> pd.DataFrame:
    """As of this run, audio_deepfake_datasets/IndicVoices contains only a
    .cache/huggingface folder with .lock/.metadata files from an interrupted download
    and empty per-language folders -- zero actual audio. We report that clearly and
    contribute 0 genuine samples rather than pretending the corpus is usable.
    Documented fallback IF audio ever appears: IndicVoices does not ship a simple
    single protocol file the way the ASVspoof corpora do, so speaker id falls back to
    the immediate parent directory name (a language/session proxy, NOT a verified
    speaker identity) unless a sidecar metadata/jsonl/parquet with a
    speaker_id/client_id column is found alongside the audio."""
    root = cfg.datasets_root / "IndicVoices"
    columns = ["path", "raw_speaker_id", "source_corpus", "original_split"]
    if not root.exists():
        log.warning(f"[IndicVoices] directory {root} not found; excluding this corpus.")
        return pd.DataFrame(columns=columns)
    files = []
    for ext in ("*.wav", "*.flac", "*.mp3", "*.m4a"):
        files.extend(glob.glob(str(root / "**" / ext), recursive=True))
    if not files:
        log.warning(
            f"[IndicVoices] 0 audio files found under {root} (only .cache/huggingface lock/metadata files "
            "from an interrupted download, plus empty language folders). This corpus contributes 0 genuine "
            "samples until the actual audio is downloaded."
        )
        return pd.DataFrame(columns=columns)
    log.warning(
        f"[IndicVoices] {len(files)} audio files found, but no verified per-file speaker metadata was located; "
        "speaker_id is a DIRECTORY-NAME FALLBACK PROXY, not a verified identity. Treat speaker-disjointness "
        "for this corpus with caution."
    )
    records = [{"path": f, "raw_speaker_id": f"dirproxy:{Path(f).parent.name}", "source_corpus": "indicvoices", "original_split": "unknown"} for f in files]
    return pd.DataFrame(records, columns=columns)


_LA_ID_RE = re.compile(r"^LA_\d+$")
_LA_MERGE_CORPORA = {"asvspoof2019_la", "asvspoof2021_df"}


def normalize_speaker_id(source_corpus: str, raw_speaker_id: str) -> str:
    """ASVspoof2021 DF's eval protocol reuses the ASVspoof2019 LA speaker pool: many
    bonafide rows in trial_metadata.txt carry literal "LA_####" codes identical to 2019
    LA speaker ids. Namespacing purely by source_corpus would treat those as different
    people and could leak the same physical voice into both train and validation, so
    any "LA_####"-pattern id from either of these two corpora is merged into one shared
    namespace. Everything else is namespaced per corpus."""
    if source_corpus in _LA_MERGE_CORPORA and _LA_ID_RE.match(raw_speaker_id):
        return f"asvspoof_la_pool:{raw_speaker_id}"
    return f"{source_corpus}:{raw_speaker_id}"
