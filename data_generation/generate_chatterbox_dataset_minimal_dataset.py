"""
Chatterbox-Nano synthetic speech dataset generator for the voice-deepfake detector.

Builds a 20-epoch training set (16k real / 16k synthetic per epoch, synthetic split
8k voice-clone + 8k plain TTS) plus a speaker- and transcript-disjoint validation set.
Real audio comes from bona-fide recordings in ASVspoof 5 / ASVspoof 2019 LA /
ASVspoof 2021 DF / In-The-Wild / LibriSpeech (IndicVoices is wired in but currently
has no local audio - see index_indicvoices). Synthetic audio is generated exclusively
with Chatterbox-Nano (chatterbox-tts package). No telephony/DSP degradation is applied.

Transcripts come from fsicoli/common_voice_17_0's per-language transcript/*.tsv files
via huggingface_hub directly (not datasets.load_dataset() -- see load_transcript_pool
docstring for why).
"""

import argparse
import concurrent.futures
import csv
import gc
import hashlib
import logging
import os
import random
import re
import shutil
import sys
import unicodedata
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio.functional as taF
from tqdm import tqdm

log = logging.getLogger("chatterbox_dataset")


class TranscriptPoolExhaustedError(RuntimeError):
    pass


# ============================================================================
# CONFIGURATION
# ============================================================================
@dataclass
class Config:
    datasets_root: Path = Path("audio_deepfake_datasets")
    output_dir: Path = Path("chatterbox_synthetic_dataset")
    manifests_dir: Path = None
    metadata_dir: Path = None
    reference_cache_dir: Path = None
    real_cache_dir: Path = None

    no_val: bool = False
    transcript_seed: Optional[int] = None

    num_epochs: int = 20
    epoch_start: int = 1
    epoch_end: int = 0  # 0 => resolved to num_epochs in __post_init__

    real_per_epoch: int = 16000
    clone_per_epoch: int = 8000
    tts_per_epoch: int = 8000

    val_real_count: int = 4000
    val_clone_count: int = 2000
    val_tts_count: int = 2000

    target_sr: int = 16000
    min_duration_sec: float = 1.5
    max_duration_sec: float = 15.0
    min_reference_duration_sec: float = 10.0  # Chatterbox-Nano's documented zero-shot cloning minimum
    reference_max_duration_sec: float = 20.0
    max_generation_retries: int = 3

    val_speaker_fraction: float = 0.10
    random_seed: int = 1337

    transcript_language: str = "en"
    transcript_dataset: str = "fsicoli/common_voice_17_0"
    transcript_splits: tuple = ("validated",)  # real per-language TSV names: validated/unvalidated/invalidated/other
    transcript_min_chars: int = 8
    transcript_max_chars: int = 280
    transcript_safety_margin: float = 0.15
    transcript_scan_hard_cap: int = 5_000_000

    device: str = "auto"
    num_io_workers: int = 8

    def __post_init__(self):
        self.datasets_root = Path(self.datasets_root)
        self.output_dir = Path(self.output_dir)
        self.manifests_dir = self.output_dir / "manifests"
        self.metadata_dir = self.output_dir / "metadata"
        self.reference_cache_dir = self.output_dir / "_reference_cache"
        self.real_cache_dir = self.output_dir / "_real_cache"
        if self.epoch_end in (0, None):
            self.epoch_end = self.num_epochs
        if isinstance(self.transcript_splits, str):
            self.transcript_splits = tuple(s.strip() for s in self.transcript_splits.split(",") if s.strip())


MANIFEST_COLUMNS = [
    "path", "label", "speaker_id", "source_corpus", "transcript", "transcript_id",
    "synthetic_type", "generator", "duration_sec", "sample_rate", "epoch", "split",
]
USAGE_LOG_COLUMNS = [
    "transcript_id", "normalized_text", "original_text", "language", "source_dataset",
    "assigned_epoch", "assigned_split", "synthetic_type", "status",
]


# ============================================================================
# GENERIC UTILITIES
# ============================================================================
def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    return re.sub(r"\s+", " ", text).strip()


def stable_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def ensure_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_audio_mono(path) -> tuple:
    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return audio, sr
    except Exception:
        # Fallback to librosa (which uses audioread/ffmpeg) for corrupted FLACs 
        # that strict libsndfile rejects (e.g. some ASVspoof 2021 DF files).
        import librosa
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            audio, sr = librosa.load(str(path), sr=None, mono=True)
        return audio, sr


def resample_np(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio
    t = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
    t = taF.resample(t, orig_sr, target_sr)
    return t.numpy()


def write_flac_16bit(path: Path, audio: np.ndarray, sr: int) -> None:
    sf.write(str(path), audio, sr, format="FLAC", subtype="PCM_16")


def probe_audio(path) -> Optional[dict]:
    try:
        info = sf.info(str(path))
        frames = info.frames
        sr = info.samplerate
        return {
            "sample_rate": sr, "channels": info.channels, "frames": frames,
            "duration_sec": (frames / sr) if sr else 0.0,
            "format": info.format, "subtype": info.subtype,
        }
    except Exception:
        return None


def safe_link_or_copy(src: Path, dst: Path) -> None:
    if Path(dst).exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


# ============================================================================
# DEVICE SELECTION
# ============================================================================
def resolve_device(requested: Optional[str]) -> str:
    if requested:
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested --device cuda but torch.cuda.is_available() is False on this machine.")
        if requested == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("Requested --device mps but torch.backends.mps.is_available() is False on this machine.")
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    log.warning("No CUDA or MPS backend detected; falling back to CPU. Chatterbox-Nano generation will be considerably slower.")
    return "cpu"


# ============================================================================
# CHATTERBOX-NANO INTEGRATION
# ============================================================================
def load_chatterbox_nano(device: str):
    """Loads Chatterbox-Nano via ChatterboxTurboTTS(nano=True) -- verified against the
    resemble-ai/chatterbox source (src/chatterbox/tts_turbo.py) and chatterbox-tts>=0.1.7
    on PyPI. If the installed package's API has drifted from this, fail loudly here
    rather than silently generating garbage."""
    try:
        from chatterbox.tts_turbo import ChatterboxTurboTTS
        import librosa
        import numpy as np

        # Monkeypatch prepare_conditionals to fix the Mac/MPS float64 bug.
        # chatterbox internally uses librosa which returns float64, crashing PyTorch MPS.
        original_prepare = ChatterboxTurboTTS.prepare_conditionals
        def patched_prepare(self, wav_fpath, exaggeration=0.5, norm_loudness=True):
            original_load = librosa.load
            original_resample = librosa.resample
            def mock_load(*args, **kwargs):
                wav, sr = original_load(*args, **kwargs)
                return wav.astype(np.float32), sr
            def mock_resample(*args, **kwargs):
                return original_resample(*args, **kwargs).astype(np.float32)
                
            librosa.load = mock_load
            librosa.resample = mock_resample
            try:
                return original_prepare(self, wav_fpath, exaggeration=exaggeration, norm_loudness=norm_loudness)
            finally:
                librosa.load = original_load
                librosa.resample = original_resample

        ChatterboxTurboTTS.prepare_conditionals = patched_prepare

    except ImportError as e:
        raise RuntimeError(
            "Could not `from chatterbox.tts_turbo import ChatterboxTurboTTS`. This script targets the "
            "chatterbox-tts PyPI package (>=0.1.7), which exposes Chatterbox-Nano through "
            "ChatterboxTurboTTS.from_pretrained(device=..., nano=True). Install/upgrade with: "
            "`pip install -U chatterbox-tts` (or `uv add chatterbox-tts`). "
            f"Original ImportError: {e}"
        ) from e

    try:
        model = ChatterboxTurboTTS.from_pretrained(device=device, nano=True)
    except Exception as e:
        raise RuntimeError(
            f"Failed to load ChatterboxTurboTTS model: {e}"
        ) from e

    if not hasattr(model, "generate") or not hasattr(model, "sr"):
        raise RuntimeError(
            "Loaded Chatterbox model is missing an expected `generate` method or `sr` attribute; the "
            "installed chatterbox-tts API differs from what this script assumes. Inspect `dir(model)` and "
            "update load_chatterbox_nano()/run_chatterbox_generate() accordingly."
        )
    log.info(f"Loaded Chatterbox-Nano on device={device}, native sample rate={model.sr} Hz.")
    return model


def run_chatterbox_generate(model, text: str, audio_prompt_path: Optional[str] = None):
    kwargs = {}
    if audio_prompt_path:
        kwargs["audio_prompt_path"] = str(audio_prompt_path)
    
    # Suppress Chatterbox's internal verbose prints and tqdm bars
    import os
    from contextlib import redirect_stdout, redirect_stderr
    with open(os.devnull, "w") as devnull:
        with redirect_stdout(devnull), redirect_stderr(devnull):
            wav = model.generate(text, **kwargs)
            
    if hasattr(wav, "detach"):
        audio_np = wav.detach().to("cpu").float().squeeze().numpy()
        del wav
    else:
        audio_np = np.asarray(wav).squeeze()
        del wav
    return audio_np, int(model.sr)


# ============================================================================
# SOURCE CORPUS INDEXING
#
# Each indexer returns raw rows: path, raw_speaker_id, source_corpus, original_split.
# Only bona-fide/genuine audio is ever indexed here -- spoof/synthetic rows in these
# protocols are never touched. WaveFake is never indexed at all (it is 100% synthetic
# and must not enter the genuine reference-speaker pool).
# ============================================================================
def print_discovery_banner(cfg: Config) -> None:
    log.info(f"Dataset root: {cfg.datasets_root.resolve()}")
    expected = {
        "ASVspoof_5": cfg.datasets_root / "ASVspoof_5",
        "ASVspoof_2019_LA": cfg.datasets_root / "ASVspoof_2019_LA",
        "ASVspoof_2021_DF": cfg.datasets_root / "ASVspoof_2021_DF",
        "In_The_Wild": cfg.datasets_root / "In_The_Wild",
        "IndicVoices": cfg.datasets_root / "IndicVoices",
        "LibriSpeech": cfg.datasets_root / "LibriSpeech",
    }
    for name, path in expected.items():
        log.info(f"  [{'FOUND' if path.exists() else 'MISSING'}] {name} -> {path}")
    wavefake = cfg.datasets_root / "WaveFake"
    if wavefake.exists():
        log.info(f"  [PRESENT, EXCLUDED] WaveFake -> {wavefake} (100% synthetic; never used as a genuine reference source)")


# Raw-corpus indexers (index_asvspoof5, index_asvspoof2019_la, index_asvspoof2021_df,
# index_in_the_wild, index_librispeech, index_indicvoices) and normalize_speaker_id
# were moved to legacy_corpus_indexers.py -- unused here since build_source_index()
# below reads a pre-built minimal_audio_index.csv instead of scanning raw corpora.
# Uncomment if a future run needs to rebuild that index from raw corpora again:
# from legacy_corpus_indexers import (
#     index_asvspoof5, index_asvspoof2019_la, index_asvspoof2021_df,
#     index_in_the_wild, index_librispeech, index_indicvoices,
#     normalize_speaker_id, _LA_ID_RE, _LA_MERGE_CORPORA,
# )


def build_source_index(cfg: Config) -> pd.DataFrame:
    index_path = cfg.datasets_root / "minimal_audio_index.csv"
    if not index_path.exists():
        raise RuntimeError(f"Could not find {index_path}. Ensure --datasets-root points to the extracted folder.")

    df = pd.read_csv(index_path, keep_default_na=False)
    df["duration_sec"] = pd.to_numeric(df["duration_sec"])
    df["sample_rate"] = pd.to_numeric(df["sample_rate"])
    df["channels"] = pd.to_numeric(df["channels"])
    df["path"] = df["path"].apply(lambda p: str(cfg.datasets_root / p))

    log.info(f"Loaded minimal source index: {len(df)} files across {df['speaker_id'].nunique()} unique speakers.")
    return df

def split_speakers(index_df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Speaker-level train/val split, done independently within each namespace group
    (see normalize_speaker_id) so a small corpus can't vanish entirely from validation,
    and so the merged ASVspoof LA pool is split as one group rather than twice."""
    agg = index_df.groupby("speaker_id").agg(
        source_corpus=("source_corpus", "first"),
        n_recordings=("path", "count"),
        total_duration_sec=("duration_sec", "sum"),
    ).reset_index()
    agg["split_group"] = agg["speaker_id"].apply(lambda s: s.split(":", 1)[0])

    rng = random.Random(cfg.random_seed)
    split_map = {}
    for _, group in agg.groupby("split_group"):
        ids = group["speaker_id"].tolist()
        rng.shuffle(ids)
        n_val = 0 if len(ids) <= 1 else min(max(1, round(len(ids) * cfg.val_speaker_fraction)), len(ids) - 1)
        val_ids = set(ids[:n_val])
        for sid in ids:
            split_map[sid] = "val" if sid in val_ids else "train"

    agg["split"] = agg["speaker_id"].map(split_map)
    agg["reference_audio_path"] = ""
    agg["reference_duration_sec"] = 0.0
    agg["reference_status"] = "pending"
    n_train, n_val = (agg["split"] == "train").sum(), (agg["split"] == "val").sum()
    log.info(f"Speaker split: {len(agg)} unique speakers -> {n_train} train / {n_val} val (per-group fraction={cfg.val_speaker_fraction})")
    return agg


# ============================================================================
# REFERENCE CLIP BUILDER (for voice cloning)
# ============================================================================
def build_reference_clip(paths: list, target_sr: int, min_duration: float, max_duration: float):
    """Concatenates a speaker's own genuine recordings (longest first) until the
    Chatterbox-Nano zero-shot cloning minimum is met. Returns None if even all of a
    speaker's available audio can't reach min_duration."""
    chunks, total = [], 0.0
    for p in paths:
        try:
            audio, sr = read_audio_mono(p)
            audio = resample_np(audio, sr, target_sr)
        except Exception:
            continue
        chunks.append(audio)
        total += len(audio) / target_sr
        if total >= min_duration:
            break
    if total < min_duration or not chunks:
        return None
    audio = np.concatenate(chunks)
    max_samples = int(max_duration * target_sr)
    if len(audio) > max_samples:
        audio = audio[:max_samples]
    return audio, target_sr


def build_reference_clips(index_df: pd.DataFrame, speakers_df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    ensure_dir(cfg.reference_cache_dir)
    by_speaker = {sid: grp.sort_values("duration_sec", ascending=False) for sid, grp in index_df.groupby("speaker_id")}
    statuses, paths, durations = [], [], []
    for _, row in tqdm(speakers_df.iterrows(), total=len(speakers_df), desc="Building reference clips"):
        sid = row["speaker_id"]
        out_path = cfg.reference_cache_dir / f"{stable_hash(sid)}.flac"
        if out_path.exists():
            info = probe_audio(out_path)
            if info and info["duration_sec"] >= cfg.min_reference_duration_sec:
                statuses.append("ready"); paths.append(str(out_path)); durations.append(info["duration_sec"])
                continue
        candidates = by_speaker.get(sid)
        result = build_reference_clip(candidates["path"].tolist() if candidates is not None else [], cfg.target_sr, cfg.min_reference_duration_sec, cfg.reference_max_duration_sec)
        if result is None:
            statuses.append("insufficient_audio"); paths.append(""); durations.append(0.0)
            continue
        audio, sr = result
        write_flac_16bit(out_path, audio, sr)
        statuses.append("ready"); paths.append(str(out_path)); durations.append(len(audio) / sr)

    speakers_df = speakers_df.copy()
    speakers_df["reference_status"] = statuses
    speakers_df["reference_audio_path"] = paths
    speakers_df["reference_duration_sec"] = durations
    n_ready = (speakers_df["reference_status"] == "ready").sum()
    log.info(f"Reference clips ready for {n_ready}/{len(speakers_df)} speakers (>= {cfg.min_reference_duration_sec}s each).")
    return speakers_df


# ============================================================================
# TRANSCRIPT POOL (Hugging Face: fsicoli/common_voice_17_0, TEXT ONLY)
# ============================================================================
def load_transcript_pool(cfg: Config, required_total: int) -> pd.DataFrame:
    """Pulls TEXT ONLY from fsicoli/common_voice_17_0's per-language sentence lists
    (transcript/{lang}/{split}_sentences.tsv -- e.g. validated_sentences.tsv), never
    the audio tars.

    This deliberately does NOT use datasets.load_dataset(): verified empirically
    (2026-08-30, datasets==5.0.1) that this repo still ships a legacy
    common_voice_17_0.py loading script, current `datasets` refuses to execute any
    loading script at all ("Dataset scripts are no longer supported"), and no
    refs/convert/parquet mirror exists for this repo either (404). The
    transcript/*.tsv files are plain script-free text files the Hub serves directly
    (confirmed columns: sentence_id, sentence, sentence_domain, source, is_used,
    clips_count -- English 'validated_sentences.tsv' alone has ~1.68M rows), so
    huggingface_hub.hf_hub_download() + pandas is both simpler and more robust than
    fighting the dataset-script path, and it structurally cannot touch any audio."""
    from huggingface_hub import hf_hub_download

    target = int(required_total * (1 + cfg.transcript_safety_margin))
    log.info(f"Building transcript pool: need >= {required_total:,} unique transcripts, targeting {target:,} with safety margin.")

    seen = {}
    scanned = 0
    for split in cfg.transcript_splits:
        if len(seen) >= target:
            break
        remote_path = f"transcript/{cfg.transcript_language}/{split}_sentences.tsv"
        try:
            local_path = hf_hub_download(cfg.transcript_dataset, remote_path, repo_type="dataset")
        except Exception as e:
            log.warning(
                f"Could not fetch '{remote_path}' from {cfg.transcript_dataset}: {e}. "
                f"Check that '{cfg.transcript_language}' is a valid Common Voice locale code and that "
                f"'{split}' is one of validated/unvalidated/invalidated/other for this dataset."
            )
            continue
        log.info(f"Loaded {remote_path} -> {local_path}")

        try:
            df = pd.read_csv(local_path, sep="\t", usecols=["sentence"], dtype=str, keep_default_na=False)
        except Exception as e:
            log.warning(f"Could not parse {local_path} as a 'sentence'-column TSV (schema may have changed): {e}")
            continue

        for raw_text in df["sentence"]:
            scanned += 1
            if raw_text:
                norm = normalize_text(raw_text)
                if cfg.transcript_min_chars <= len(norm) <= cfg.transcript_max_chars:
                    tid = stable_hash(norm)
                    if tid not in seen:
                        seen[tid] = {
                            "transcript_id": tid, "normalized_text": norm, "original_text": raw_text.strip(),
                            "language": cfg.transcript_language, "source_dataset": f"{cfg.transcript_dataset}:{split}",
                        }
            if scanned % 200000 == 0:
                log.info(f"  scanned {scanned:,} rows, {len(seen):,} unique transcripts collected so far ...")
            if len(seen) >= target or scanned >= cfg.transcript_scan_hard_cap:
                break
        del df

    pool_df = pd.DataFrame(seen.values())
    log.info(f"Transcript pool built: {len(pool_df):,} unique transcripts from {scanned:,} scanned rows.")
    if len(pool_df) < required_total:
        raise RuntimeError(
            f"Not enough unique transcripts available: need {required_total:,}, only found {len(pool_df):,} unique "
            f"normalized sentences across splits {cfg.transcript_splits} of {cfg.transcript_dataset}/{cfg.transcript_language}. "
            "Reduce --epochs / --clone-per-epoch / --tts-per-epoch / --val-clone-count / --val-tts-count, "
            "add more splits via --transcript-splits (e.g. 'validated,unvalidated'), or choose a larger-resource --transcript-language."
        )
    ensure_dir(cfg.metadata_dir)
    pool_path = cfg.metadata_dir / "transcripts.csv"
    pool_df.to_csv(pool_path, index=False)
    log.info(f"Saved transcript pool -> {pool_path}")
    return pool_df


def scan_existing_transcript_ids(cfg: Config) -> set:
    """Pre-seeds already-consumed transcript ids from any manifests already on disk,
    so a resumed run never hands out a transcript that a prior (possibly interrupted)
    run already used."""
    ids = set()
    for f in list(cfg.manifests_dir.glob("epoch_*_manifest.csv")) + [cfg.manifests_dir / "validation_manifest.csv"]:
        if not f.exists():
            continue
        try:
            df = pd.read_csv(f, usecols=["transcript_id"])
            ids.update(df["transcript_id"].dropna().astype(str))
        except Exception as e:
            log.warning(f"Could not read {f} while pre-seeding used transcripts: {e}")
    ids.discard("")
    return ids


class TranscriptRegistry:
    """Hands out each transcript exactly once, ever. Usage is appended to
    transcript_usage.csv immediately (not buffered), so an interrupted run leaves a
    complete, accurate audit trail behind it."""

    def __init__(self, pool_df: pd.DataFrame, seed: int, usage_log_path: Path, exclude_ids: set):
        pool_df = pool_df[~pool_df["transcript_id"].isin(exclude_ids)]
        shuffled = pool_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        self._queue = deque(shuffled.to_dict("records"))
        log.info(f"TranscriptRegistry ready with {len(self._queue):,} unused transcripts ({len(exclude_ids):,} already consumed by a prior run were excluded).")
        write_header = not (usage_log_path.exists() and usage_log_path.stat().st_size > 0)
        self._fh = open(usage_log_path, "a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=USAGE_LOG_COLUMNS)
        if write_header:
            self._writer.writeheader()
            self._fh.flush()

    def remaining(self) -> int:
        return len(self._queue)

    def take_one(self) -> dict:
        if not self._queue:
            raise TranscriptPoolExhaustedError("Transcript pool is exhausted.")
        return self._queue.popleft()

    def log_usage(self, row: dict, epoch_label, split_name: str, synthetic_type: str, status: str) -> None:
        self._writer.writerow({
            "transcript_id": row["transcript_id"], "normalized_text": row["normalized_text"],
            "original_text": row["original_text"], "language": row["language"], "source_dataset": row["source_dataset"],
            "assigned_epoch": epoch_label, "assigned_split": split_name, "synthetic_type": synthetic_type, "status": status,
        })
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


class CyclicSampler:
    """Shuffles a pool once and hands it out in contiguous slices, wrapping around.
    This maximizes spread across epochs (no repeats until the whole pool has been used
    once) instead of independently re-shuffling per epoch, which could reuse the same
    file early again purely by chance."""

    def __init__(self, items: list, seed: int):
        if not items:
            raise RuntimeError("CyclicSampler initialized with an empty pool.")
        self._items = list(items)
        random.Random(seed).shuffle(self._items)
        self._pos = 0

    def take(self, n: int) -> list:
        L = len(self._items)
        out = [self._items[(self._pos + i) % L] for i in range(n)]
        self._pos += n
        return out


# ============================================================================
# MANIFEST WRITER (incremental / resumable)
# ============================================================================
class ManifestWriter:
    """Appends rows as they're produced instead of buffering-and-writing-once, so a
    crash mid-epoch leaves a valid partial manifest behind that the next run can top
    up rather than having to redo the whole epoch."""

    def __init__(self, path: Path, columns: list):
        self.path = path
        self.columns = columns
        have_existing = path.exists() and path.stat().st_size > 0
        self._existing_df = pd.read_csv(path) if have_existing else pd.DataFrame(columns=columns)
        self._fh = open(path, "a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=columns)
        if not have_existing:
            self._writer.writeheader()
            self._fh.flush()

    def counts(self) -> dict:
        if len(self._existing_df) == 0 or "synthetic_type" not in self._existing_df.columns:
            return {}
        return self._existing_df["synthetic_type"].value_counts().to_dict()

    def append(self, row: dict) -> None:
        self._writer.writerow({c: row.get(c, "") for c in self.columns})
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    def read_all(self) -> pd.DataFrame:
        self._fh.flush()
        return pd.read_csv(self.path) if self.path.exists() else pd.DataFrame(columns=self.columns)


def assert_balance(df: pd.DataFrame, expected: dict, label: str) -> None:
    counts = df["synthetic_type"].value_counts().to_dict() if len(df) else {}
    problems = [f"{k}: expected {v}, got {counts.get(k, 0)}" for k, v in expected.items() if counts.get(k, 0) != v]
    real_n, synth_n = counts.get("real", 0), counts.get("clone", 0) + counts.get("tts", 0)
    if real_n != synth_n and expected.get("real", 0) > 0:
        problems.append(f"class imbalance: real={real_n} vs synthetic={synth_n}")
    if problems:
        raise RuntimeError(f"{label}: balance assertion failed -> " + "; ".join(problems))
    log.info(f"{label}: balance OK -> {counts}")


# ============================================================================
# REAL-SAMPLE PROCESSING (no telephony/DSP -- mono + resample-if-needed + FLAC only)
# ============================================================================
def process_real_sample(raw_row: dict, dest_path: Path, cfg: Config, epoch_field, split_name: str) -> Optional[dict]:
    """Standardizes each distinct source file exactly once into _real_cache/, then
    hardlinks (falling back to a copy across filesystems) into the epoch/validation
    folder. This keeps a file reused across many epochs from consuming disk N times
    while still giving every epoch folder a fully self-contained set of files."""
    cache_dir = cfg.real_cache_dir / raw_row["source_corpus"]
    cache_path = cache_dir / f"{stable_hash(raw_row['path'])}.flac"
    if not cache_path.exists():
        try:
            audio, sr = read_audio_mono(raw_row["path"])
            audio = resample_np(audio, sr, cfg.target_sr)
            ensure_dir(cache_dir)
            
            # Write to a thread-specific temp file, then atomic rename
            import threading
            tmp_path = cache_path.with_name(f"{cache_path.name}.{threading.get_ident()}.tmp")
            write_flac_16bit(tmp_path, audio, cfg.target_sr)
            tmp_path.replace(cache_path)
            
        except Exception as e:
            log.warning(f"Failed to standardize real file {raw_row['path']}: {e}")
            # Ensure cleanup of tmp file on failure
            if 'tmp_path' in locals() and tmp_path.exists():
                tmp_path.unlink()
            return None
    ensure_dir(dest_path.parent)
    try:
        safe_link_or_copy(cache_path, dest_path)
    except Exception as e:
        log.warning(f"Failed to place real file at {dest_path}: {e}")
        return None
    info = probe_audio(dest_path)
    return {
        "path": str(dest_path), "label": 0, "speaker_id": raw_row["speaker_id"],
        "source_corpus": raw_row["source_corpus"], "transcript": "", "transcript_id": "",
        "synthetic_type": "real", "generator": "none",
        "duration_sec": round(info["duration_sec"], 3) if info else "",
        "sample_rate": cfg.target_sr, "epoch": epoch_field, "split": split_name,
    }


# ============================================================================
# SYNTHETIC GENERATION (single sequential Chatterbox instance -- no multi-process GPU)
# ============================================================================
def generate_one_sample(model, transcript_row: dict, kind: str, dest_path: Path, cfg: Config, ref_path=None, speaker_row=None) -> Optional[dict]:
    text = transcript_row["original_text"]
    prompt = ref_path if kind == "clone" else None
    try:
        with torch.inference_mode():
            audio, sr = run_chatterbox_generate(model, text, audio_prompt_path=prompt)
    except Exception as e:
        log.debug(f"Generation exception for transcript {transcript_row.get('transcript_id')} ({kind}): {e}")
        return None

    duration = (len(audio) / sr) if sr else 0.0
    if not (cfg.min_duration_sec <= duration <= cfg.max_duration_sec):
        log.debug(f"Rejected {kind} sample: duration {duration:.2f}s outside [{cfg.min_duration_sec}, {cfg.max_duration_sec}].")
        return None

    audio = resample_np(audio, sr, cfg.target_sr)
    ensure_dir(dest_path.parent)
    try:
        write_flac_16bit(dest_path, audio, cfg.target_sr)
    except Exception as e:
        log.warning(f"Failed writing {dest_path}: {e}")
        return None

    return {
        "path": str(dest_path), "label": 1,
        "speaker_id": speaker_row["speaker_id"] if speaker_row is not None else "",
        "source_corpus": speaker_row["source_corpus"] if speaker_row is not None else "",
        "transcript": text, "transcript_id": transcript_row["transcript_id"],
        "synthetic_type": kind, "generator": "chatterbox",
        "duration_sec": round(duration, 3), "sample_rate": cfg.target_sr,
        "epoch": "", "split": "",
    }


def _run_synthetic(kind: str, need: int, start_idx: int, epoch_dir: Path, label: str, split_name: str,
                    epoch_field, model, cfg: Config, registry: TranscriptRegistry, writer: ManifestWriter,
                    speaker_pool: Optional[pd.DataFrame]) -> None:
    """Sequential by design: Chatterbox holds one model instance on one device, so
    generation cannot be fanned out across a process pool the way CPU-bound real-file
    standardization is. Each failed/rejected attempt permanently consumes its
    transcript (logged as such) and immediately pulls a fresh one -- see
    TranscriptRegistry docstring for why this keeps uniqueness correct under retries
    and resumes."""
    produced, idx, attempts = 0, start_idx, 0
    max_attempts = need * (cfg.max_generation_retries + 1) + 50
    rng = np.random.default_rng(cfg.random_seed + start_idx)
    pbar = tqdm(total=need, desc=f"{label} {kind}")
    while produced < need and attempts < max_attempts:
        attempts += 1
        try:
            t_row = registry.take_one()
        except TranscriptPoolExhaustedError as e:
            pbar.close()
            raise RuntimeError(f"{label}/{kind}: transcript pool exhausted after producing {produced}/{need}.") from e

        speaker_row, ref_path = None, None
        if kind == "clone":
            speaker_row = speaker_pool.iloc[rng.integers(0, len(speaker_pool))]
            ref_path = speaker_row["reference_audio_path"]

        dest = epoch_dir / "1_spoof" / f"{kind}_{label}_{idx:06d}.flac"
        rec = generate_one_sample(model, t_row, kind, dest, cfg, ref_path=ref_path, speaker_row=speaker_row)

        if cfg.device == "mps":
            torch.mps.empty_cache()
        elif cfg.device == "cuda":
            torch.cuda.empty_cache()

        if attempts % 25 == 0:
            gc.collect()

        if rec is None:
            registry.log_usage(t_row, label, split_name, kind, status="rejected_or_failed")
            continue
        registry.log_usage(t_row, label, split_name, kind, status="success")
        rec["epoch"], rec["split"] = epoch_field, split_name
        writer.append(rec)
        produced += 1
        idx += 1
        pbar.update(1)
    pbar.close()
    if produced < need:
        raise RuntimeError(
            f"{label}: only produced {produced}/{need} '{kind}' samples after {attempts} attempts. "
            "Increase --max-generation-retries, loosen --min-duration-sec/--max-duration-sec, or inspect "
            "Chatterbox failures (run with --log-level DEBUG)."
        )


# ============================================================================
# EPOCH / VALIDATION ORCHESTRATION
# ============================================================================
def build_epoch(epoch_idx: int, cfg: Config, model, real_sampler: CyclicSampler,
                 clone_speaker_pool: pd.DataFrame, registry: TranscriptRegistry) -> None:
    label = f"epoch_{epoch_idx:02d}"
    log.info(f"=== Building {label} ===")
    epoch_dir = cfg.output_dir / label
    ensure_dir(epoch_dir / "0_real"); ensure_dir(epoch_dir / "1_spoof")
    writer = ManifestWriter(cfg.manifests_dir / f"{label}_manifest.csv", MANIFEST_COLUMNS)
    counts = writer.counts()

    need_real = cfg.real_per_epoch - counts.get("real", 0)
    need_clone = cfg.clone_per_epoch - counts.get("clone", 0)
    need_tts = cfg.tts_per_epoch - counts.get("tts", 0)

    if max(need_real, need_clone, need_tts) <= 0:
        log.info(f"{label} already complete. Skipping.")
        writer.close()
        return

    if need_real > 0:
        real_rows = real_sampler.take(need_real)
        start_idx = counts.get("real", 0)
        chunk_size = cfg.num_io_workers * 4
        with concurrent.futures.ThreadPoolExecutor(max_workers=cfg.num_io_workers) as ex:
            with tqdm(total=need_real, desc=f"{label} real") as pbar:
                for chunk_start in range(0, len(real_rows), chunk_size):
                    chunk = real_rows[chunk_start:chunk_start + chunk_size]
                    futs = [
                        ex.submit(process_real_sample, r, epoch_dir / "0_real" / f"real_{i:06d}.flac", cfg, epoch_idx, "train")
                        for i, r in enumerate(chunk, start=start_idx + chunk_start)
                    ]
                    for fut in concurrent.futures.as_completed(futs):
                        rec = fut.result()
                        if rec:
                            writer.append(rec)
                        pbar.update(1)

    if need_clone > 0:
        _run_synthetic("clone", need_clone, counts.get("clone", 0), epoch_dir, label, "train", epoch_idx, model, cfg, registry, writer, clone_speaker_pool)
    if need_tts > 0:
        _run_synthetic("tts", need_tts, counts.get("tts", 0), epoch_dir, label, "train", epoch_idx, model, cfg, registry, writer, None)

    final_df = writer.read_all()
    writer.close()
    assert_balance(final_df, {"real": cfg.real_per_epoch, "clone": cfg.clone_per_epoch, "tts": cfg.tts_per_epoch}, label)


def build_validation(cfg: Config, model, real_sampler: CyclicSampler, clone_speaker_pool: pd.DataFrame, registry: TranscriptRegistry) -> None:
    label = "validation"
    log.info("=== Building validation set ===")
    val_dir = cfg.output_dir / "validation"
    ensure_dir(val_dir / "0_real"); ensure_dir(val_dir / "1_spoof")
    writer = ManifestWriter(cfg.manifests_dir / "validation_manifest.csv", MANIFEST_COLUMNS)
    counts = writer.counts()

    need_real = cfg.val_real_count - counts.get("real", 0)
    need_clone = cfg.val_clone_count - counts.get("clone", 0)
    need_tts = cfg.val_tts_count - counts.get("tts", 0)

    if max(need_real, need_clone, need_tts) <= 0:
        log.info("validation already complete. Skipping.")
        writer.close()
        return

    if need_real > 0:
        real_rows = real_sampler.take(need_real)
        start_idx = counts.get("real", 0)
        chunk_size = cfg.num_io_workers * 4
        with concurrent.futures.ThreadPoolExecutor(max_workers=cfg.num_io_workers) as ex:
            with tqdm(total=need_real, desc="validation real") as pbar:
                for chunk_start in range(0, len(real_rows), chunk_size):
                    chunk = real_rows[chunk_start:chunk_start + chunk_size]
                    futs = [
                        ex.submit(process_real_sample, r, val_dir / "0_real" / f"real_{i:06d}.flac", cfg, "", "val")
                        for i, r in enumerate(chunk, start=start_idx + chunk_start)
                    ]
                    for fut in concurrent.futures.as_completed(futs):
                        rec = fut.result()
                        if rec:
                            writer.append(rec)
                        pbar.update(1)

    if need_clone > 0:
        _run_synthetic("clone", need_clone, counts.get("clone", 0), val_dir, label, "val", "", model, cfg, registry, writer, clone_speaker_pool)
    if need_tts > 0:
        _run_synthetic("tts", need_tts, counts.get("tts", 0), val_dir, label, "val", "", model, cfg, registry, writer, None)

    final_df = writer.read_all()
    writer.close()
    assert_balance(final_df, {"real": cfg.val_real_count, "clone": cfg.val_clone_count, "tts": cfg.val_tts_count}, label)


# ============================================================================
# SMOKE TEST
# ============================================================================
def _report_smoke(checklist: dict) -> bool:
    log.info("--- Smoke test checklist ---")
    ok = True
    for k, v in checklist.items():
        log.info(f"  [{'PASS' if v else 'FAIL'}] {k}")
        ok = ok and bool(v)
    log.info(f"=== SMOKE TEST {'PASSED' if ok else 'FAILED'} ===")
    return ok


def run_smoke_test(cfg: Config) -> bool:
    log.info("=== SMOKE TEST ===")
    checklist = {}
    smoke_cfg = replace(cfg, output_dir=cfg.output_dir / "_smoke_test")
    if smoke_cfg.output_dir.exists():
        shutil.rmtree(smoke_cfg.output_dir)
    ensure_dir(smoke_cfg.output_dir); ensure_dir(smoke_cfg.metadata_dir); ensure_dir(smoke_cfg.manifests_dir)

    print_discovery_banner(smoke_cfg)
    try:
        index_df = build_source_index(smoke_cfg)
        checklist["dataset_discovery"] = True
    except Exception as e:
        log.error(f"Dataset discovery failed: {e}")
        checklist["dataset_discovery"] = False
        return _report_smoke(checklist)

    speakers_df = split_speakers(index_df, smoke_cfg)
    train_speakers = speakers_df[speakers_df["split"] == "train"]
    sample_speakers = train_speakers.sort_values("n_recordings", ascending=False).head(3)
    ref_ready = build_reference_clips(index_df, sample_speakers, smoke_cfg)
    checklist["reference_audio_loading"] = bool((ref_ready["reference_status"] == "ready").any())

    try:
        pool = load_transcript_pool(smoke_cfg, required_total=6)
        checklist["transcript_loading"] = True
        checklist["transcript_uniqueness"] = bool(pool["transcript_id"].is_unique)
    except Exception as e:
        log.error(f"Transcript loading failed: {e}")
        checklist["transcript_loading"] = False
        checklist["transcript_uniqueness"] = False
        return _report_smoke(checklist)

    try:
        model = load_chatterbox_nano(smoke_cfg.device)
        checklist["model_loading"] = True
    except Exception as e:
        log.error(f"Chatterbox model loading failed: {e}")
        checklist["model_loading"] = False
        return _report_smoke(checklist)

    registry = TranscriptRegistry(pool, smoke_cfg.random_seed, smoke_cfg.metadata_dir / "transcript_usage.csv", exclude_ids=set())
    real_dir, synth_dir = ensure_dir(smoke_cfg.output_dir / "0_real"), ensure_dir(smoke_cfg.output_dir / "1_spoof")

    real_rows = index_df[index_df["speaker_id"].isin(train_speakers["speaker_id"])].sample(min(2, len(index_df)), random_state=smoke_cfg.random_seed).to_dict("records")
    real_records = [process_real_sample(r, real_dir / f"real_{i:02d}.flac", smoke_cfg, "smoke", "train") for i, r in enumerate(real_rows)]
    checklist["real_processing"] = len(real_records) > 0 and all(r is not None for r in real_records)

    ready_speakers = ref_ready[ref_ready["reference_status"] == "ready"]
    clone_records = []
    for i in range(2):
        if ready_speakers.empty:
            break
        speaker_row = ready_speakers.iloc[i % len(ready_speakers)]
        t = registry.take_one()
        rec = generate_one_sample(model, t, "clone", synth_dir / f"clone_{i:02d}.flac", smoke_cfg, ref_path=speaker_row["reference_audio_path"], speaker_row=speaker_row)
        registry.log_usage(t, "smoke", "train", "clone", "success" if rec else "rejected_or_failed")
        if rec:
            clone_records.append(rec)
    checklist["chatterbox_clone_inference"] = len(clone_records) > 0

    tts_records = []
    for i in range(2):
        t = registry.take_one()
        rec = generate_one_sample(model, t, "tts", synth_dir / f"tts_{i:02d}.flac", smoke_cfg, ref_path=None, speaker_row=None)
        registry.log_usage(t, "smoke", "train", "tts", "success" if rec else "rejected_or_failed")
        if rec:
            tts_records.append(rec)
    checklist["chatterbox_tts_inference"] = len(tts_records) > 0

    valid_records = [r for r in (real_records + clone_records + tts_records) if r]
    infos = [probe_audio(r["path"]) for r in valid_records]
    checklist["sample_rate_correct"] = bool(valid_records) and all(i and i["sample_rate"] == smoke_cfg.target_sr for i in infos)
    checklist["mono_channel_correct"] = bool(valid_records) and all(i and i["channels"] == 1 for i in infos)
    checklist["flac_format_correct"] = bool(valid_records) and all(i and i["format"] == "FLAC" and i["subtype"] == "PCM_16" for i in infos)

    for r in valid_records:
        r["epoch"], r["split"] = "", "train"
    manifest_path = smoke_cfg.manifests_dir / "smoke_manifest.csv"
    pd.DataFrame(valid_records, columns=MANIFEST_COLUMNS).to_csv(manifest_path, index=False)
    checklist["manifest_creation"] = manifest_path.exists() and len(valid_records) > 0

    registry.close()
    checklist["metadata_recording"] = (smoke_cfg.metadata_dir / "transcript_usage.csv").exists()

    return _report_smoke(checklist)


# ============================================================================
# OUTPUT / DATASET AUDIT
# ============================================================================
def run_audit(cfg: Config) -> bool:
    log.info("=== DATASET AUDIT ===")
    lines, ok = [], True

    epoch_manifests = sorted(cfg.manifests_dir.glob("epoch_*_manifest.csv"))
    val_manifest_path = cfg.manifests_dir / "validation_manifest.csv"

    train_frames = [pd.read_csv(mp, dtype=str, keep_default_na=False) for mp in epoch_manifests]
    train_df = pd.concat(train_frames, ignore_index=True) if train_frames else pd.DataFrame(columns=MANIFEST_COLUMNS)
    val_df = pd.read_csv(val_manifest_path, dtype=str, keep_default_na=False) if val_manifest_path.exists() else pd.DataFrame(columns=MANIFEST_COLUMNS)

    lines.append(f"Epochs found: {len(epoch_manifests)}")
    for mp, df in zip(epoch_manifests, train_frames):
        c = df["synthetic_type"].value_counts().to_dict()
        lines.append(f"  {mp.name}: total={len(df)} real={c.get('real',0)} clone={c.get('clone',0)} tts={c.get('tts',0)}")

    if not val_df.empty:
        c = val_df["synthetic_type"].value_counts().to_dict()
        lines.append(f"Validation: total={len(val_df)} real={c.get('real',0)} clone={c.get('clone',0)} tts={c.get('tts',0)}")
    else:
        if cfg.no_val:
            lines.append("Validation manifest missing or empty (skipped via --no-val).")
        else:
            lines.append("Validation manifest missing or empty.")
            ok = False

    combined = pd.concat([train_df, val_df], ignore_index=True) if len(train_df) or len(val_df) else pd.DataFrame(columns=MANIFEST_COLUMNS)
    synth_rows = combined[combined["synthetic_type"].isin(["clone", "tts"])] if len(combined) else combined
    if len(synth_rows):
        n_unique, n_total = synth_rows["transcript_id"].nunique(), len(synth_rows)
        reuse = n_total - n_unique
        lines.append(f"Unique transcripts used: {n_unique:,} across {n_total:,} synthetic samples (reuse count: {reuse})")
        if reuse > 0:
            ok = False
            lines.append("  CRITICAL: transcript reuse detected (expected 0 under strict uniqueness).")

    if len(train_df) and len(val_df):
        train_speakers = set(train_df.loc[train_df["speaker_id"].astype(str) != "", "speaker_id"])
        val_speakers = set(val_df.loc[val_df["speaker_id"].astype(str) != "", "speaker_id"])
        overlap = train_speakers & val_speakers
        lines.append(f"Unique speakers: train={len(train_speakers)} val={len(val_speakers)} overlap={len(overlap)}")
        if overlap:
            ok = False
            preview = sorted(overlap)[:10]
            lines.append(f"  CRITICAL: train/val speaker overlap detected: {preview}{'...' if len(overlap) > 10 else ''}")

        train_texts = set(train_df.loc[train_df["transcript_id"].astype(str) != "", "transcript_id"])
        val_texts = set(val_df.loc[val_df["transcript_id"].astype(str) != "", "transcript_id"])
        text_overlap = train_texts & val_texts
        lines.append(f"Transcript overlap train/val: {len(text_overlap)}")
        if text_overlap:
            ok = False
            lines.append("  CRITICAL: train/val transcript overlap detected.")
    else:
        lines.append("Skipping speaker/transcript overlap check (train or val manifest is empty).")

    missing = corrupt = sr_violation = ch_violation = fmt_violation = 0
    if len(combined):
        def _check(path):
            if not os.path.exists(path):
                return "missing"
            info = probe_audio(path)
            if info is None:
                return "corrupt"
            if info["sample_rate"] != cfg.target_sr:
                return "sr_violation"
            if info["channels"] != 1:
                return "ch_violation"
            if info["format"] != "FLAC" or info["subtype"] != "PCM_16":
                return "fmt_violation"
            return "ok"

        with concurrent.futures.ThreadPoolExecutor(max_workers=cfg.num_io_workers) as ex:
            results = list(tqdm(ex.map(_check, combined["path"]), total=len(combined), desc="Auditing files"))
        c = pd.Series(results).value_counts().to_dict()
        missing, corrupt = c.get("missing", 0), c.get("corrupt", 0)
        sr_violation, ch_violation, fmt_violation = c.get("sr_violation", 0), c.get("ch_violation", 0), c.get("fmt_violation", 0)

    lines += [
        f"Missing files: {missing}", f"Corrupt files: {corrupt}",
        f"Sample-rate violations: {sr_violation}", f"Channel violations: {ch_violation}",
        f"FLAC/PCM_16 format violations: {fmt_violation}",
    ]
    if missing or corrupt or sr_violation or ch_violation or fmt_violation:
        ok = False

    usage_log_path = cfg.metadata_dir / "transcript_usage.csv"
    if usage_log_path.exists():
        ulog = pd.read_csv(usage_log_path)
        non_success = (ulog["status"] != "success").sum() if "status" in ulog.columns else "unknown"
        lines.append(f"Transcript-usage log rows: {len(ulog)} (non-success: {non_success})")

    report_text = "\n".join(lines)
    log.info("\n" + report_text)
    ensure_dir(cfg.metadata_dir)
    (cfg.metadata_dir / "audit_report.txt").write_text(report_text)
    log.info(f"Audit report written to {cfg.metadata_dir / 'audit_report.txt'}")
    log.info(f"=== AUDIT {'PASSED' if ok else 'FAILED'} ===")
    return ok


# ============================================================================
# CLI / MAIN
# ============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate a Chatterbox-Nano based synthetic speech dataset for the voice-deepfake detector.")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke-test", action="store_true", help="Tiny end-to-end check (2 real, 2 clone, 2 tts), then exit.")
    mode.add_argument("--full", action="store_true", help="Run full generation (epochs + validation).")
    mode.add_argument("--discover-only", action="store_true", help="Only index datasets + split speakers + build reference clips, then print a summary. No HF/Chatterbox needed.")
    p.add_argument("--audit-only", action="store_true", help="Only audit an existing --output-dir.")

    p.add_argument("--no-val", action="store_true", help="Skip generating the validation set (useful for multi-process worker splits).")
    p.add_argument("--transcript-seed", type=int, default=None, help="Custom seed for transcript shuffling to prevent parallel worker collisions.")

    p.add_argument("--datasets-root", default="audio_deepfake_datasets")
    p.add_argument("--output-dir", default="chatterbox_synthetic_dataset")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--epoch-start", type=int, default=1)
    p.add_argument("--epoch-end", type=int, default=0, help="Inclusive; 0 = --epochs")
    p.add_argument("--real-per-epoch", type=int, default=16000)
    p.add_argument("--clone-per-epoch", type=int, default=8000)
    p.add_argument("--tts-per-epoch", type=int, default=8000)
    p.add_argument("--val-real-count", type=int, default=4000)
    p.add_argument("--val-clone-count", type=int, default=2000)
    p.add_argument("--val-tts-count", type=int, default=2000)
    p.add_argument("--target-sr", type=int, default=16000)
    p.add_argument("--min-duration-sec", type=float, default=1.5)
    p.add_argument("--max-duration-sec", type=float, default=15.0)
    p.add_argument("--min-reference-duration-sec", type=float, default=10.0)
    p.add_argument("--reference-max-duration-sec", type=float, default=20.0)
    p.add_argument("--max-generation-retries", type=int, default=3)
    p.add_argument("--val-speaker-fraction", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--transcript-language", default="en")
    p.add_argument("--transcript-dataset", default="fsicoli/common_voice_17_0")
    p.add_argument("--transcript-splits", default="validated")
    p.add_argument("--transcript-min-chars", type=int, default=8)
    p.add_argument("--transcript-max-chars", type=int, default=280)
    p.add_argument("--transcript-safety-margin", type=float, default=0.15)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--num-io-workers", type=int, default=8)
    p.add_argument("--log-level", default="INFO")
    return p


def config_from_args(args) -> Config:
    return Config(
        datasets_root=args.datasets_root, output_dir=args.output_dir,
        no_val=args.no_val, transcript_seed=args.transcript_seed,
        num_epochs=args.epochs, epoch_start=args.epoch_start, epoch_end=args.epoch_end,
        real_per_epoch=args.real_per_epoch, clone_per_epoch=args.clone_per_epoch, tts_per_epoch=args.tts_per_epoch,
        val_real_count=args.val_real_count, val_clone_count=args.val_clone_count, val_tts_count=args.val_tts_count,
        target_sr=args.target_sr, min_duration_sec=args.min_duration_sec, max_duration_sec=args.max_duration_sec,
        min_reference_duration_sec=args.min_reference_duration_sec, reference_max_duration_sec=args.reference_max_duration_sec,
        max_generation_retries=args.max_generation_retries, val_speaker_fraction=args.val_speaker_fraction,
        random_seed=args.seed, transcript_language=args.transcript_language, transcript_dataset=args.transcript_dataset,
        transcript_splits=args.transcript_splits, transcript_min_chars=args.transcript_min_chars, transcript_max_chars=args.transcript_max_chars,
        transcript_safety_margin=args.transcript_safety_margin, device=args.device, num_io_workers=args.num_io_workers,
    )


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="%(asctime)s [%(levelname)s] %(message)s")
    cfg = config_from_args(args)
    set_global_seed(cfg.random_seed)
    cfg.device = resolve_device(None if cfg.device == "auto" else cfg.device)
    log.info(f"Using device: {cfg.device}")

    ensure_dir(cfg.output_dir); ensure_dir(cfg.manifests_dir); ensure_dir(cfg.metadata_dir)

    if args.audit_only:
        sys.exit(0 if run_audit(cfg) else 1)

    if args.discover_only:
        print_discovery_banner(cfg)
        index_df = build_source_index(cfg)
        speakers_df = split_speakers(index_df, cfg)
        speakers_df.to_csv(cfg.metadata_dir / "speakers.csv", index=False)
        log.info(f"Speaker groups: {speakers_df.groupby('split_group')['split'].value_counts().to_dict()}")
        sys.exit(0)

    if args.smoke_test:
        sys.exit(0 if run_smoke_test(cfg) else 1)

    # --full
    print_discovery_banner(cfg)
    index_df = build_source_index(cfg)
    speakers_df = split_speakers(index_df, cfg)
    speakers_df = build_reference_clips(index_df, speakers_df, cfg)
    speakers_df.to_csv(cfg.metadata_dir / "speakers.csv", index=False)

    required_total = cfg.num_epochs * (cfg.clone_per_epoch + cfg.tts_per_epoch) + cfg.val_clone_count + cfg.val_tts_count
    pool_df = load_transcript_pool(cfg, required_total)
    already_used = scan_existing_transcript_ids(cfg)
    t_seed = cfg.transcript_seed if cfg.transcript_seed is not None else cfg.random_seed
    registry = TranscriptRegistry(pool_df, t_seed, cfg.metadata_dir / "transcript_usage.csv", exclude_ids=already_used)

    train_speakers = speakers_df[speakers_df["split"] == "train"]
    val_speakers = speakers_df[speakers_df["split"] == "val"]
    train_index = index_df[index_df["speaker_id"].isin(train_speakers["speaker_id"])]
    val_index = index_df[index_df["speaker_id"].isin(val_speakers["speaker_id"])]

    real_train_sampler = CyclicSampler(train_index.to_dict("records"), cfg.random_seed)
    real_val_sampler = CyclicSampler(val_index.to_dict("records"), cfg.random_seed + 1)

    clone_pool_train = train_speakers[train_speakers["reference_status"] == "ready"]
    clone_pool_val = val_speakers[val_speakers["reference_status"] == "ready"]
    if clone_pool_train.empty:
        raise RuntimeError("No training speakers have a usable >=min-reference-duration-sec reference clip; cannot generate clone samples.")
    if clone_pool_val.empty:
        raise RuntimeError("No validation speakers have a usable >=min-reference-duration-sec reference clip; cannot generate clone validation samples.")

    for epoch_idx in range(cfg.epoch_start, cfg.epoch_end + 1):
        model = load_chatterbox_nano(cfg.device)
        build_epoch(epoch_idx, cfg, model, real_train_sampler, clone_pool_train, registry)
        del model
        gc.collect()
        if cfg.device == "mps":
            torch.mps.empty_cache()
        elif cfg.device == "cuda":
            torch.cuda.empty_cache()

    if not cfg.no_val:
        model = load_chatterbox_nano(cfg.device)
        build_validation(cfg, model, real_val_sampler, clone_pool_val, registry)
        del model
        gc.collect()
        if cfg.device == "mps":
            torch.mps.empty_cache()
        elif cfg.device == "cuda":
            torch.cuda.empty_cache()
    else:
        log.info("Skipping validation generation (--no-val specified).")

    registry.close()
    sys.exit(0 if run_audit(cfg) else 1)


if __name__ == "__main__":
    main()
