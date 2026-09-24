"""Dataset, path resolution, attack-uniform sampler, and channel augmentation
for the V7 ASVspoof5 training candidate."""

import os
import random
import shutil
import subprocess

import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.functional as aF
import soundfile as sf
from torch.utils.data import Dataset, WeightedRandomSampler

from config import (
    SAMPLE_RATE, CLIP_SAMPLES, IGNORE_INDEX, TRAIN_ATTACKS, SAMPLER_REAL_SHARE,
    AUG_NOISE_P, AUG_NOISE_SNR_RANGE, AUG_GAIN_P, AUG_GAIN_DB_RANGE,
    AUG_CODEC_P, AUG_CODEC_FORMATS, AUG_MULAW_P, AUG_BANDLIMIT_P, AUG_BANDLIMIT_RATES,
)

# DA-head target index for each training attack; bona fide rows get IGNORE_INDEX.
ATTACK_TO_DA_IDX = {a: i for i, a in enumerate(TRAIN_ATTACKS)}


def _probe_ffmpeg() -> bool:
    """Is torchaudio's FFmpeg backend actually usable for codec round-trips?

    Checked once, at import. Kaggle images normally ship FFmpeg, so training there
    gets real MP3/Ogg encode-decode; a local machine without it silently would not,
    which is exactly the kind of difference that should be reported rather than
    assumed -- see CODEC_AUG_MODE, which train.py prints at startup.
    """
    try:
        from torchaudio.io import AudioEffector
        probe = torch.zeros(SAMPLE_RATE // 10, 1)
        AudioEffector(format="mp3").apply(probe, SAMPLE_RATE)
        return True
    except Exception:
        return False


HAS_AUDIOEFFECTOR = _probe_ffmpeg()
HAS_FFMPEG_CLI = shutil.which("ffmpeg") is not None
HAS_FFMPEG = HAS_AUDIOEFFECTOR or HAS_FFMPEG_CLI
CODEC_AUG_MODE = ("real-codec (ffmpeg CLI)" if HAS_FFMPEG_CLI else
                  "real-codec (torchaudio)" if HAS_AUDIOEFFECTOR else
                  "DSP approximation (no ffmpeg)")

# The evaluation conditions include Opus, MP3, AAC/M4A, AMR, Speex and a
# neural codec. These three widely available codecs cover only part of that
# space; the remaining conditions must still be measured separately.
CLI_CODECS = [
    ("mp3", "libmp3lame", "mp3", 64000, 16000),
    ("opus", "libopus", "ogg", 16000, 16000),
    ("aac", "aac", "matroska", 32000, 16000),
    ("opus8", "libopus", "ogg", 12000, 8000),
]


def resolve_path_column(paths, manifest_parent, base_dir=None):
    """Resolve every path in a manifest's `path` column to an on-disk path.
    Strategy is decided once from a small sample, then applied to the whole column
    so a large manifest never calls os.path.exists() per row."""
    sample = [p for p in paths.head(20) if p]

    if sample and all(os.path.isabs(p) for p in sample):
        return paths
    if base_dir is not None:
        return paths.map(lambda p: p if os.path.isabs(p) else os.path.join(base_dir, p))

    candidates = [
        lambda p: p,
        lambda p: os.path.join(manifest_parent, p),
        lambda p: os.path.join(os.path.dirname(manifest_parent), p),
    ]
    for fn in candidates:
        if sample and all(os.path.exists(fn(p)) for p in sample):
            return paths.map(lambda p: p if os.path.isabs(p) else fn(p))

    def _resolve_path(p):
        if os.path.isabs(p) or os.path.exists(p):
            return p
        for cand in (os.path.join(manifest_parent, p),
                     os.path.join(os.path.dirname(manifest_parent), p)):
            if os.path.exists(cand):
                return cand
        return p
    return paths.map(_resolve_path)


def build_sampler(df, epoch_size=None):
    """50% real / 50% spoof, with the spoof half spread UNIFORMLY over attack_id.

    Uniformity matters more in V6 than it would in a same-generator setting: the
    whole point is an embedding that does not privilege any one of A01-A08, and
    letting a single attack dominate the gradient works directly against the
    adversarial head that is trying to make them indistinguishable.
    """
    is_real = (df["label"] == 0).values
    n_real = int(is_real.sum())
    n_spoof = len(df) - n_real

    weights = np.zeros(len(df), dtype=np.float64)
    if n_real > 0:
        weights[is_real] = SAMPLER_REAL_SHARE / n_real

    if n_spoof > 0:
        spoof_df = df[~is_real]
        atk = spoof_df["attack_id"].astype(str)
        counts = atk.value_counts()
        n_attacks = len(counts)
        spoof_share = 1.0 - SAMPLER_REAL_SHARE
        weights[~is_real] = atk.map(lambda a: spoof_share / (n_attacks * counts[a])).values

    n = epoch_size or len(df)
    return WeightedRandomSampler(torch.from_numpy(weights), num_samples=n, replacement=True)


def _tile_to_length(wav, target_len, fade_ms=10.0, sr=SAMPLE_RATE):
    """Loop a short clip to target_len with a crossfaded seam, instead of zero-padding.
    Zero-padding leaves a bit-identical digital-silence run that a model can key on as
    a shortcut for clip length rather than learning synthesis artifacts."""
    n = wav.shape[0]
    if n <= 0:
        return torch.zeros(target_len, dtype=torch.float32)

    fade = min(int(sr * fade_ms / 1000.0), n // 2)
    if fade > 1:
        t = torch.linspace(0.0, 1.0, fade, dtype=wav.dtype)
        unit = wav.clone()
        unit[-fade:] = wav[-fade:] * (1.0 - t) + wav[:fade] * t
    else:
        unit = wav

    reps = -(-target_len // n)  # ceil division
    return unit.repeat(reps)[:target_len]


def _mulaw_roundtrip(wav):
    """8-bit mu-law companding -- approximates G.711-style telephony quantization."""
    enc = torchaudio.functional.mu_law_encoding(wav.clamp(-1.0, 1.0), 256)
    return torchaudio.functional.mu_law_decoding(enc, 256).to(torch.float32)


def _bandlimit(wav, low_rate, sr=SAMPLE_RATE):
    """Resample down and back up -- removes the top band the way a low-bitrate codec does."""
    down = aF.resample(wav, sr, low_rate)
    return aF.resample(down, low_rate, sr).to(torch.float32)


def _real_codec(wav, fmt, sr=SAMPLE_RATE):
    """True encode-decode round-trip through FFmpeg. Returns None if it fails, so the
    caller can fall back rather than crash a training run over an augmentation."""
    try:
        from torchaudio.io import AudioEffector
        out = AudioEffector(format=fmt).apply(wav.unsqueeze(1), sr)
        return out.squeeze(1).to(torch.float32)
    except Exception:
        return None


def _ffmpeg_cli_codec(wav, codec):
    """Encode/decode in memory using the FFmpeg executable, with a hard timeout."""
    name, encoder, fmt, bit_rate, codec_rate = codec
    try:
        signal = wav.detach().cpu().clamp(-1, 1).numpy().astype("<f4")
        encode = subprocess.run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", "pipe:0",
            "-ar", str(codec_rate), "-ac", "1", "-c:a", encoder,
            "-b:a", str(bit_rate), "-f", fmt, "pipe:1",
        ], input=signal.tobytes(), capture_output=True, timeout=10, check=True)
        decode = subprocess.run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-f", fmt, "-i", "pipe:0", "-ar", str(SAMPLE_RATE),
            "-ac", "1", "-f", "f32le", "pipe:1",
        ], input=encode.stdout, capture_output=True, timeout=10, check=True)
        out = np.frombuffer(decode.stdout, dtype="<f4").copy()
        return torch.from_numpy(out) if len(out) else None
    except (subprocess.SubprocessError, OSError, ValueError):
        return None


def apply_channel_augment(wav):
    """Channel/codec augmentation, applied during training only.

    ASVspoof5's train and dev partitions carry NO codec; eval applies eleven
    (C01-C11) to roughly three quarters of its rows. Without this the model would
    meet compression artifacts for the first time at test, and a drop there would
    be unreadable -- impossible to tell codec mismatch apart from failure to
    generalize across attacks, which is the thing V6 is actually trying to measure.

    Real codec round-trips are used when FFmpeg is available; otherwise the DSP
    approximations below stand in. They are approximations, not reproductions of
    C01-C11, and are labelled as such wherever the mode is reported.
    """
    if HAS_FFMPEG and random.random() < AUG_CODEC_P:
        out = (_ffmpeg_cli_codec(wav, random.choice(CLI_CODECS))
               if HAS_FFMPEG_CLI else _real_codec(wav, random.choice(AUG_CODEC_FORMATS)))
        if out is not None:
            wav = out[:CLIP_SAMPLES] if out.shape[0] >= CLIP_SAMPLES else _tile_to_length(out, CLIP_SAMPLES)
    elif not HAS_FFMPEG and random.random() < AUG_CODEC_P:
        wav = _bandlimit(wav, random.choice(AUG_BANDLIMIT_RATES))

    if random.random() < AUG_MULAW_P:
        wav = _mulaw_roundtrip(wav)
    if random.random() < AUG_BANDLIMIT_P:
        wav = _bandlimit(wav, random.choice(AUG_BANDLIMIT_RATES))

    if wav.shape[0] != CLIP_SAMPLES:
        wav = _tile_to_length(wav, CLIP_SAMPLES)
    return wav


class AudioDataset(Dataset):
    """Manifest-driven ASVspoof5 dataset. Returns
    (waveform, label, da_target, attack_idx_for_reporting, row_idx).

    `da_target` is the gradient-reversal head's target: the index of one of the 8
    TRAINING attacks, or IGNORE_INDEX for bona fide rows and for any attack the
    head was not built over (i.e. every dev/eval attack).
    """
    def __init__(self, manifest_csv, base_dir=None, train=True, augment=True,
                 multi_window=None, max_windows=4, fraction=1.0):
        super().__init__()
        if not os.path.exists(manifest_csv):
            raise FileNotFoundError(f"Manifest not found: {manifest_csv}")

        full_df = pd.read_csv(manifest_csv, keep_default_na=False)
        manifest_parent = os.path.dirname(os.path.abspath(manifest_csv))
        full_df["path"] = resolve_path_column(full_df["path"], manifest_parent, base_dir)

        if fraction >= 1.0:
            self.df = full_df.reset_index(drop=True)
        else:
            real_df = full_df[full_df["label"] == 0]
            fake_df = full_df[full_df["label"] == 1]
            n = max(int(min(len(real_df), len(fake_df)) * fraction), 1)
            self.df = pd.concat([
                real_df.sample(min(n, len(real_df)), random_state=42),
                fake_df.sample(min(n, len(fake_df)), random_state=42),
            ]).sample(frac=1.0, random_state=42).reset_index(drop=True)

        self.train = train
        self.augment = augment and train
        self.max_windows = max_windows
        self.multi_window = (not train) if multi_window is None else multi_window

        # Expand long clips into multiple deterministic windows for evaluation.
        self.items = []
        if self.multi_window and "duration_sec" in self.df.columns:
            durations = pd.to_numeric(self.df["duration_sec"], errors="coerce")
            clip_sec = CLIP_SAMPLES / SAMPLE_RATE
            for i, dur in enumerate(durations):
                n_win = 1
                if pd.notna(dur) and dur > 2 * clip_sec:
                    n_win = min(int(dur // clip_sec), self.max_windows)
                self.items.extend((i, w) for w in range(max(n_win, 1)))
        else:
            self.items = [(i, 0) for i in range(len(self.df))]

    def __len__(self):
        return len(self.items)

    @staticmethod
    def _standardize(data, sr, train, window=0):
        """-> float32 [64000] mono @ 16 kHz."""
        wav = torch.from_numpy(np.asarray(data, dtype=np.float32))
        if wav.dim() > 1:
            wav = wav.mean(dim=-1)
        if sr != SAMPLE_RATE:
            wav = aF.resample(wav, sr, SAMPLE_RATE)

        n = wav.shape[0]
        if n < CLIP_SAMPLES:
            return _tile_to_length(wav, CLIP_SAMPLES)
        if n == CLIP_SAMPLES:
            return wav

        if train:
            start = torch.randint(0, n - CLIP_SAMPLES + 1, (1,)).item()
        elif n <= 2 * CLIP_SAMPLES:
            start = (n - CLIP_SAMPLES) // 2
        else:
            start = min(window * CLIP_SAMPLES, n - CLIP_SAMPLES)
        return wav[start:start + CLIP_SAMPLES]

    def _augment_waveform(self, wav):
        if not self.augment:
            return wav

        if random.random() < AUG_NOISE_P:
            snr_db = random.uniform(*AUG_NOISE_SNR_RANGE)
            noise = torch.randn_like(wav)
            signal_power, noise_power = wav.norm(), noise.norm()
            if noise_power > 1e-8:
                wav = wav + noise * (signal_power / (noise_power * (10 ** (snr_db / 20))))

        if random.random() < AUG_GAIN_P:
            wav = wav * (10 ** (random.uniform(*AUG_GAIN_DB_RANGE) / 20))

        return apply_channel_augment(wav)

    def __getitem__(self, idx):
        row_idx, window = self.items[idx]
        row = self.df.iloc[row_idx]
        label = int(row["label"])
        attack_id = str(row.get("attack_id", ""))

        da_target = IGNORE_INDEX
        if label == 1:
            da_target = ATTACK_TO_DA_IDX.get(attack_id, IGNORE_INDEX)

        try:
            data, sr = sf.read(row["path"], dtype="float32", always_2d=False)
            wav = self._standardize(data, sr, self.train, window)
        except Exception as e:
            raise RuntimeError(f"Unreadable audio in manifest: {row['path']}") from e

        wav = self._augment_waveform(wav)
        if wav.shape[0] != CLIP_SAMPLES:
            wav = _tile_to_length(wav, CLIP_SAMPLES)

        return wav, label, da_target, row_idx

    def attack_ids(self):
        """Per-item attack_id, for the per-attack EER breakdown."""
        col = self.df["attack_id"].astype(str).to_numpy()
        return [col[i] for i, _ in self.items]

    def codec_ids(self):
        """Per-item codec_id, for the per-codec EER breakdown on eval."""
        if "codec_id" not in self.df.columns:
            return ["" for _ in self.items]
        col = self.df["codec_id"].astype(str).to_numpy()
        return [col[i] for i, _ in self.items]

    def n_train_attacks(self):
        """Number of DA-head classes actually present (0 when none, e.g. dev/eval)."""
        present = {a for a in self.df["attack_id"].astype(str) if a in ATTACK_TO_DA_IDX}
        return len(present)
