"""Manifest audio loader and a no-replacement, attack-balanced epoch sampler."""
import math
import os
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio.functional as AF
from torch.utils.data import Dataset, Sampler

from config import CLIP_SAMPLES, SAMPLE_RATE, TRAIN_ATTACKS, TRAIN_EPOCH_SPOOF


@lru_cache(maxsize=32)
def _manifest_parent(manifest):
    return Path(manifest).resolve().parent


def resolve_path(value, manifest):
    path = Path(str(value))
    if path.is_absolute():
        return str(path)
    parent = _manifest_parent(str(manifest))
    # Kaggle's V8 export always uses audio/<file> beside manifests/. Avoid
    # two failed remote file stats and a Path.resolve() for every utterance.
    if parent.name == "manifests" and path.parts and path.parts[0] == "audio":
        return str(parent.parent / path)
    for candidate in (path, parent / path, parent.parent / path):
        if candidate.exists():
            return str(candidate.resolve())
    return str(parent.parent / path)


def tile_short(wave, target=CLIP_SAMPLES):
    if not wave.numel():
        raise ValueError("Empty audio")
    if len(wave) >= target:
        return wave[:target]
    fade = min(160, len(wave) // 2)
    if fade > 1:
        wave = wave.clone()
        t = torch.linspace(0, 1, fade, dtype=wave.dtype)
        wave[-fade:] = wave[-fade:] * (1 - t) + wave[:fade] * t
    return wave.repeat(math.ceil(target / len(wave)))[:target]


def read_window(path, train, window=0):
    """Read just one four-second region; never decode a whole long recording."""
    info = sf.info(path)
    if info.frames <= 0 or info.samplerate <= 0:
        raise ValueError(f"Empty or invalid audio: {path}")
    needed = round(CLIP_SAMPLES * info.samplerate / SAMPLE_RATE)
    if info.frames > needed:
        if train:
            start = random.randint(0, info.frames - needed)
        elif info.frames <= 2 * needed:
            start = (info.frames - needed) // 2
        else:
            start = min(window * needed, info.frames - needed)
    else:
        start = 0
    data, sr = sf.read(path, start=start, frames=needed, dtype="float32", always_2d=True)
    wave = torch.from_numpy(data.mean(axis=1).copy())
    if sr != SAMPLE_RATE:
        wave = AF.resample(wave, sr, SAMPLE_RATE)
    return tile_short(wave)


def augment(wave):
    """One mild channel perturbation per crop; identical policy for both labels."""
    mode = random.random()
    if mode < 0.55:
        return wave
    if mode < 0.75:
        rate = random.choice((8000, 11025, 12000))
        wave = AF.resample(AF.resample(wave, SAMPLE_RATE, rate), rate, SAMPLE_RATE)
        return tile_short(wave)
    if mode < 0.85:
        coded = AF.mu_law_encoding(wave.clamp(-1, 1), 256)
        return AF.mu_law_decoding(coded, 256).float()
    if mode < 0.95:
        signal_rms = wave.square().mean().sqrt()
        noise = torch.randn_like(wave)
        noise_rms = noise.square().mean().sqrt().clamp_min(1e-8)
        snr = random.uniform(18, 30)
        return (wave + noise * (signal_rms / noise_rms) * 10 ** (-snr / 20)).clamp(-1, 1)
    gain = 10 ** (random.uniform(-3, 3) / 20)
    return (wave * gain).clamp(-1, 1)


class AudioDataset(Dataset):
    def __init__(self, manifest, train=False, max_windows=4):
        self.manifest = str(manifest)
        self.df = pd.read_csv(manifest, keep_default_na=False)
        required = {"path", "label"}
        if train:
            required |= {"attack_id", "speaker_id", "partition"}
        if not required <= set(self.df):
            raise ValueError(f"Missing manifest columns: {required - set(self.df)}")
        numeric_labels = pd.to_numeric(self.df["label"], errors="coerce")
        if numeric_labels.isna().any() or not set(numeric_labels.unique()) <= {0, 1}:
            raise ValueError("Manifest labels must be 0 (real) or 1 (fake)")
        self.df["label"] = numeric_labels.astype(int)
        for column in ("attack_id", "speaker_id", "codec_id", "partition"):
            if column not in self.df:
                self.df[column] = "external" if column == "partition" else ""
        self.df["path"] = self.df["path"].map(lambda p: resolve_path(p, manifest))
        if "codec_variant" in self.df:
            self.df["codec_variant"] = self.df["codec_variant"].map(
                lambda p: resolve_path(p, manifest) if p else "")
        self.train = train
        self.items = []
        for row, item in self.df.iterrows():
            n = 1
            if not train:
                duration = float(item.get("duration_sec", 0) or 0)
                if duration > 8:
                    n = min(int(duration // 4), max_windows)
            self.items.extend((row, w) for w in range(n))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        row_idx, window = self.items[index]
        row = self.df.iloc[row_idx]
        path = row["path"]
        codec_selected = bool(self.train and row.get("codec_variant", "") and
                              random.random() < 0.5)
        if codec_selected:
            path = row["codec_variant"]
        try:
            wave = read_window(path, self.train, window)
        except Exception as exc:
            raise RuntimeError(f"Cannot read {path}") from exc
        if self.train and not codec_selected:
            wave = augment(wave)
        return wave, int(row["label"]), row_idx


class BalancedEpochSampler(Sampler):
    """Each epoch: 50% real, 50% spoof, equal spoof quota per attack.

    Within a class/attack, clips are traversed in shuffled cycles. A row is not
    revisited until its pool is exhausted, including across adjacent epochs.
    """
    def __init__(self, df, spoof_per_epoch=TRAIN_EPOCH_SPOOF, seed=1337):
        self.seed = seed
        self.epoch = 0
        self.spoof_per_epoch = spoof_per_epoch
        if spoof_per_epoch % len(TRAIN_ATTACKS):
            raise ValueError("spoof_per_epoch must be divisible by 8")
        self.real = np.flatnonzero(df["label"].to_numpy() == 0)
        self.attacks = {a: np.flatnonzero((df["label"].to_numpy() == 1) &
                                          (df["attack_id"].to_numpy() == a))
                        for a in TRAIN_ATTACKS}
        if not len(self.real) or any(not len(v) for v in self.attacks.values()):
            raise ValueError("Train manifest must contain real and all A01-A08 attacks")

    def __len__(self):
        return 2 * self.spoof_per_epoch

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _cycle(self, pool, n, stream):
        start = self.epoch * n
        out = []
        while len(out) < n:
            cycle = start // len(pool)
            pos = start % len(pool)
            rng = np.random.default_rng(self.seed + 100_003 * stream + cycle)
            shuffled = rng.permutation(pool)
            take = min(n - len(out), len(pool) - pos)
            out.extend(shuffled[pos:pos + take].tolist())
            start += take
        return out

    def __iter__(self):
        per_attack = self.spoof_per_epoch // len(TRAIN_ATTACKS)
        chosen = self._cycle(self.real, self.spoof_per_epoch, 1)
        for i, attack in enumerate(TRAIN_ATTACKS, 2):
            chosen.extend(self._cycle(self.attacks[attack], per_attack, i))
        np.random.default_rng(self.seed + self.epoch).shuffle(chosen)
        return iter(chosen)


def audit_partitions(train, dev, eval_df=None):
    frames = [("train", train), ("dev", dev)]
    if eval_df is not None:
        frames.append(("eval", eval_df))
    for name, df in frames:
        partitions = set(df["partition"].astype(str))
        if partitions != {name}:
            raise ValueError(f"{name} manifest contains partitions {partitions}")
    for i, (name_a, a) in enumerate(frames):
        for name_b, b in frames[i + 1:]:
            for field in ("path", "speaker_id"):
                overlap = set(a[field]) & set(b[field])
                if overlap:
                    raise ValueError(f"{name_a}/{name_b} {field} overlap: {len(overlap)}")
            def utt_ids(frame):
                return set(frame["path"].map(lambda p: Path(p).stem).str.replace(
                    r"^(train__|dev__|eval__)+", "", regex=True))
            if utt_ids(a) & utt_ids(b):
                raise ValueError(f"{name_a}/{name_b} utterance ID overlap")
            attacks_a = set(a.loc[a.label == 1, "attack_id"])
            attacks_b = set(b.loc[b.label == 1, "attack_id"])
            if attacks_a & attacks_b:
                raise ValueError(f"{name_a}/{name_b} attack overlap")
