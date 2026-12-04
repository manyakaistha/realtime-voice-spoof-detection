"""V15 matched-arm trainer and checkpoint-panel evaluator."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import multiprocessing
import os
import random
import shutil
import subprocess
import threading
import time
from collections import Counter
from pathlib import Path
from typing import NamedTuple

os.environ["WANDB_MODE"] = "offline"

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Sampler

from src.v14.audio_ops import (
    GpuAugmentPipeline, IndexedAudioReader, WorstCaseFIRAttacker,
    crop_or_pad_wave, trim_and_jitter_silence,
)
from src.v14.calibrate_ensemble import blend_model_scores
from src.v14.config import CLIP_SAMPLES, SAMPLE_RATE, SUPPORTED_ARCHS, TRAIN_MULTI_DURATIONS_SEC, load_table
from src.v14.data_prep import discover_kaggle_roots
from src.v14.lora_fix import lora_delta_norm, verify_lora_gradients
from src.v14.losses import V14Criterion
from src.v14.metrics import min_dcf, per_attack, threshold_sweep_rows
from src.v14.models import build_detector, load_trainable_state, trainable_state
from src.v14.models.backbone_utils import ModelEMA, build_llrd_param_groups
from src.v14.tracking import (
    init_v14_wandb, log_end_of_run_diagnostics, log_epoch_metrics,
    log_gpu_memory_metrics, log_step_metrics,
)
from src.v14.train import (
    BalancedEpochSampler, V14EvalDataset, _discover_cache_files, _reroot_index_df,
    choose_device, score_eval_dataset, seed_all, setup_distributed, teardown_distributed,
)

try:
    from . import config
except ImportError:
    config = None

SCRATCH_ROOT = getattr(config, "V15_SCRATCH_ROOT", Path("<EXTERNAL_VOLUME> volume/v15"))
MIL_ALPHA = getattr(config, "OPERATIONAL_MIL_ALPHA", {
    "sls_aasist": 0.15, "nes2net_x": 0.15, "mhfa_disp": 0.0, "non_ssl_cqt_phase": 0.0,
})
CLASS_NAMES = ("bona_fide", "spoof")
VERIFIED_FAMILIES = {f"C{i:02}" for i in range(1, 11)}


class WarmupModelEMA(ModelEMA):
    """ModelEMA with update-step warmup so short pilots shed step-0 initialization quickly."""

    def __init__(self, model, decay=0.997):
        super().__init__(model, decay)
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model):
        self.num_updates += 1
        effective_decay = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for name, param in model.named_parameters():
            if name in self.shadow:
                src = param.detach().float().cpu()
                self.shadow[name].mul_(effective_decay).add_(src, alpha=1.0 - effective_decay)

    def state_dict(self):
        return {**super().state_dict(), "num_updates": self.num_updates}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.num_updates = int(state.get("num_updates", 0))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _save_checkpoint(path, payload):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _seed(*parts):
    key = json.dumps(parts, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") & (2**63 - 1)


@contextlib.contextmanager
def _isolated_rng(seed, device=torch.device("cpu")):
    """Scope the global RNGs used by the unmodified V14 augmentation primitives."""
    python_state = random.getstate()
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    mps_state = torch.mps.get_rng_state() if device.type == "mps" else None
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            if cuda_devices:
                with torch.cuda.device(cuda_devices[0]):
                    torch.cuda.manual_seed(seed)
            if mps_state is not None:
                torch.mps.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        if mps_state is not None:
            torch.mps.set_rng_state(mps_state)


def _canonical_label(label):
    """Return a binary label as ``int`` or raise ``ValueError``."""
    try:
        if pd.isna(label) or isinstance(label, (bool, np.bool_)):
            raise ValueError
        value = int(label)
        if value != label:
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError(f"Label must be 0 or 1, got {label!r}") from None
    if value not in (0, 1):
        raise ValueError(f"Label must be 0 or 1, got {label!r}")
    return value


def _canonical_attack_id(label, attack_id):
    """Normalize the bona fide attack token so V14 (``""``) and V15 (``"bonafide"``) tables join.

    Bona fide rows canonicalize to ``""``; spoof rows keep their exact stripped attack ID.
    """
    label = _canonical_label(label)
    missing = attack_id is None or (not isinstance(attack_id, str) and pd.isna(attack_id))
    token = "" if missing else str(attack_id).strip()
    folded = token.casefold()
    if label == 0:
        if folded in ("", "-", "bonafide"):
            return ""
        raise ValueError(f"Bona fide row carries spoof attack ID {token!r}")
    if folded in ("", "-", "bonafide"):
        raise ValueError(f"Spoof row requires a spoof attack ID, got {attack_id!r}")
    return token


def _canonical_identity(frame, name):
    """Validate binary labels and canonicalize ``attack_id`` for every row of ``frame``."""
    frame = frame.copy()
    labels = [_canonical_label(value) for value in frame["label"]]
    try:
        attacks = [_canonical_attack_id(label, value) for label, value in zip(labels, frame["attack_id"])]
    except ValueError as exc:
        raise ValueError(f"{name} table: {exc}") from exc
    frame["label"] = pd.Series(labels, index=frame.index, dtype="int64")
    frame["attack_id"] = pd.Series(attacks, index=frame.index, dtype=object)
    return frame


def select_train_roots(frame, *, fraction=1.0, seed=2026, excluded=()):
    """Apply exclusions first, then hash-rank roots independently in each stratum."""
    if not 0 < fraction <= 1:
        raise ValueError("--pilot-subset-frac must be in (0, 1]")
    frame = frame.copy()
    required = ["utt_id", "label", "attack_id", "speaker_id"]
    if frame[["utt_id", "label", "speaker_id"]].isna().any().any():
        raise ValueError("Train roots must have an utterance, class and speaker ID")
    frame["attack_id"] = frame["attack_id"].fillna("").astype(str)
    frame["utt_id"] = frame["utt_id"].astype(str)
    frame = frame.loc[~frame["utt_id"].isin(excluded)]
    if frame["utt_id"].duplicated().any() or not frame["label"].isin((0, 1)).all():
        raise ValueError("Train root IDs must be unique and labels must be binary")
    if fraction < 1:
        frame = frame.assign(_hash=[_seed(seed, "subset", *row) for row in frame[required].itertuples(index=False, name=None)])
        frame = frame.sort_values(["_hash", "utt_id"])
        group = frame.groupby(["label", "attack_id", "speaker_id"], sort=False)
        cutoff = np.maximum(1, np.rint(group["utt_id"].transform("size") * fraction)).astype(int)
        frame = frame.loc[group.cumcount() < cutoff].drop(columns="_hash")
    return frame.sort_values("utt_id").reset_index(drop=True)


class EpochSlot(NamedTuple):
    slot_idx: int
    row_idx: int
    target_samples: int
    crop_seed: int
    jitter_seed: int
    planned_use_cached: int
    gpu_aug_seed: int
    gpu_aug_on_cached_roll: float
    need_gpu_aug: bool


def build_epoch_schedule(frame, *, epoch, spoof_per_epoch, batch_size, schedule_seed=2026,
                         p_cached_codec=0.55, p_gpu_on_cached=0.40, multi_dur=False):
    """Build global slots before either arm makes codec lookup decisions."""
    sampler = BalancedEpochSampler(frame, spoof_per_epoch=spoof_per_epoch, seed=schedule_seed)
    sampler.set_epoch(epoch - 1)
    duration_rng = random.Random(_seed(schedule_seed, epoch, "duration"))
    durations = TRAIN_MULTI_DURATIONS_SEC if multi_dur else (4.0,)
    slots = []
    for slot_idx, row_idx in enumerate(sampler):
        batch_idx = slot_idx // batch_size
        if slot_idx % batch_size == 0:
            duration = duration_rng.choices(durations, weights=(0.25, 0.50, 0.25))[0] if multi_dur else durations[0]
        key = (schedule_seed, epoch, slot_idx)
        planned = int(random.Random(_seed(*key, "cache")).random() < p_cached_codec)
        roll = random.Random(_seed(*key, "gpu_mask")).random()
        slots.append(EpochSlot(
            slot_idx, int(row_idx), round(duration * SAMPLE_RATE), _seed(*key, "crop"),
            _seed(*key, "jitter"), planned, _seed(schedule_seed, epoch, batch_idx, "gpu_aug"),
            roll, not planned or roll < p_gpu_on_cached,
        ))
    return slots


class ScheduledBatchSampler(Sampler):
    """Shard each global batch across ranks, including the common partial batch."""

    def __init__(self, schedule, batch_size, *, rank=0, world_size=1, max_steps=None):
        if batch_size < world_size or batch_size % world_size or len(schedule) % world_size:
            raise ValueError("Global batch size and scheduled row count must be divisible by world size")
        self.schedule = schedule
        self.batch_size = batch_size
        self.rank = rank
        self.world_size = world_size
        self.max_steps = max_steps

    def __len__(self):
        batches = math.ceil(len(self.schedule) / self.batch_size)
        return min(batches, self.max_steps) if self.max_steps is not None else batches

    def __iter__(self):
        for batch_idx in range(len(self)):
            start = batch_idx * self.batch_size
            yield self.schedule[start + self.rank : start + self.batch_size : self.world_size]


def _family(row):
    value = row.get("codec_family") or row.get("codec_name") or row.get("codec") or row.get("condition")
    if row.get("source_type") == "encodec_aug" or str(value).lower().startswith("encodec"):
        return "encodec"
    if row.get("codec_family"):
        return str(value)
    encoder = str(row.get("actual_encoder") or row.get("codec_encoder") or "").lower()
    return {"aac": "aac", "libfdk_aac": "aac", "libopus": "opus", "libmp3lame": "mp3",
            "libspeex": "speex", "speexenc": "speex", "libopencore_amrnb": "amr_nb",
            "libvo_amrwbenc": "amr_wb"}.get(encoder, str(value or "legacy"))


class V15TrainDataset(Dataset):
    """Load scheduled originals and optional cached views without substituting failed reads."""

    def __init__(self, frame, codec_lookup=None, *, arm_policy="legacy_control", paired_pcl=False,
                 jitter_silence=True, short_policy="xfa", encodec_boost=2):
        self.rows = frame.astype(object).where(frame.notna(), None).to_dict("records")
        self.arm_policy = arm_policy
        self.paired_pcl = paired_pcl
        self.jitter_silence = jitter_silence
        self.short_policy = short_policy
        self.errors = multiprocessing.Array("q", len(CLASS_NAMES))
        self.variants = {}
        for uid, variants in (codec_lookup or {}).items():
            if arm_policy == "legacy_control":
                self.variants[uid] = tuple(
                    row for row in variants
                    for _ in range(encodec_boost if _family(row).lower() == "encodec" else 1)
                )
                continue
            families = {}
            for row in variants:
                family = str(row.get("codec_family") or "").upper()
                proxy = str(row.get("is_proxy", False)).lower() in {"1", "true", "yes"}
                if proxy or family not in VERIFIED_FAMILIES:
                    continue
                q = row.get("codec_q")
                if q is None or str(q).strip() == "":
                    raise ValueError(f"Missing verified codec quality for {uid} / {family}")
                if family == "C07" and (row.get("mp3_q") is not None or row.get("encodec_q") is not None):
                    pair = (row.get("mp3_q"), row.get("encodec_q"))
                    matrix = getattr(config, "C07_MATRIX", {})
                    if any(value not in range(1, 6) for value in pair) or (matrix and matrix[pair] != q):
                        raise ValueError(f"Invalid C07 quality pair {pair} for {uid} / {q}")
                    q = pair
                families.setdefault(family, {}).setdefault(str(q), []).append(row)
            self.variants[uid] = families

    def __len__(self):
        return len(self.rows)

    @property
    def io_error_count(self):
        return sum(self.errors[:])

    def _variant(self, uid, slot):
        choices = self.variants.get(uid)
        if not choices:
            return None
        rng = random.Random(_seed(slot.crop_seed, "variant"))
        if self.arm_policy == "legacy_control":
            return rng.choice(choices)
        family = rng.choice(sorted(choices))
        qualities = choices[family]
        return rng.choice(qualities[rng.choice(sorted(qualities))])

    def _read(self, row, slot, label, uid, view):
        try:
            storage = {
                "path": row.get("path"), "shard_path": row.get("shard_path"),
                "byte_offset": int(row.get("byte_offset") or 0),
                "byte_length": int(row.get("byte_length") or 0),
            }
            crop_rng = random.Random(slot.crop_seed)
            if self.jitter_silence:
                wave = IndexedAudioReader.read_full(**storage)
                if not wave.numel() or not torch.isfinite(wave).all():
                    raise ValueError("Empty or non-finite PCM")
                with _isolated_rng(slot.jitter_seed):
                    wave = trim_and_jitter_silence(wave, rng=random.Random(slot.jitter_seed))
                wave, mask = crop_or_pad_wave(
                    wave, slot.target_samples, train=True, short_policy=self.short_policy, rng=crop_rng,
                )
            else:
                wave, mask = IndexedAudioReader.read_window(
                    **storage, num_frames=int(row.get("num_frames") or 0),
                    samplerate=int(row.get("sample_rate") or SAMPLE_RATE),
                    clip_samples=slot.target_samples, train=True, short_policy=self.short_policy, rng=crop_rng,
                )
            if not mask.any() or not torch.isfinite(wave).all():
                raise ValueError("Empty or non-finite audio window")
            return wave, mask
        except Exception as exc:
            with self.errors.get_lock():
                self.errors[label] += 1
            raise RuntimeError(f"{view} read failed for {uid} (row {slot.row_idx}): {exc}") from exc

    def __getitem__(self, slot):
        if isinstance(slot, int):
            slot = EpochSlot(slot, slot, CLIP_SAMPLES, 0, 0, 0, 0, 0.0, True)
        row = self.rows[slot.row_idx]
        uid, label = row["utt_id"], int(row["label"])
        clean_w, clean_m = self._read(row, slot, label, uid, "Primary")
        variant = self._variant(uid, slot) if slot.planned_use_cached else None
        if slot.planned_use_cached and variant is None and self.arm_policy == "v15_treatment":
            raise RuntimeError(f"No verified treatment codec available for planned cached row {uid}")
        if variant is not None:
            aug_w, aug_m = self._read(variant, slot, label, uid, "Cached")
        else:
            aug_w, aug_m = clean_w, clean_m
        codec = {
            "codec_family": _family(variant) if variant else "",
            **{key: str((variant or {}).get(key) or "") for key in ("codec_q", "mp3_q", "encodec_q", "codec_name")},
            "actual_encoder": str((variant or {}).get("actual_encoder") or (variant or {}).get("codec_encoder") or ""),
        }
        return clean_w, clean_m, aug_w, aug_m, int(variant is not None), label, codec


def _portable_table(table, audio_root=None):
    path = Path(table)
    frame = _reroot_index_df(load_table(path), audio_root, path.parent)
    if "path" in frame.columns and audio_root is None:
        frame["path"] = frame["path"].map(
            lambda value: str(path.parent / str(value)) if pd.notna(value) and value else ""
        )
    if "shard_path" in frame.columns:
        resolved = {}
        for value in frame["shard_path"].dropna().unique():
            resolved[value] = value
            if not value:
                continue
            nested = Path(value)
            # Kaggle Datasets flatten uploads and may only accept opaque shards as ``.tar.bin``.
            for candidate in (nested, path.parent / nested.name, path.parent / f"{nested.name}.bin",
                              path.parent / f"{nested.name}.shard"):
                if candidate.is_file():
                    resolved[value] = str(candidate)
                    break
        frame["shard_path"] = frame["shard_path"].map(resolved)
    return frame


def _discover_named(root, names, required=False):
    candidates = []
    for directory, subdirs, files in os.walk(root):
        subdirs[:] = [name for name in subdirs if name not in {"audio", "shards", "__pycache__"}]
        candidates.extend(Path(directory) / name for name in set(names).intersection(files))
    candidates.sort()
    if not candidates and required:
        raise FileNotFoundError(f"Could not discover {names} under {root}")
    if len(candidates) > 1:
        raise ValueError(f"Ambiguous input for {names}: {candidates}")
    return candidates[0] if candidates else None


_RESOLVE_SKIP_DIRS = frozenset({"audio", "shards", "__pycache__", "wandb"})


def _is_subsequence(needles, haystack):
    iterator = iter(haystack)
    return all(any(item == needle for item in iterator) for needle in needles)


def _resolve_input_file(raw_path, input_root):
    """Resolve a CLI file argument that may point at another machine's layout under ``input_root``.

    An existing file wins. Otherwise ``input_root`` is searched by filename; a path hint such as
    ``arm-a/best_model.pt`` must match the candidate's directories in order, tolerating intermediate
    folders (``arm-a/production/best_model.pt``). Ambiguous matches fail closed.
    """
    path = Path(raw_path)
    try:
        if path.is_file():
            return path.resolve()
    except OSError:
        pass
    root = Path(input_root).resolve() if input_root else None
    if root is None or not root.is_dir():
        raise FileNotFoundError(f"Input file not found: {raw_path} (input root {input_root!r} is not a directory)")
    hint = [part for part in path.parts if part not in ("/", ".", "..", "")]
    if not hint or not path.name:
        raise FileNotFoundError(f"Input file not found: {raw_path}")
    candidates = []
    for directory, subdirs, files in os.walk(root):
        subdirs[:] = sorted(name for name in subdirs if name not in _RESOLVE_SKIP_DIRS)
        if path.name in files:
            candidate = Path(directory) / path.name
            if candidate.is_file():
                candidates.append(candidate)
    if len(hint) > 1:
        clean = "/".join(hint)
        exact = [cand for cand in candidates if cand.as_posix().endswith("/" + clean)]
        matches = exact or [cand for cand in candidates if _is_subsequence(hint[:-1], cand.parts[:-1])]
    else:
        matches = candidates
    if not matches:
        raise FileNotFoundError(f"Input file not found: {raw_path} (searched {root})")
    if len(matches) > 1:
        raise ValueError(f"Ambiguous input file {raw_path!r} under {root}: {sorted(map(str, matches))}")
    return matches[0].resolve()


resolve_input_file = _resolve_input_file


def _resolve_optional(value, input_root):
    if value is None or str(value).strip().lower() in ("", "none"):
        return None
    return str(_resolve_input_file(value, input_root))


def _resolve_args(args):
    """Resolve every file-valued train argument in place; unset (``None``) flags keep discovery fallbacks."""
    root = getattr(args, "input_root", None)
    for name in ("train_table", "train_root_pool_table", "dev_table", "dev_channels_table", "dev_split_json",
                 "rir_bank", "musan_bank", "resume_from"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(args, name, _resolve_optional(value, root))
    tables = getattr(args, "train_codec_table", None)
    if tables:
        args.train_codec_table = [str(_resolve_input_file(value, root)) for value in tables]
    return args


def _read_id_list(values):
    if not values:
        return set()
    result = set()
    for value in values:
        path = Path(value)
        try:
            is_file = path.is_file()
        except OSError:
            is_file = False
        if is_file and path.suffix in {".csv", ".parquet"}:
            frame = load_table(path)
            column = next((name for name in ("utt_id", "speaker_id", "root_id") if name in frame), None)
            if column is None:
                raise ValueError(f"ID list {path} requires an utt_id, speaker_id or root_id column")
            result.update(frame[column].dropna().astype(str))
            continue
        raw = path.read_text() if is_file else value
        if raw.lstrip().startswith(("[", "{")):
            entries = json.loads(raw)
            if isinstance(entries, dict):
                entries = next((entries[key] for key in ("sources", "utt_ids", "speaker_ids", "root_ids")
                                if key in entries), None)
            if not isinstance(entries, list):
                raise ValueError(f"Expected a list of IDs in {value}")
            for entry in entries:
                if isinstance(entry, dict):
                    entry = next((entry[key] for key in ("utt_id", "speaker_id", "root_id") if key in entry), None)
                if not isinstance(entry, (str, int)) or not str(entry).strip():
                    raise ValueError(f"Invalid ID entry in {value}: {entry!r}")
                result.add(str(entry))
        else:
            result.update(raw.replace(",", " ").split())
    return result


def _panel_speakers(args):
    explicit = _read_id_list(args.dev_ckpt_speakers)
    split_path = _resolve_optional(args.dev_split_json, args.input_root)
    if not split_path:
        split_path = _discover_named(args.input_root, ("dev_split.json", "v15_dev_split.json"))
    if not split_path:
        if explicit:
            return explicit, set(), None
        raise ValueError("A frozen --dev-ckpt-speakers or --dev-split-json is required")
    split = json.loads(Path(split_path).read_text())
    panel = next((split[k] for k in ("dev_ckpt_panel_speakers", "ckpt_speakers", "checkpoint_speakers", "dev_ckpt_speakers",
                                    "checkpoint_panel_speakers", "ckpt_panel_speakers", "checkpoint") if k in split), [])
    calibration = next((split[k] for k in ("calibration_speakers", "calib_speakers", "dev_calib_speakers",
                                          "calibration") if k in split), [])
    if isinstance(panel, dict):
        panel = panel["speakers"]
    if isinstance(calibration, dict):
        calibration = calibration["speakers"]
    if not calibration and "dev_cal_folds" in split:
        calibration = [speaker for fold in split["dev_cal_folds"].values() for speaker in fold["speaker_ids"]]
    panel, calibration = set(map(str, panel)), set(map(str, calibration))
    if not panel or panel & calibration or (explicit and explicit != panel):
        raise ValueError("Checkpoint and calibration speaker lists must be explicit, disjoint and consistent")
    root_ids = split.get("dev_ckpt_partition_utterance_ids")
    return panel, calibration, None if root_ids is None else set(map(str, root_ids))


def _load_inputs(args):
    _resolve_args(args)
    caches = _discover_cache_files(args.input_root)
    train_path = args.train_table or caches.get("full_train_index.parquet")
    verified_dev = args.dev_table or _discover_named(args.input_root, ("dev_clean_index.parquet",))
    dev_path = verified_dev or caches.get("dev_10k_index.parquet")
    if not train_path or not dev_path:
        raise FileNotFoundError("Train and clean dev indices are required")
    roots = discover_kaggle_roots(args.input_root) if not (args.train_table and verified_dev) else {}
    raw_train = _canonical_identity(
        _portable_table(train_path, roots.get("train_audio") if not args.train_table else None), "Train",
    )
    train_speakers = set(raw_train["speaker_id"].astype(str))
    excluded = _read_id_list((args.exclude_utt_ids or []) + (args.corrupt_root_list or []))
    if args.train_root_pool_table:
        if args.pilot_subset_frac < 1.0 and not getattr(args, "allow_nested_subset", False):
            manifest_path = Path(args.train_root_pool_table).parent / "complete.json"
            if manifest_path.is_file():
                bank_frac = json.loads(manifest_path.read_text()).get("splits", {}).get("train", {}).get("train_subset_frac")
                if bank_frac is not None and float(bank_frac) < 1.0:
                    raise ValueError(
                        f"--pilot-subset-frac {args.pilot_subset_frac} < 1.0 on top of an already-subsampled codec bank "
                        f"(train_subset_frac={bank_frac}) would double-shrink the source pool; pass "
                        "--pilot-subset-frac 1.0 or --allow-nested-subset"
                    )
        eligible = load_table(args.train_root_pool_table)["utt_id"].astype(str)
        unknown = set(eligible) - set(raw_train["utt_id"].astype(str))
        if unknown:
            raise ValueError(f"Frozen source pool has unknown train roots: {sorted(unknown)[:5]}")
        raw_train = raw_train.loc[raw_train["utt_id"].astype(str).isin(eligible)]
    train = select_train_roots(raw_train, fraction=args.pilot_subset_frac, seed=args.schedule_seed, excluded=excluded)
    panel, calibration, panel_ids = _panel_speakers(args)
    if train_speakers & (panel | calibration):
        raise ValueError("Train and frozen dev speakers overlap")
    clean = _portable_table(dev_path, roots.get("dev_audio") if not verified_dev else None)
    clean = clean.loc[clean["speaker_id"].astype(str).isin(panel)].copy()
    if panel_ids is not None:
        clean = clean.loc[clean["utt_id"].astype(str).isin(panel_ids)]
    if clean.empty:
        raise ValueError("No frozen checkpoint-panel speakers found in the clean dev index")
    clean = _canonical_identity(clean, "Clean dev")
    if clean["utt_id"].duplicated().any():
        raise ValueError("Clean dev IDs must be unique")
    clean["condition"] = "clean"
    channels_path = args.dev_channels_table or _discover_named(
        args.input_root, ("v15_dev_channels.parquet", "dev_channels.parquet", "dev_codec_shards.parquet"),
    )
    if channels_path:
        channels = _portable_table(channels_path)
        if "condition" not in channels and "codec_family" in channels:
            channels["condition"] = channels["codec_family"]
        if channels["condition"].isna().any() or (channels["condition"] == "clean").any():
            raise ValueError("Dev channel rows require a non-clean condition")
        channels = channels.loc[channels["speaker_id"].astype(str).isin(panel)]
        if panel_ids is not None:
            channels = channels.loc[channels["utt_id"].astype(str).isin(panel_ids)]
        channels = _canonical_identity(channels, "Dev channels")
        meta = ["utt_id", "speaker_id", "label", "attack_id"]
        channel_roots = channels[meta].fillna("").drop_duplicates()
        if len(channel_roots.merge(clean[meta].fillna(""), on=meta)) != len(channel_roots):
            raise ValueError("Dev channel metadata does not match its clean checkpoint-panel roots")
        if channels.empty:
            raise ValueError("Dev channels table has no frozen checkpoint-panel rows")
        dev = pd.concat([clean, channels], ignore_index=True)
    else:
        dev = clean.reset_index(drop=True)
    dev["attack_id"] = dev["attack_id"].fillna("")
    if not dev["label"].isin((0, 1)).all() or (dev.loc[dev["label"] == 1, "attack_id"] == "").any():
        raise ValueError("Dev must have binary labels and attack IDs for all spoof rows")
    for condition, rows in dev.groupby("condition"):
        if set(rows["label"]) != {0, 1}:
            raise ValueError(f"Checkpoint condition {condition!r} requires both classes")

    bank_paths = list(args.train_codec_table or [])
    if not bank_paths and args.arm_policy == "legacy_control":
        bank_paths.extend(caches[k] for k in ("train_ffmpeg_shards.parquet", "train_gpu_cache_index.parquet") if k in caches)
    if not bank_paths and args.arm_policy == "v15_treatment" and args.p_cached_codec > 0:
        bank_paths.append(_discover_named(
            args.input_root, ("train_codec_shards.parquet", "v15_train_codec_shards.parquet",
                              "train_verified_shards.parquet", "train.parquet"), required=True,
        ))
    if args.p_cached_codec > 0 and not bank_paths:
        raise FileNotFoundError("A codec bank is required when p_cached_codec is positive")
    codec_lookup = {}
    train_meta = train.set_index("utt_id")[["speaker_id", "label", "attack_id"]].to_dict("index")
    for path in bank_paths:
        variants = _portable_table(path)
        if "source_type" in variants:
            variants = variants.loc[variants.source_type != "copy_synthesis"]
        order = [name for name in ("utt_id", "codec_family", "codec_q", "codec_name", "shard_path", "byte_offset") if name in variants]
        variants = variants.sort_values(order)
        variants = variants.loc[variants["utt_id"].astype(str).isin(train_meta)]
        for row in variants.astype(object).where(variants.notna(), None).to_dict("records"):
            uid = str(row["utt_id"])
            expected = train_meta[uid]
            if "speaker_id" in row and str(row.get("speaker_id") or "") != str(expected["speaker_id"] or ""):
                raise ValueError(f"Cached variant metadata mismatch for {uid}: speaker_id")
            row_label = expected["label"]
            if "label" in row:
                row_label = _canonical_label(row["label"])
                if int(row_label) != int(expected["label"]):
                    raise ValueError(f"Cached variant metadata mismatch for {uid}: label")
                row["label"] = row_label
            if "attack_id" in row:
                try:
                    row_attack = _canonical_attack_id(row_label, row.get("attack_id"))
                except ValueError as exc:
                    raise ValueError(f"Cached variant metadata mismatch for {uid}: attack_id ({exc})") from exc
                if row_attack != expected["attack_id"]:
                    raise ValueError(f"Cached variant metadata mismatch for {uid}: attack_id")
                row["attack_id"] = row_attack
            codec_lookup.setdefault(uid, []).append(row)
    return train, dev, codec_lookup, caches, excluded


def _readout_report(frame, score):
    if not np.isfinite(frame[score]).all():
        raise FloatingPointError(f"Non-finite dev score in {score}")
    clean = frame.loc[frame["condition"] == "clean"]
    attacks = per_attack(clean["label"], clean[score], clean["attack_id"])
    conditions = {
        str(name): float(min_dcf(rows["label"], rows[score])[0])
        for name, rows in frame.groupby("condition", sort=True)
    }
    attack_macro = sum(row["min_dcf"] for row in attacks.values()) / len(attacks)
    condition_macro = sum(conditions.values()) / len(conditions)
    return {
        "min_dcf": float(min_dcf(frame["label"], frame[score])[0]),
        "equal_attack_macro_min_dcf": attack_macro,
        "equal_condition_macro_min_dcf": condition_macro,
        "selection_min_dcf": 0.5 * (attack_macro + condition_macro),
        "per_attack": attacks, "per_condition_min_dcf": conditions,
    }


def _validate(model, dev, args, device, rank, world_size, alpha):
    ds = V14EvalDataset(dev, short_policy=args.short_policy)
    utterances, windows = score_eval_dataset(
        model, ds, device, batch_size=args.eval_batch_size, num_workers=args.num_workers,
        rank=rank, world_size=world_size,
    )
    windows = windows.sort_values(["row", "win"]).reset_index(drop=True)
    actual = list(windows[["row", "win"]].itertuples(index=False, name=None))
    if actual != ds.items:
        raise RuntimeError("Validation windows disagree with the fixed Stage 5 schedule")
    utterances["row"] = np.arange(len(utterances))
    for frame in (utterances, windows):
        for key in ("condition", "speaker_id", "attack_id", "codec_family", "codec_q", "codec_name", "actual_encoder"):
            if key in dev and key not in frame:
                frame[key] = frame["row"].map(dev[key])
        if "codec_id" not in frame:
            frame["codec_id"] = frame["condition"]
        frame["blended"] = blend_model_scores(frame["logit"], frame["mil_logit"], alpha)
        if not np.isfinite(frame[["logit", "mil_logit", "blended"]].to_numpy()).all():
            raise FloatingPointError("Non-finite window or utterance scores")
    report = {key: _readout_report(utterances, key) for key in ("blended", "logit", "mil_logit")}
    report["first_window"] = _readout_report(windows.loc[windows["win"] == 0], "blended")
    report["first_window_min_dcf"] = report["first_window"]["min_dcf"]
    report["first_window_clean_min_dcf"] = report["first_window"]["per_condition_min_dcf"]["clean"]
    report["selection_min_dcf"] = report["blended"]["selection_min_dcf"]
    report["eval_mil_alpha"] = alpha
    return report, utterances, windows


def _pilot_dev(dev, limit):
    # Preserve both classes within every validation condition.
    chunk_size = max(1, limit // (2 * dev["condition"].nunique()))
    groups = dev.sort_values("utt_id").groupby(["condition", "label"], sort=True)
    return groups.head(chunk_size).reset_index(drop=True)


def init_offline_run(*, exp_id, run_name, group, job_type, config, tags, notes, wandb_dir, model=None):
    try:
        from .tracking import init_v15_wandb
    except ImportError:
        init_v15_wandb = init_v14_wandb
    directory = "/kaggle/working" if Path("/kaggle/working").is_dir() else str(wandb_dir)
    return init_v15_wandb(
        exp_id=exp_id, run_name=run_name, group=group, job_type=job_type, config=config,
        tags=tags, notes=notes, model=model, wandb_dir=directory,
    )


def finish_offline_run(run, summary):
    """Flush W&B and export readable sidecars on SDK versions with stream-only offline runs."""
    directory = Path(run.dir)
    try:
        configuration = run.config.as_dict()
    finally:
        run.finish()
    config_path = directory / "config.yaml"
    if not config_path.is_file():
        import yaml

        config_path.write_text(yaml.safe_dump({key: {"value": value} for key, value in configuration.items()}))
    summary_path = directory / "wandb-summary.json"
    if not summary_path.is_file():
        write_json(summary_path, summary)


def _gpu_utilization():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=5,
        )
        return {gpu.strip(): float(util) for gpu, util in
                (line.split(",") for line in result.stdout.splitlines())}
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


@contextlib.contextmanager
def _sample_gpu_utilization(enabled):
    samples = []
    if not enabled:
        yield samples
        return
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            readings = _gpu_utilization()
            if readings is not None:
                samples.append(readings)
            stop.wait(1)

    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    try:
        yield samples
    finally:
        stop.set()
        worker.join()


def _memory_peaks(device):
    allocated = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    reserved = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
    return {
        "peak_allocated_gb_dec": None if allocated is None else allocated / 1e9,
        "peak_allocated_gib": None if allocated is None else allocated / 1024**3,
        "peak_reserved_gb_dec": None if reserved is None else reserved / 1e9,
        "peak_reserved_gib": None if reserved is None else reserved / 1024**3,
    }


def _exposure(rows, fir_steps, io_errors):
    by_class = {}
    for label, name in enumerate(CLASS_NAMES):
        part = [row for row in rows if row["label"] == label]
        count = len(part)
        rate = lambda field: sum(row[field] for row in part) / count if count else 0.0
        by_class[name] = {
            "examples": count, "planned_cached_rate": rate("planned_use_cached"),
            "realized_cached_rate": rate("realized_use_cached"), "realized_gpu_aug_rate": rate("gpu_aug_applied"),
            "per_codec_family_counts": dict(Counter(row["codec_family"] for row in part if row["realized_use_cached"])),
            "fir_triggered_steps": len({row["global_batch_idx"] for row in part if row["fir_triggered"]}),
            "io_error_count": io_errors[label],
        }
    return {"by_class": by_class, "fir_triggered_steps": fir_steps, "io_error_count": sum(io_errors)}


def _log_exposure(run, epoch, exposure):
    try:
        from .tracking import log_exposure_metrics
    except ImportError:
        log_exposure_metrics = None
    if log_exposure_metrics is not None:
        log_exposure_metrics(run, epoch, exposure["by_class"])
        return
    flattened = {}
    for name, values in exposure["by_class"].items():
        for key, value in values.items():
            if isinstance(value, dict):
                flattened.update({f"exposure/{name}/{key}/{k}": v for k, v in value.items()})
            else:
                flattened[f"exposure/{name}/{key}"] = value
    run.log({"exposure/epoch": epoch, **flattened})


def _wall_limit_reached(started, max_wall_minutes, device, rank, world_size):
    """True on every rank once rank 0's wall clock exceeds the limit (disabled when <= 0)."""
    if max_wall_minutes <= 0:
        return False
    hit = rank == 0 and (time.perf_counter() - started) / 60.0 >= max_wall_minutes
    flag = torch.tensor(int(hit), device=device, dtype=torch.int32)
    if world_size > 1:
        dist.broadcast(flag, src=0)
    return bool(int(flag.item()))


def _train_epoch(*, model, wrapped, dataset, schedule, args, device, rank, world_size,
                 optimizer, scheduler, scaler, ema, criterion, augment, fir, out, run, epoch, global_step,
                 wall_started=None):
    pilot = args.throughput_pilot_steps
    sampler = ScheduledBatchSampler(
        schedule, args.batch_size, rank=rank, world_size=world_size, max_steps=pilot,
    )
    loader = DataLoader(
        dataset, batch_sampler=sampler, num_workers=args.num_workers, pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(_seed(args.schedule_seed, epoch, rank, "loader")),
    )
    wrapped.train()
    optimizer.zero_grad(set_to_none=True)
    accum_steps = 1 if pilot else args.accum_steps
    rows = []
    fir_steps = updates = skipped = 0
    wall_limit_hit = False
    wall_started = time.perf_counter() if wall_started is None else wall_started
    summed_loss = data_time = 0.0
    started = waiting = time.perf_counter()
    for step, (clean_w, clean_m, aug_w, aug_m, cached, labels, codecs) in enumerate(loader):
        data_time += time.perf_counter() - waiting
        step_start = time.perf_counter()
        start = step * args.batch_size
        slots = schedule[start + rank : start + args.batch_size : world_size]
        batch_tensors = clean_w, clean_m, aug_w, aug_m, labels
        clean_w, clean_m, aug_w, aug_m, targets = (
            tensor.to(device, non_blocking=True) for tensor in batch_tensors
        )
        if epoch == 1 and step == 0:
            with _isolated_rng(_seed(args.seed, "preflight"), device):
                checked = verify_lora_gradients(model, clean_w[:2]) if (
                    args.mode == "lora" and args.arch != "non_ssl_cqt_phase"
                ) else 0
            if rank == 0:
                write_json(out / "preflight.json", {
                    "status": "ok", "lora_tensors_checked": checked,
                    "audio_shape": list(clean_w.shape), "audio_dtype": str(clean_w.dtype),
                    "audio_min": float(clean_w.min()), "audio_max": float(clean_w.max()),
                })

        enabled = [augment is not None and slot.need_gpu_aug for slot in slots]
        if any(enabled):
            need_aug = torch.tensor(enabled, device=device, dtype=torch.bool)
            with _isolated_rng(_seed(slots[0].gpu_aug_seed, rank), device):
                altered = augment(aug_w)
            aug_w = torch.where(need_aug[:, None], altered * aug_m, aug_w)
        use_fir = bool(fir is not None and epoch >= args.adv_fir_start_epoch and
                       random.Random(args.seed + epoch * 100000 + step).random() < args.adv_fir_prob)
        if use_fir:
            aug_w = fir.generate(model, aug_w, targets, aug_m)
            fir_steps += 1

        group_start = step // accum_steps * accum_steps
        group_end = min(group_start + accum_steps, len(loader))
        group_examples = min(group_end * args.batch_size, len(schedule)) - group_start * args.batch_size
        weight = len(slots) * world_size / group_examples
        update = step + 1 == group_end
        sync = wrapped.no_sync() if isinstance(wrapped, DDP) and not update else contextlib.nullcontext()
        with sync:
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                if args.paired_pcl:
                    both = wrapped(torch.cat((clean_w, aug_w)), torch.cat((clean_m, aug_m)))
                    clean = {key: val[:len(slots)] for key, val in both.items()}
                    augmented = {key: val[len(slots):] for key, val in both.items()}
                else:
                    clean, augmented = wrapped(aug_w, aug_m), None
                loss, details = criterion(clean, targets, aug_out=augmented)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, step {step}")
            scaler.scale(loss * weight).backward()
        summed_loss += float(loss.detach()) * len(slots)
        if update:
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not scaler.is_enabled())
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            # Every rank must agree whether the scaler skipped, or the schedulers and EMAs diverge.
            local_stepped = int(scaler.get_scale() >= old_scale)
            stepped_t = torch.tensor(local_stepped, device=device, dtype=torch.int32)
            if world_size > 1:
                dist.all_reduce(stepped_t, op=dist.ReduceOp.MIN)
            if int(stepped_t.item()) == 1:
                scheduler.step()
                if ema is not None:
                    ema.update(model)
                updates += 1
            else:
                skipped += 1
            global_step += 1
            if rank == 0 and (global_step == 1 or global_step % 50 == 0 or step + 1 == len(loader)):
                log_step_metrics(run, max(global_step, run.step), {
                    **{f"train/{key}": float(val) for key, val in details.items()},
                    "train/global_step": global_step,
                    "train/grad_norm": float(grad_norm), "train/amp_scale": scaler.get_scale(),
                    "train/step_time_ms": 1000 * (time.perf_counter() - step_start),
                    "train/amp_skipped_steps": skipped,
                    "train/samples_per_sec": len(slots) * world_size / max(time.perf_counter() - step_start, 1e-9),
                    **{f"train/lr_group{i}": pg["lr"] for i, pg in enumerate(optimizer.param_groups)},
                    **log_gpu_memory_metrics(),
                })
            wall_limit_hit = _wall_limit_reached(wall_started, args.max_wall_minutes, device, rank, world_size)

        for i, (slot, label, realized, applied) in enumerate(zip(slots, labels.tolist(), cached.tolist(), enabled)):
            rows.append({
                **slot._asdict(), "utt_id": dataset.rows[slot.row_idx]["utt_id"], "label": label,
                "realized_use_cached": realized, "gpu_aug_applied": applied,
                **{key: values[i] for key, values in codecs.items()},
                "fir_triggered": use_fir, "global_batch_idx": step,
            })
        waiting = time.perf_counter()
        if wall_limit_hit:
            break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    examples = len(rows)
    io_errors = dataset.errors[:]
    if world_size > 1:
        gathered = [None] * world_size if rank == 0 else None
        dist.gather_object((rows, io_errors, summed_loss, examples, data_time, elapsed), gathered, dst=0)
        if rank == 0:
            rows = sorted((row for item in gathered for row in item[0]), key=lambda row: row["slot_idx"])
            io_errors = [sum(item[1][i] for item in gathered) for i in range(len(CLASS_NAMES))]
            summed_loss = sum(item[2] for item in gathered)
            examples = sum(item[3] for item in gathered)
            data_time = sum(item[4] for item in gathered) / world_size
            elapsed = max(item[5] for item in gathered)
    return global_step, {
        "epoch": epoch, "loss": summed_loss / examples, "examples": examples, "optimizer_steps": updates,
        "amp_skipped_steps": skipped, "train_wall_sec": elapsed, "data_stall_pct": 100 * data_time / elapsed,
        "usable_examples_per_sec": examples / elapsed, "wall_limit_hit": wall_limit_hit,
    }, rows, _exposure(rows, fir_steps, io_errors) if rank == 0 else None


def _write_dev_scores(out, epoch, utterances, windows):
    directory = out / "dev_scores"
    directory.mkdir(exist_ok=True)
    utterances.to_parquet(directory / f"epoch_{epoch:02d}_utt.parquet", index=False)
    windows.to_parquet(directory / f"epoch_{epoch:02d}_win.parquet", index=False)


def _complete(out, wandb_run=None):
    # W&B lives outside production on Kaggle. Locally its offline run is a deliverable too.
    hashes = {}
    for path in sorted(out.rglob("*")):
        relative = path.relative_to(out)
        if path.is_file() and not path.is_symlink() and relative.name != "complete.json":
            remote = Path("production") / relative
            hashes[remote.as_posix()] = sha256_file(path)
    kaggle_wandb = Path("/kaggle/working/wandb")
    if wandb_run is not None and Path(wandb_run).is_relative_to(kaggle_wandb):
        for path in sorted(Path(wandb_run).rglob("*")):
            if path.is_file() and not path.is_symlink():
                hashes[path.relative_to(kaggle_wandb.parent).as_posix()] = sha256_file(path)
    write_json(out / "complete.json", {"version": 15, "hashes": hashes})


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-id", default="v15-nes2net-matched")
    parser.add_argument("--arch", choices=SUPPORTED_ARCHS, default="nes2net_x")
    parser.add_argument("--backbone", default="facebook/wav2vec2-xls-r-300m")
    parser.add_argument("--mode", choices=("lora", "llrd"), default="lora")
    parser.add_argument("--arm-policy", choices=("legacy_control", "v15_treatment"), default="legacy_control")
    parser.add_argument("--schedule-seed", type=int, default=2026)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--val-epochs", default="2,4,6,8")
    parser.add_argument("--batch-size", type=int, default=64, help="Global batch size across ranks")
    parser.add_argument("--eval-batch-size", type=int, default=48)
    parser.add_argument("--accum-steps", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--spoof-per-epoch", type=int, default=24000)
    parser.add_argument("--encodec-boost", type=int, default=2)
    parser.add_argument("--adv-fir-start-epoch", type=int, default=4)
    parser.add_argument("--pilot-dev-rows", type=int, default=64)
    parser.add_argument("--throughput-pilot-steps", type=int)
    parser.add_argument("--max-wall-minutes", type=float, default=0.0,
                        help="Gracefully stop after this many wall minutes (disabled when <= 0)")
    parser.add_argument("--resume-from", default=None, help="Path to a resume_state.pt from a prior run")
    parser.add_argument("--allow-nested-subset", action="store_true",
                        help="Permit --pilot-subset-frac < 1.0 on an already-subsampled codec bank pool")
    for name, default in {
        "pilot-subset-frac": 1.0, "p-cached-codec": 0.55, "p-gpu-on-cached": 0.40,
        "p-rir": 0.40, "p-musan": 0.45, "p-voip-bt": 0.25, "p-compound-rir-musan-bt": 0.22,
        "musan-snr-min": 3.0, "pcl-kl-weight": 0.30, "pcl-cos-weight": 0.30,
        "mil-weight": 0.20, "label-smoothing": 0.02, "adv-fir-prob": 0.15,
        "lr-head": 1e-4, "lr-lora": 3e-5, "lr-top": 2e-5, "llrd-decay": 0.88,
        "weight-decay": 0.02, "warmup-epochs": 1.0, "ema-decay": 0.997,
        "eval-mil-alpha": None,
    }.items():
        parser.add_argument(f"--{name}", type=float, default=default)
    for name in ("paired-pcl", "no-jitter-silence", "no-gpu-aug", "multi-dur", "ema-warmup",
                 "save-val-checkpoints", "save-resume-state", "cleanup-resume-on-finish"):
        parser.add_argument(f"--{name}", action="store_true")
    for name in ("train-table", "train-root-pool-table", "dev-table", "dev-channels-table", "dev-split-json",
                 "rir-bank", "musan-bank"):
        parser.add_argument(f"--{name}")
    for name in ("train-codec-table", "exclude-utt-ids", "dev-ckpt-speakers"):
        parser.add_argument(f"--{name}", action="extend", nargs="+")
    parser.add_argument("--corrupt-root-list", "--corrupt-root-ids", action="extend", nargs="+")
    parser.add_argument("--short-policy", choices=("xfa", "mask_zero"), default="xfa")
    parser.add_argument("--input-root", default="/kaggle/input")
    parser.add_argument("--out-dir", default=str(Path("/kaggle/working/production") if Path("/kaggle/working").is_dir()
                                               else SCRATCH_ROOT / "production"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--notes", default="")
    return parser


def main(argv=None):
    started = time.perf_counter()
    if not Path("/kaggle/working").is_dir():
        os.environ.setdefault("HF_HOME", str(SCRATCH_ROOT / "hf_cache"))
        os.environ.setdefault("TORCH_HOME", str(SCRATCH_ROOT / "torch_cache"))
    parser = _parser()
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.accum_steps, args.eval_batch_size,
           args.spoof_per_epoch, args.encodec_boost, args.pilot_dev_rows) < 1:
        parser.error("Epochs, batch sizes, draws, accumulation, boost and pilot rows must be positive")
    for key, value in vars(args).items():
        if (key.startswith("p_") or key in ("adv_fir_prob", "eval_mil_alpha", "ema_decay")) and value is not None:
            if not 0 <= value <= 1:
                parser.error(f"{key} must be in [0, 1]")
    if not math.isfinite(args.max_wall_minutes) or args.max_wall_minutes < 0:
        parser.error("--max-wall-minutes must be a finite value >= 0 (0 disables the limit)")
    if args.throughput_pilot_steps is not None and not 1 <= args.throughput_pilot_steps <= math.ceil(2 * args.spoof_per_epoch / args.batch_size):
        parser.error("--throughput-pilot-steps must fit within one scheduled epoch")
    _resolve_args(args)
    val_epochs = {int(item) for item in args.val_epochs.split(",") if item.strip()}
    if any(epoch < 1 for epoch in val_epochs):
        parser.error("--val-epochs must contain positive epoch numbers")
    pilot = args.throughput_pilot_steps is not None
    final_epoch = 1 if pilot else args.epochs
    val_epochs.add(final_epoch)
    alpha = MIL_ALPHA[args.arch] if args.eval_mil_alpha is None else args.eval_mil_alpha

    rank, world_size, local_rank = setup_distributed()
    device = torch.device("cuda", local_rank) if world_size > 1 else choose_device(args.device)
    seed_all(args.seed)
    out = Path(args.out_dir).resolve()
    run = dataset = None
    summary = None
    failure = None
    history, exposure_history = [], []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        if rank == 0:
            out.mkdir(parents=True, exist_ok=True)
            if any(out.iterdir()):
                raise FileExistsError(f"Expected an empty output directory, got {out}")
            if args.resume_from and not Path(args.resume_from).is_file():
                raise FileNotFoundError(f"--resume-from checkpoint not found: {args.resume_from}")
        if world_size > 1:
            dist.barrier()
        train, dev, lookup, caches, excluded = _load_inputs(args)
        train_pool_sha256 = hashlib.sha256("\n".join(train["utt_id"]).encode()).hexdigest()
        dataset = V15TrainDataset(
            train, lookup, arm_policy=args.arm_policy, jitter_silence=not args.no_jitter_silence,
            short_policy=args.short_policy, paired_pcl=args.paired_pcl, encodec_boost=args.encodec_boost,
        )
        if args.arm_policy == "v15_treatment" and args.p_cached_codec > 0:
            missing = [row["utt_id"] for row in dataset.rows if not dataset.variants.get(row["utt_id"])]
            if missing:
                raise ValueError(f"Treatment bank lacks verified coverage for {len(missing)} selected roots: {missing[:5]}"
                                 " (pass --train-root-pool-table pointing to train_codec_shards.parquet to BOTH"
                                 " legacy_control and v15_treatment arms)")
        if pilot:
            dev = _pilot_dev(dev, args.pilot_dev_rows)
        settings = dict(arch=args.arch, backbone_name=args.backbone, mode=args.mode, lora_r=args.lora_r)
        if world_size > 1 and rank != 0:
            dist.barrier()
        model = build_detector(**settings, grad_ckpt=args.grad_ckpt).to(device)
        if world_size > 1 and rank == 0:
            dist.barrier()
        wrapped = DDP(model, device_ids=[local_rank], broadcast_buffers=False) if world_size > 1 else model
        seed_all(args.seed + rank * 1009)

        banks = {}
        if not args.no_gpu_aug:
            for kind, explicit in (("rir_bank", args.rir_bank), ("musan_bank", args.musan_bank)):
                path = explicit or caches.get(f"{kind}.pt")
                banks[kind] = torch.load(path, map_location="cpu", weights_only=True) if path else None
        augment = None if args.no_gpu_aug else GpuAugmentPipeline(
            **banks, p_rir=args.p_rir, p_musan=args.p_musan, p_voip_bt=args.p_voip_bt,
            p_compound_rir_musan_bt=args.p_compound_rir_musan_bt, musan_snr_min=args.musan_snr_min,
        ).to(device)
        fir = WorstCaseFIRAttacker() if args.adv_fir_prob > 0 else None
        criterion = V14Criterion(
            label_smoothing=args.label_smoothing, mil_weight=args.mil_weight,
            pcl_kl_weight=args.pcl_kl_weight if args.paired_pcl else 0.0,
            pcl_cos_weight=args.pcl_cos_weight if args.paired_pcl else 0.0,
        )
        param_groups = build_llrd_param_groups(
            model, lr_head=args.lr_head, lr_top=args.lr_top, lr_lora=args.lr_lora,
            weight_decay=args.weight_decay, llrd_decay=args.llrd_decay,
        )
        optimizer = torch.optim.AdamW(param_groups, fused=device.type == "cuda")
        batches = math.ceil(2 * args.spoof_per_epoch / args.batch_size)
        steps = args.throughput_pilot_steps if pilot else math.ceil(batches / args.accum_steps)
        warmup = max(1, round(steps * args.warmup_epochs))

        def lr_factor(step):
            if step < warmup:
                return max(0.1, (step + 1) / warmup)
            fraction = min(1.0, (step - warmup) / max(1, steps * final_epoch - warmup))
            return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * fraction))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        ema = (WarmupModelEMA if args.ema_warmup else ModelEMA)(model, args.ema_decay) if args.ema_decay > 0 else None
        if rank == 0:
            run = init_offline_run(
                exp_id=args.exp_id, run_name=f"{args.exp_id}-{args.arm_policy}-{args.arch}", group=args.exp_id,
                job_type="bench" if pilot else ("smoke" if args.epochs == 1 else "train"),
                config={**vars(args), "eval_mil_alpha": alpha, "world_size": world_size,
                        "train_root_pool_sha256": train_pool_sha256, "train_pool_roots": len(train),
                        "train_classes": train["label"].value_counts().to_dict(),
                        "dev_conditions": dev["condition"].value_counts().to_dict(),
                        "amp_dtype": "fp16" if device.type == "cuda" else "fp32",
                        "optimizer": "AdamW", "scheduler": "warmup_cosine",
                        "aug_banks_loaded": {key: value is not None for key, value in banks.items()},
                        "effective_batch_size": args.batch_size * (1 if pilot else args.accum_steps),
                        "checkpoint_speakers": int(dev["speaker_id"].nunique()), "excluded_roots": len(excluded)},
                tags=["v15", args.arch, args.arm_policy, device.type],
                notes=args.notes or "Matched source and augmentation schedules isolate the codec bank intervention.",
                model=model, wandb_dir=out,
            )
        startup = time.perf_counter() - started
        global_step = best_epoch = 0
        best_key = (math.inf, math.inf)
        best_frames = None
        start_epoch = 1
        utilization = None
        if args.resume_from:
            state = torch.load(args.resume_from, map_location="cpu", weights_only=False)
            for key in ("arch", "backbone", "mode", "lora_r"):
                if state.get(key) != getattr(args, key):
                    raise ValueError(f"--resume-from {key} mismatch: {state.get(key)!r} != {getattr(args, key)!r}")
            load_trainable_state(model, state["model_state_dict"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            scaler.load_state_dict(state["scaler"])
            if ema is not None and state.get("ema") is not None:
                ema.load_state_dict(state["ema"])
            global_step = int(state["global_step"])
            best_epoch = int(state["best_epoch"])
            best_key = tuple(float(value) for value in state.get("best_key", (math.inf, math.inf)))
            start_epoch = int(state["epoch"]) + 1
            if start_epoch > final_epoch:
                raise ValueError(f"--resume-from epoch {start_epoch - 1} leaves nothing to train before epoch {final_epoch}")
            sibling = Path(args.resume_from).resolve().parent / "best_model.pt"
            if rank == 0 and best_epoch > 0 and sibling.is_file() and not (out / "best_model.pt").is_file():
                shutil.copy2(sibling, out / "best_model.pt")

        def make_record(epoch_value):
            return {
                "version": 15, "exp_id": args.exp_id, "epoch": epoch_value, "arch": args.arch,
                "backbone": args.backbone, "mode": args.mode, "lora_r": args.lora_r,
                "score_direction": "higher_is_spoof", "ema_applied": ema is not None,
                "eval_mil_alpha": alpha, "arm_policy": args.arm_policy, "short_policy": args.short_policy,
            }

        def save_resume(epoch_done):
            _save_checkpoint(out / "resume_state.pt", {
                **make_record(epoch_done), "ema_applied": False, "model_state_dict": trainable_state(model),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(), "ema": ema.state_dict() if ema else None,
                "global_step": global_step, "best_epoch": best_epoch,
                "best_key": [float(best_key[0]), float(best_key[1])],
                "args": json.loads(json.dumps(vars(args), default=str)),
            })

        wall_limit_hit = False
        completed_epoch, partial_epoch = start_epoch - 1, None
        for epoch in range(start_epoch, final_epoch + 1):
            # The first epoch of every invocation always starts so a tight limit still makes progress.
            if epoch > start_epoch and _wall_limit_reached(started, args.max_wall_minutes, device, rank, world_size):
                wall_limit_hit = True
                break
            schedule = build_epoch_schedule(
                train, epoch=epoch, spoof_per_epoch=args.spoof_per_epoch, batch_size=args.batch_size,
                schedule_seed=args.schedule_seed, p_cached_codec=args.p_cached_codec,
                p_gpu_on_cached=args.p_gpu_on_cached, multi_dur=args.multi_dur,
            )
            with _sample_gpu_utilization(pilot and rank == 0 and device.type == "cuda") as utilization:
                global_step, epoch_record, rows, exposure = _train_epoch(
                    model=model, wrapped=wrapped, dataset=dataset, schedule=schedule, args=args,
                    device=device, rank=rank, world_size=world_size, optimizer=optimizer, scheduler=scheduler,
                    scaler=scaler, ema=ema, criterion=criterion, augment=augment, fir=fir, out=out,
                    run=run, epoch=epoch, global_step=global_step, wall_started=started,
                )
            wall_limit_hit = epoch_record["wall_limit_hit"]
            if pilot and not wall_limit_hit:
                # An FP16 GradScaler may back off on the first steps (init_scale=65536) without a real failure.
                attempted = epoch_record["optimizer_steps"] + epoch_record["amp_skipped_steps"]
                if attempted != args.throughput_pilot_steps or epoch_record["optimizer_steps"] < 1:
                    raise RuntimeError("Throughput pilot did not complete the requested number of optimizer updates")
            if rank == 0:
                exposure = {"epoch": epoch, **exposure}
                exposure_history.append(exposure)
                pd.DataFrame(rows).to_parquet(out / f"schedule_epoch_{epoch:02d}.parquet", index=False)
                write_json(out / "exposure_history.json", exposure_history)

            if wall_limit_hit:
                # Skip validation on the partial epoch; the last clean epoch boundary stays the resume point.
                partial_epoch = epoch
                if rank == 0:
                    epoch_record["lora_delta_norm"] = lora_delta_norm(model)
                    epoch_record["ema_updates"] = epoch_record["optimizer_steps"] if ema is not None else 0
                    history.append(epoch_record)
                    write_json(out / "training_history.json", history)
                    _log_exposure(run, epoch, exposure)
                break

            record = make_record(epoch)
            if ema is not None and (epoch in val_epochs or epoch == final_epoch):
                ema.apply_to(model)
            try:
                if epoch in val_epochs:
                    val_start = time.perf_counter()
                    report, utterances, windows = _validate(model, dev, args, device, rank, world_size, alpha)
                    epoch_record.update({"validation": report, "validation_sec": time.perf_counter() - val_start})
                    key = (report["selection_min_dcf"], report["blended"]["min_dcf"])
                    if key < best_key:
                        best_key, best_epoch = key, epoch
                        if rank == 0:
                            best_frames = (report, utterances)
                            _save_checkpoint(out / "best_model.pt", {
                                **record, "best_epoch": epoch, "model_state_dict": trainable_state(model),
                            })
                    if rank == 0:
                        _write_dev_scores(out, epoch, utterances, windows)
                        if args.save_val_checkpoints:
                            _save_checkpoint(out / f"epoch_{epoch:02d}.pt", {
                                **record, "best_epoch": best_epoch, "model_state_dict": trainable_state(model),
                            })
                if rank == 0 and epoch == final_epoch:
                    last = out / "last_model.pt"
                    _save_checkpoint(last, {
                        **record, "best_epoch": best_epoch, "model_state_dict": trainable_state(model),
                    })
                    load_trainable_state(model, torch.load(last, map_location="cpu", weights_only=True)["model_state_dict"])
            finally:
                if ema is not None and ema.backup:
                    ema.restore(model)

            if rank == 0:
                epoch_record["lora_delta_norm"] = lora_delta_norm(model)
                epoch_record["ema_updates"] = epoch_record["optimizer_steps"] if ema is not None else 0
                history.append(epoch_record)
                write_json(out / "training_history.json", history)
                _log_exposure(run, epoch, exposure)
                extra = {f"train/{k}": v for k, v in epoch_record.items() if isinstance(v, (int, float))}
                if "validation" in epoch_record:
                    validation = epoch_record["validation"]
                    extra.update({f"val/{kind}_min_dcf": validation[kind]["min_dcf"]
                                  for kind in ("blended", "logit", "mil_logit", "first_window")})
                    extra["val/selection_min_dcf"] = validation["selection_min_dcf"]
                    extra["val/equal_attack_macro_min_dcf"] = validation["blended"]["equal_attack_macro_min_dcf"]
                    extra["val/equal_condition_macro_min_dcf"] = validation["blended"]["equal_condition_macro_min_dcf"]
                    extra["val/first_window_clean_min_dcf"] = validation["first_window_clean_min_dcf"]
                    extra["val/best_epoch"] = best_epoch
                    extra["val/best_selection_min_dcf"] = best_key[0]
                log_epoch_metrics(run, epoch, {}, extra=extra)
                if args.save_resume_state:
                    save_resume(epoch)
            completed_epoch = epoch

        if wall_limit_hit and rank == 0:
            # ``completed_epoch`` is the last fully completed epoch, so resuming replays any partial epoch from its start.
            if args.save_resume_state:
                resume_out = out / "resume_state.pt"
                if partial_epoch is None or completed_epoch == 0:
                    if not resume_out.is_file():
                        save_resume(completed_epoch)
                elif not resume_out.is_file() and args.resume_from:
                    shutil.copy2(args.resume_from, resume_out)
            if ema is not None:
                ema.apply_to(model)
            try:
                _save_checkpoint(out / "last_model.pt", {
                    **make_record(completed_epoch), "partial_epoch": partial_epoch, "best_epoch": best_epoch,
                    "model_state_dict": trainable_state(model),
                })
            finally:
                if ema is not None and ema.backup:
                    ema.restore(model)

        memory = _memory_peaks(device)
        rank_memory = [memory]
        if world_size > 1:
            rank_memory = [None] * world_size
            dist.all_gather_object(rank_memory, memory)
            memory = {key: max(record[key] for record in rank_memory) for key in memory}
        if rank == 0:
            checkpoint_path = "best_model.pt" if (out / "best_model.pt").is_file() else "last_model.pt"
            summary = {
                "version": 15, "exp_id": args.exp_id, "arm_policy": args.arm_policy,
                "run_status": "wall_limit_reached" if wall_limit_hit else "completed",
                "best_epoch": best_epoch,
                "best_selection_min_dcf": best_key[0] if math.isfinite(best_key[0]) else None,
                "eval_mil_alpha": alpha,
                "train_root_pool_sha256": train_pool_sha256, "train_pool_roots": len(train),
                "startup_sec": startup, "wall_sec": time.perf_counter() - started,
                "optimizer_steps": sum(row["optimizer_steps"] for row in history),
                "io_error_count": dataset.io_error_count, "checkpoint_path": checkpoint_path,
                "checkpoint_size_mb": (out / checkpoint_path).stat().st_size / 1e6,
                "completed_epochs": completed_epoch, "partial_epoch": partial_epoch,
                "start_epoch": start_epoch, "max_wall_minutes": args.max_wall_minutes,
                "resumed_from": args.resume_from,
                "wandb_run_id": run.id, "wandb_run_dir": str(Path(run.dir).parent),
                "per_rank_memory_peaks": rank_memory, **memory,
            }
            if pilot and not wall_limit_hit:
                summary["throughput_pilot"] = {
                    **{key: history[-1][key] for key in (
                        "optimizer_steps", "examples", "train_wall_sec", "data_stall_pct",
                        "usable_examples_per_sec", "validation_sec",
                    )},
                    "startup_sec": startup, "wall_sec": summary["wall_sec"],
                    "nvidia_smi_gpu_utilization_pct": utilization,
                    **memory,
                }
                run.log({f"pilot/{key}": value for key, value in summary["throughput_pilot"].items()})
            if best_frames is not None:
                report, checked = best_frames
                probability = 1 / (1 + np.exp(-np.clip(checked["blended"], -30, 30)))
                errors = -np.log(np.where(checked["label"] == 1, probability, 1 - probability).clip(1e-12, 1))
                worst = checked.assign(loss=errors).nlargest(50, "loss")
                log_end_of_run_diagnostics(
                    run, worst_error_rows=worst[["utt_id", "speaker_id", "label", "attack_id", "condition",
                                                 "blended", "loss"]].to_dict("records"),
                    condition_rows=[{"condition": name, "min_dcf": metric}
                                    for name, metric in report["blended"]["per_condition_min_dcf"].items()],
                    threshold_rows=threshold_sweep_rows(checked["label"], checked["blended"]),
                    bona_scores=checked.loc[checked["label"] == 0, "blended"],
                    spoof_scores=checked.loc[checked["label"] == 1, "blended"], summary_dict=summary,
                )
            resume = out / "resume_state.pt"
            if args.cleanup_resume_on_finish and not wall_limit_hit and resume.is_file():
                resume.unlink()
            write_json(out / "run_summary.json", summary)
    except Exception as exc:
        if rank != 0 and dataset is not None and dataset.io_error_count:
            write_json(out / f"failure_rank_{rank}.json", {
                "run_status": "failed", "error": str(exc),
                "io_error_count_by_class": dict(zip(CLASS_NAMES, dataset.errors[:])),
            })
        if rank == 0 and run is not None:
            failure = {"run_status": "failed", "error": str(exc), "epoch": len(history) + 1}
            if dataset is not None:
                failure["io_error_count"] = dataset.io_error_count
                failure["io_error_count_by_class"] = dict(zip(CLASS_NAMES, dataset.errors[:]))
            run.summary.update(failure)
            write_json(out / "run_summary.json", failure)
        raise
    finally:
        try:
            if run is not None:
                finish_offline_run(run, failure or summary or {"run_status": "failed"})
        finally:
            teardown_distributed(world_size)
    if rank == 0:
        _complete(out, summary["wandb_run_dir"])
    return summary


if __name__ == "__main__":
    main()
