"""
Basic V1: frozen-backbone WavLM + attentive pooling binary deepfake detector.

A lightweight baseline to compare against DeepfakeDetectorV4's full multi-branch
architecture (WavLM+LogMel+SincRaw -> BiCrossAttn -> AASIST -> DA head). This
model has no attack-family head and no domain-adversarial head; it is one frozen
SSL backbone, one attentive pooling layer, and one binary classifier.

DATA: the same V4 dataset (train_manifest.csv / dev_manifest.csv /
vc_dev_manifest.csv / clone_dev_manifest.csv produced by build_v4_dataset.py and
export_v4_dataset_for_kaggle.py). The manifest schema (path, label, attack_type,
attack_id, generator_id, duration_sec) is shared with model_trainer-v4.py, so
this script borrows V4's path resolution, multi-window evaluation, EER/per-family
metrics, W&B logging shape, and checkpoint-selection policy verbatim -- the two
models are meant to be compared on identical numbers, not just similar ones.

REUSED FROM model_trainer-v4.py (unchanged logic, ported so this file stays a
single self-contained script for Kaggle):
  - _resolve_path_column: robust path resolution (repo-relative, kaggle-relative,
    or absolute) so the SAME manifest works locally and under /kaggle/input/.
  - stratified_eval_subset + DEV_EVAL_CAPS/DIAG_EVAL_CAPS: capped per-epoch dev
    eval, uncapped final eval -- same evaluation cost/rigor tradeoff as V4.
  - build_balanced_sampler: 50% real / 50% spoof-uniform-over-generator sampler.
  - compute_eer, per_attack_eer, per_attack_id_eer, aggregate_by_utterance,
    validate_epoch, print_dashboard: identical metric definitions, so a V4 run
    and a basic-v1 run are directly comparable in the same W&B project.
  - collect_trainable_state: saves only trainable params (+ their buffers), not
    the frozen ~94M-parameter WavLM backbone, into the checkpoint.
  - Checkpoint selection: best macro-EER over TRAINED_ATTACK_CLASSES (families
    with >= MIN_FAMILY_N dev examples), gated by the same VC-EER-vs-other-
    families sanity constraint V4 uses.

NOT reused from V4 (this model doesn't have the machinery): LoRA, per-branch
learning-rate groups, the domain-adversarial GRL loss/ramp, waveform+SpecAugment
augmentation (this keeps the original apply_demo_augmentations).

INPUT: 16 kHz mono, 4 seconds, 64000 samples (same contract as V4).
"""

import os
import math
import time

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.metrics import roc_curve
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as aF
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import WavLMModel

try:
    import wandb
    _HAS_WANDB = True
except ImportError:
    _HAS_WANDB = False

    class _WandbStub:
        def __getattr__(self, name):
            def _noop(*args, **kwargs):
                return None
            return _noop

        class Artifact:  # noqa: D106 - stub
            def __init__(self, *args, **kwargs):
                pass

            def add_file(self, *args, **kwargs):
                return None

    wandb = _WandbStub()

WANDB_PROJECT = "telephony-deepfake-detector"   # same project as V4 -> directly comparable runs
WANDB_RUN_NAME = "basic-v1-wavlm-frozen"

# ============================================================================
# KAGGLE CONFIGURATION
# ============================================================================
# Same manifests build_v4_dataset.py / export_v4_dataset_for_kaggle.py produce.
# Point these at v4_kaggle_export/manifests/ locally, or at
# /kaggle/input/<your-dataset-slug>/manifests/ once uploaded -- the path
# resolution below (_resolve_path_column) handles either layout.
TRAIN_MANIFEST = "v4_kaggle_export/manifests/train_manifest.csv"
VAL_MANIFEST = "v4_kaggle_export/manifests/dev_manifest.csv"
VC_DEV_MANIFEST = "v4_kaggle_export/manifests/vc_dev_manifest.csv"
CLONE_DEV_MANIFEST = "v4_kaggle_export/manifests/clone_dev_manifest.csv"
OUTPUT_CHECKPOINT = "best_detector_basic_v1.pth"

# ── Training schedule ──
NUM_EPOCHS = 10
BATCH_SIZE = 16
NUM_WORKERS = 4
USE_AMP = torch.cuda.is_available()
EARLY_STOP_PATIENCE = 3          # epochs without improvement, same as V4
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Audio contract (shared with V4) ──
SAMPLE_RATE = 16000
CLIP_SAMPLES = 64000              # 4 seconds

# ── Attack taxonomy (evaluation only; this model has no attack-family head) ──
ATTACK_CLASSES = ["TTS", "CLONE", "VC", "CODEC", "ADVERSARIAL"]
ATTACK_TO_IDX = {name: i for i, name in enumerate(ATTACK_CLASSES)}
IGNORE_INDEX = -100
TRAINED_ATTACK_CLASSES = ["TTS", "CLONE", "VC", "CODEC"]

# Per-attack-ID EER breakdown for VC generalization analysis (same as V4).
REPORT_ATTACK_IDS = ["A13", "A15", "A16", "A24", "A25", "A26"]

# ── Evaluation (same caps as V4, so dev-set numbers are comparable) ──
DEV_EVAL_CAPS = {"real": 3_000, "TTS": 1_000, "CLONE": 4_000,
                 "VC": 2_000, "CODEC": 1_000, "ADVERSARIAL": 1_000,
                 "": 1_000}
DIAG_EVAL_CAPS = {"real": 1_000, "TTS": 1_000, "CLONE": 1_000,
                  "VC": 1_000, "CODEC": 1_000, "ADVERSARIAL": 1_000,
                  "": 1_000}
EVAL_CAP_DEFAULT = 4_000
EVAL_BATCH_SIZE = 128
MIN_FAMILY_N = 200
FULL_EVAL_EPOCHS = {NUM_EPOCHS}


# ============================================================================
# 1. MODEL ARCHITECTURE
# ============================================================================
class AttentivePooling(nn.Module):
    def __init__(self, in_dim: int = 768, hidden_dim: int = 128):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.attn(x), dim=1)
        return (x * weights).sum(dim=1)


class WavLMDeepfakeDetector(nn.Module):
    def __init__(
        self,
        pretrained_model: str = "microsoft/wavlm-base-plus",
        freeze_backbone: bool = True,
        emb_dim: int = 768,
        hidden_dim: int = 128,
        num_classes: int = 2
    ):
        super().__init__()
        self.wavlm = WavLMModel.from_pretrained(pretrained_model)

        if freeze_backbone:
            self.wavlm.eval()
            for param in self.wavlm.parameters():
                param.requires_grad = False

        self.pool = AttentivePooling(in_dim=emb_dim, hidden_dim=hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x: torch.Tensor) -> dict:
        outputs = self.wavlm(x)
        hidden_states = outputs.last_hidden_state
        embedding = self.pool(hidden_states)
        logits = self.classifier(embedding)
        probs = F.softmax(logits, dim=-1)

        return {
            "logits": logits,
            "probs": probs,
            "embedding": embedding
        }


# ============================================================================
# 2. PATH RESOLUTION  (ported from model_trainer-v4.py)
# ============================================================================
def _resolve_path_column(paths, manifest_parent, base_dir):
    """Resolve every path in a manifest's `path` column to an on-disk path.

    Determines the resolution strategy once from a small sample, then applies
    it to the entire column with zero further filesystem calls. Critical for
    Kaggle where per-row os.path.exists() stalls for minutes.

    export_v4_dataset_for_kaggle.py writes `path` as "audio/<flatname>",
    relative to the export root (the manifest's grandparent directory). The
    third candidate below (`os.path.dirname(manifest_parent)`) is what resolves
    that, whether the export sits under this repo or under
    /kaggle/input/<dataset-slug>/.
    """
    sample = [p for p in paths.head(20) if p]

    if sample and all(os.path.isabs(p) for p in sample):
        return paths
    if base_dir is not None:
        return paths.map(
            lambda p: p if os.path.isabs(p) else os.path.join(base_dir, p))

    candidates = [
        lambda p: p,
        lambda p: os.path.join(manifest_parent, p),
        lambda p: os.path.join(os.path.dirname(manifest_parent), p),
    ]
    for fn in candidates:
        if sample and all(os.path.exists(fn(p)) for p in sample):
            return paths.map(
                lambda p: p if os.path.isabs(p) else fn(p))

    def _resolve_path(p):
        if os.path.isabs(p):
            return p
        if os.path.exists(p):
            return p
        for cand in (os.path.join(manifest_parent, p),
                     os.path.join(os.path.dirname(manifest_parent), p)):
            if os.path.exists(cand):
                return cand
        return p
    return paths.map(_resolve_path)


def stratified_eval_subset(df, family_caps, default_cap=EVAL_CAP_DEFAULT,
                           seed=42):
    """Cap each attack family's rows for cost-effective evaluation.

    Ported from model_trainer-v4.py verbatim. Deterministic (fixed seed) so
    every epoch scores the identical subset.
    """
    if not family_caps:
        return df.reset_index(drop=True)

    parts = []

    real = df[df["label"] == 0]
    real_cap = family_caps.get("real", default_cap)
    parts.append(real.sample(min(real_cap, len(real)), random_state=seed)
                 if len(real) > real_cap else real)

    spoof = df[df["label"] != 0]
    fam_col = (spoof["attack_type"].astype(str).str.strip()
               if "attack_type" in spoof.columns
               else pd.Series([""] * len(spoof), index=spoof.index))

    for fam, fam_rows in spoof.groupby(fam_col, sort=True):
        cap = family_caps.get(fam, default_cap)
        if len(fam_rows) <= cap:
            parts.append(fam_rows)
            continue

        if "attack_id" in fam_rows.columns:
            groups = [g for _, g in fam_rows.groupby(
                fam_rows["attack_id"].astype(str), sort=True)]
        else:
            groups = [fam_rows]

        take = {i: 0 for i in range(len(groups))}
        remaining, active = cap, list(range(len(groups)))
        while remaining > 0 and active:
            share = max(remaining // len(active), 1)
            progressed = False
            for i in list(active):
                room = len(groups[i]) - take[i]
                grant = min(share, room, remaining)
                if grant <= 0:
                    active.remove(i)
                    continue
                take[i] += grant
                remaining -= grant
                progressed = True
                if take[i] >= len(groups[i]):
                    active.remove(i)
                if remaining <= 0:
                    break
            if not progressed:
                break

        for i, g in enumerate(groups):
            if take[i] >= len(g):
                parts.append(g)
            elif take[i] > 0:
                parts.append(g.sample(take[i], random_state=seed))

    out = pd.concat(parts) if parts else df.iloc[0:0]
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def build_balanced_sampler(df, epoch_size=None):
    """Hierarchical WeightedRandomSampler, ported from model_trainer-v4.py:
    50% probability mass to Real, 50% to Spoofs (uniform over spoof generators).
    """
    is_real = (df["label"] == 0).values
    n_real = is_real.sum()
    n_spoof = len(df) - n_real

    weights = np.zeros(len(df), dtype=np.float64)

    if n_real > 0:
        weights[is_real] = 0.5 / n_real

    if n_spoof > 0:
        spoof_df = df[~is_real]
        gen_col = spoof_df["generator_id"].astype(str) if "generator_id" in spoof_df.columns \
            else spoof_df.get("attack_type", pd.Series(["unknown"] * len(spoof_df))).astype(str)

        gen_counts = gen_col.value_counts()
        n_unique_gens = len(gen_counts)

        spoof_sample_weights = gen_col.map(lambda g: 0.5 / (n_unique_gens * gen_counts[g])).values
        weights[~is_real] = spoof_sample_weights

    n = epoch_size or len(df)
    return WeightedRandomSampler(torch.from_numpy(weights), num_samples=n, replacement=True)


# ============================================================================
# 3. DATASET & AUGMENTATIONS
# ============================================================================
def apply_demo_augmentations(wav: torch.Tensor, p: float = 0.4) -> torch.Tensor:
    if torch.rand(1).item() > p:
        return wav

    aug_choice = torch.randint(0, 3, (1,)).item()
    if aug_choice == 0:
        noise_level = torch.empty(1).uniform_(0.001, 0.008).item()
        wav = wav + torch.randn_like(wav) * noise_level
    elif aug_choice == 1:
        gain = torch.empty(1).uniform_(0.6, 1.4).item()
        wav = wav * gain
    elif aug_choice == 2:
        clip_val = torch.empty(1).uniform_(0.7, 0.95).item()
        wav = torch.clamp(wav, -clip_val, clip_val)

    return wav


class AudioDeepfakeDataset(Dataset):
    """V4-manifest-compatible dataset.

    Returns (waveform, label, attack_idx, row_idx). row_idx (not generator_id --
    this model has no DA head) lets validate_epoch's aggregate_by_utterance
    collapse multiple windows of one long recording back into a single score,
    exactly like V4RawAudioDataset does.

    Eval manifests (dev/vc_dev/clone_dev) get multiple windows for anything
    longer than 2 clips (per `duration_sec`, filled by build_v4_dataset.py's
    probe_durations); training always takes one random crop per row.
    """
    def __init__(
        self,
        manifest_csv: str,
        base_dir=None,
        fraction: float = 1.0,
        train: bool = True,
        multi_window=None,
        max_windows: int = 4,
        family_caps=None,
        augment: bool = True,
    ):
        super().__init__()
        if not os.path.exists(manifest_csv):
            raise FileNotFoundError(f"Manifest not found: {manifest_csv}")

        full_df = pd.read_csv(manifest_csv, keep_default_na=False)
        manifest_parent = os.path.dirname(os.path.abspath(manifest_csv))

        full_df["path"] = _resolve_path_column(
            full_df["path"], manifest_parent, base_dir)
        if "attack_type" not in full_df.columns:
            full_df["attack_type"] = ""

        if fraction >= 1.0:
            self.df = full_df.reset_index(drop=True)
        else:
            real_df = full_df[full_df["label"] == 0]
            fake_df = full_df[full_df["label"] == 1]
            n_samples = max(
                int(min(len(real_df), len(fake_df)) * fraction), 1)
            self.df = pd.concat([
                real_df.sample(min(n_samples, len(real_df)), random_state=42),
                fake_df.sample(min(n_samples, len(fake_df)), random_state=42),
            ]).sample(frac=1.0, random_state=42).reset_index(drop=True)

        if family_caps:
            self.df = stratified_eval_subset(self.df, family_caps)

        self.train = train
        self.augment = augment and train
        self.max_windows = max_windows
        self.multi_window = (not train) if multi_window is None else multi_window
        self.sample_rate = SAMPLE_RATE
        self.target_samples = CLIP_SAMPLES

        # Expand rows into (row_index, window_index) items, same scheme as V4.
        self.items = []
        if self.multi_window and "duration_sec" in self.df.columns:
            durations = pd.to_numeric(self.df["duration_sec"], errors="coerce")
            for i, dur in enumerate(durations):
                n_win = 1
                if pd.notna(dur) and dur > 2 * (CLIP_SAMPLES / SAMPLE_RATE):
                    n_win = min(int(dur // (CLIP_SAMPLES / SAMPLE_RATE)), self.max_windows)
                self.items.extend((i, w) for w in range(max(n_win, 1)))
        else:
            self.items = [(i, 0) for i in range(len(self.df))]

    def __len__(self):
        return len(self.items)

    def _standardize(self, data: np.ndarray, sr: int, window: int = 0) -> torch.Tensor:
        wav = torch.from_numpy(np.asarray(data, dtype=np.float32))
        if wav.dim() > 1:
            wav = wav.mean(dim=-1)
        if sr != self.sample_rate:
            wav = aF.resample(wav, sr, self.sample_rate)

        n = wav.shape[0]
        if n < self.target_samples:
            return F.pad(wav, (0, self.target_samples - n))
        if n == self.target_samples:
            return wav

        if self.train:
            start = torch.randint(0, n - self.target_samples + 1, (1,)).item()
        elif n <= 2 * self.target_samples:
            start = (n - self.target_samples) // 2
        else:
            start = min(window * self.target_samples, n - self.target_samples)
        return wav[start:start + self.target_samples]

    def __getitem__(self, idx: int):
        row_idx, window = self.items[idx]
        row = self.df.iloc[row_idx]
        label = int(row["label"])

        attack_idx = ATTACK_TO_IDX.get(
            str(row.get("attack_type", "")).strip(), IGNORE_INDEX)
        if label == 0:
            attack_idx = IGNORE_INDEX

        try:
            data, sr = sf.read(row["path"], dtype="float32", always_2d=False)
            wav = self._standardize(data, sr, window)
        except Exception as e:
            print(f"[Warning] Failed to load {row['path']}: {e}")
            wav = torch.zeros(self.target_samples, dtype=torch.float32)

        if self.augment:
            wav = apply_demo_augmentations(wav)

        return wav, label, attack_idx, row_idx

    def attack_ids(self):
        """Per-item ASVspoof attack_id for per-attack EER breakdown."""
        if "attack_id" not in self.df.columns:
            return ["" for _ in self.items]
        col = self.df["attack_id"].astype(str).to_numpy()
        return [col[i] for i, _ in self.items]


# ============================================================================
# 4. METRICS  (ported from model_trainer-v4.py verbatim)
# ============================================================================
def compute_eer(labels, scores):
    """Equal Error Rate + threshold."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return float("nan"), float("nan")

    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    difference = fpr - fnr

    best_idx = np.argmin(np.abs(difference))
    optimal_threshold = float(thresholds[best_idx])
    crossing = np.where(np.diff(np.sign(difference)) != 0)[0]

    if len(crossing) == 0:
        return float((fpr[best_idx] + fnr[best_idx]) / 2.0), optimal_threshold

    i = crossing[0]
    x1, x2 = difference[i], difference[i + 1]
    y1, y2 = fpr[i], fpr[i + 1]

    if x2 == x1:
        return float((fpr[i] + fnr[i]) / 2.0), optimal_threshold

    eer = y1 + (0.0 - x1) * (y2 - y1) / (x2 - x1)
    return float(np.clip(eer, 0.0, 1.0)), optimal_threshold


def per_attack_eer(labels, scores, attacks, attack_name):
    """EER for one attack FAMILY, scored against ALL real samples."""
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    attacks = np.asarray(attacks)

    target_idx = ATTACK_TO_IDX[attack_name]
    keep = (labels == 0) | ((labels == 1) & (attacks == target_idx))
    if keep.sum() == 0 or len(np.unique(labels[keep])) < 2:
        return float("nan")
    eer, _ = compute_eer(labels[keep], scores[keep])
    return eer


def per_attack_id_eer(labels, scores, attack_ids, target_id):
    """EER for one specific ASVspoof attack ID (e.g. A13), vs all real."""
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    attack_ids = np.asarray(attack_ids, dtype=object)

    keep = (labels == 0) | ((labels == 1) & (attack_ids == target_id))
    n_spoof = int(((labels == 1) & (attack_ids == target_id)).sum())
    if n_spoof == 0 or len(np.unique(labels[keep])) < 2:
        return float("nan"), 0
    eer, _ = compute_eer(labels[keep], scores[keep])
    return eer, n_spoof


def aggregate_by_utterance(utt_ids, labels, scores, attacks, attack_ids):
    """Collapse per-window scores to ONE score per utterance (mean)."""
    order = defaultdict(list)
    for i, u in enumerate(utt_ids):
        order[u].append(i)

    out_labels, out_scores, out_attacks, out_ids = [], [], [], []
    for u, idxs in order.items():
        out_scores.append(float(np.mean([scores[i] for i in idxs])))
        out_labels.append(labels[idxs[0]])
        out_attacks.append(attacks[idxs[0]])
        out_ids.append(attack_ids[idxs[0]] if attack_ids is not None else "")
    return out_labels, out_scores, out_attacks, out_ids


# ============================================================================
# 5. INSTRUMENTATION HELPERS
# ============================================================================
def grad_norm(params):
    """L2 norm of gradients for a parameter group."""
    total = 0.0
    for p in params:
        if p.grad is not None:
            total += p.grad.data.norm(2).item() ** 2
    return total ** 0.5


# ============================================================================
# 6. TRAIN / VALIDATE
# ============================================================================
def train_epoch(model, dataloader, optimizer, scaler, scheduler, criterion, device, epoch):
    model.train()
    running_loss = 0.0
    n_batches = 0
    n_skipped = 0

    trainable_params = [p for p in model.parameters() if p.requires_grad]

    for batch_idx, (audio, labels, _attacks, _utt) in enumerate(dataloader):
        audio = audio.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=USE_AMP):
            out = model(audio)
            loss = criterion(out["logits"], labels)

        if not torch.isfinite(loss):
            n_skipped += 1
            print(f"  [warn] epoch {epoch} batch {batch_idx}: non-finite loss, batch skipped")
            continue

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        step_loss = loss.item()
        running_loss += step_loss
        n_batches += 1

        log = {
            "train/batch_loss": step_loss,
            "train/lr": optimizer.param_groups[0]["lr"],
            "epoch_progress": epoch + (batch_idx / max(len(dataloader), 1)),
        }
        if n_batches % 200 == 0:
            log["grad/trainable"] = grad_norm(trainable_params)
            emb = out["embedding"].float().detach()
            log["feat/embedding_norm"] = emb.norm(dim=-1).mean().item()
            log["feat/embedding_std"] = emb.std().item()
        wandb.log(log)

        if n_batches % 50 == 0:
            print(f"Epoch [{epoch}] Step [{n_batches}] Loss: {step_loss:.4f}")

    if n_skipped:
        print(f"  [warn] epoch {epoch}: skipped {n_skipped} non-finite batch(es)")
    return running_loss / max(n_batches, 1)


@torch.no_grad()
def validate_epoch(model, dataloader, criterion, device, attack_ids=None,
                    aggregate=False, label="val"):
    """Returns overall and per-family metrics, ported from model_trainer-v4.py."""
    model.eval()
    val_loss = 0.0
    n_batches = 0

    all_labels, all_scores = [], []
    all_attacks, all_utts = [], []

    for batch_idx, (audio, labels, attacks, utts) in enumerate(dataloader):
        audio = audio.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=USE_AMP):
            outputs = model(audio)

        loss = criterion(outputs["logits"], labels)
        if torch.isfinite(loss):
            val_loss += loss.item()
            n_batches += 1

        probs = F.softmax(outputs["logits"].float(), dim=-1)
        scores = probs[:, 1].cpu().numpy()

        all_labels.extend(labels.cpu().numpy())
        all_scores.extend(scores)
        all_attacks.extend(attacks.cpu().numpy())
        all_utts.extend(utts.cpu().numpy())

        if batch_idx % 50 == 0:
            print(f"  [{label}] batch [{batch_idx}/{len(dataloader)}]")

    avg_loss = val_loss / max(n_batches, 1)

    ids_per_item = attack_ids if attack_ids is not None else ["" for _ in all_labels]

    if aggregate:
        agg_labels, agg_scores, agg_attacks, agg_ids = aggregate_by_utterance(
            all_utts, all_labels, all_scores, all_attacks, ids_per_item)
    else:
        agg_labels, agg_scores = all_labels, all_scores
        agg_attacks, agg_ids = all_attacks, ids_per_item

    eer, thresh = compute_eer(agg_labels, agg_scores)

    metrics = {
        "val_loss": avg_loss,
        "ce_eer": eer,
        "ce_thresh": thresh,
        "n_windows": len(all_labels),
        "n_utterances": len(agg_labels),
    }

    labels_np = np.asarray(agg_labels)
    attacks_np = np.asarray(agg_attacks)

    for name in ATTACK_CLASSES:
        idx = ATTACK_TO_IDX[name]
        present = int(((labels_np == 1) & (attacks_np == idx)).sum())
        metrics[f"{name.lower()}_n"] = present
        metrics[f"{name.lower()}_eer"] = (
            per_attack_eer(agg_labels, agg_scores, agg_attacks, name)
            if present else float("nan"))

    metrics["per_attack"] = {}
    for aid in REPORT_ATTACK_IDS:
        eer_val, n = per_attack_id_eer(agg_labels, agg_scores, agg_ids, aid)
        if n:
            metrics["per_attack"][aid] = {"eer": eer_val, "n": n}

    return metrics


def print_dashboard(epoch, train_loss, m, vc_dev=None, clone_dev=None):
    """Per-epoch dashboard, ported from model_trainer-v4.py verbatim."""
    print(f"\n{'=' * 68}")
    print(f"Epoch {epoch} Summary")
    print(f"{'=' * 68}")
    print(f"Train Loss: {train_loss:.4f} | Val Loss: {m['val_loss']:.4f}")

    fam_eers = [m[f"{n.lower()}_eer"] for n in TRAINED_ATTACK_CLASSES
                if m.get(f"{n.lower()}_n", 0) >= MIN_FAMILY_N
                and not np.isnan(m[f"{n.lower()}_eer"])]
    if fam_eers:
        print(f"Macro-EER:      {np.mean(fam_eers) * 100:.2f}%  "
              f"(mean over {len(fam_eers)} families)")
    print(f"Overall CE-EER: {m['ce_eer'] * 100:.2f}%  (thr {m['ce_thresh']:.4f})")
    if m.get("n_windows") != m.get("n_utterances"):
        print(f"  ({m['n_windows']:,} windows aggregated to {m['n_utterances']:,} utterances)")

    print("\n  Per-family EER:")
    for name in ATTACK_CLASSES:
        key = name.lower()
        n = m[f"{key}_n"]
        if n == 0:
            note = " (eval-only class, never trained)" if name == "ADVERSARIAL" else ""
            print(f"    {name:<12}: n/a{note}")
            continue
        print(f"    {name:<12}: EER {m[f'{key}_eer'] * 100:6.2f}%   n={n:<7}")

    if m.get("per_attack"):
        print("\n  Per-attack-ID EER (VC generalization):")
        for aid, info in sorted(m["per_attack"].items()):
            print(f"    {aid:<5}: EER {info['eer'] * 100:6.2f}%   n={info['n']:,}")

    if vc_dev is not None or clone_dev is not None:
        print("\n  Diagnostic sets:")
        if clone_dev is not None:
            print(f"    CLONE-DEV      : EER {clone_dev['ce_eer'] * 100:6.2f}%")
        if vc_dev is not None:
            print(f"    VC-DEV         : EER {vc_dev['ce_eer'] * 100:6.2f}%   "
                  f"(unseen speakers, SEEN generators)")
    print(f"{'=' * 68}\n")


# ============================================================================
# 7. CHECKPOINTING  (ported from model_trainer-v4.py)
# ============================================================================
def collect_trainable_state(model):
    """State dict of trainable parameters plus buffers of trainable modules.

    Keeps the checkpoint to the ~pooling+classifier head instead of the frozen
    ~94M-parameter WavLM backbone, which is re-loaded from the pretrained
    checkpoint on inference anyway.
    """
    named_params = dict(model.named_parameters())
    state = {
        k: v for k, v in model.state_dict().items()
        if k in named_params and named_params[k].requires_grad
    }

    trainable_modules = {
        name for name, mod in model.named_modules()
        if any(p.requires_grad for p in mod.parameters(recurse=False))
    }
    for name, buf in model.named_buffers():
        parent = name.rsplit(".", 1)[0] if "." in name else ""
        if parent in trainable_modules:
            state[name] = buf
    return state


# ============================================================================
# 8. TRAINING PIPELINE
# ============================================================================
def run_training_pipeline():
    device = DEVICE
    print(f"Initializing WavLMDeepfakeDetector (basic-v1) on {device} ...")

    if not os.path.exists(TRAIN_MANIFEST):
        raise FileNotFoundError(f"{TRAIN_MANIFEST} not found. Run "
                                 "export_v4_dataset_for_kaggle.py first.")

    model = WavLMDeepfakeDetector(freeze_backbone=True).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Model loaded: {n_trainable:,} trainable / {n_total:,} total parameters")

    wandb.init(
        project=WANDB_PROJECT,
        name=WANDB_RUN_NAME,
        config={
            "num_epochs": NUM_EPOCHS, "batch_size": BATCH_SIZE, "use_amp": USE_AMP,
            "architecture": "WavLM(frozen)+AttentivePool -> Classifier(2)",
            "pretrained_model": "microsoft/wavlm-base-plus",
            "freeze_backbone": True,
            "sample_rate": SAMPLE_RATE, "clip_samples": CLIP_SAMPLES,
            "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
            "trainable_params": n_trainable, "total_params": n_total,
        },
    )

    criterion = nn.CrossEntropyLoss().to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    optimizer = torch.optim.AdamW(trainable_params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    # --- Eval loaders (same capped/full split as V4) ---
    def _loader(path, fraction=1.0, caps=None):
        if not os.path.exists(path):
            return None, None
        ds = AudioDeepfakeDataset(path, fraction=fraction, train=False,
                                   family_caps=caps, augment=False)
        return ds, DataLoader(
            ds, batch_size=EVAL_BATCH_SIZE, shuffle=False,
            num_workers=NUM_WORKERS, pin_memory=True,
            persistent_workers=NUM_WORKERS > 0,
            prefetch_factor=4 if NUM_WORKERS > 0 else None)

    val_dataset, val_loader = _loader(VAL_MANIFEST, caps=DEV_EVAL_CAPS)
    if val_loader is None:
        raise FileNotFoundError(f"{VAL_MANIFEST} not found.")
    val_ids = val_dataset.attack_ids()
    print(f"Validation set: {len(val_dataset):,} windows")

    vc_dev_ds, vc_dev_loader = _loader(VC_DEV_MANIFEST, caps=DIAG_EVAL_CAPS)
    clone_dev_ds, clone_dev_loader = _loader(CLONE_DEV_MANIFEST, caps=DIAG_EVAL_CAPS)
    if vc_dev_loader is not None:
        print(f"VC-dev set:     {len(vc_dev_ds):,} windows")
    if clone_dev_loader is not None:
        print(f"Clone-dev set:  {len(clone_dev_ds):,} windows")

    # --- Training dataset + balanced sampler ---
    train_dataset = AudioDeepfakeDataset(TRAIN_MANIFEST, train=True, augment=True)
    sampler = build_balanced_sampler(train_dataset.df)
    print(f"Training set: {len(train_dataset):,} samples")

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, sampler=sampler,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)

    # --- Warmup + cosine LR schedule (same shape as V4) ---
    total_steps = NUM_EPOCHS * max(len(train_loader), 1)
    warmup_steps = int(0.05 * total_steps)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(1e-6 / LEARNING_RATE, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_macro_eer = float("inf")
    patience_counter = 0

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch} | Training samples: {len(train_dataset):,}")
        t_epoch = time.perf_counter()

        t0 = time.perf_counter()
        train_loss = train_epoch(model, train_loader, optimizer, scaler, scheduler,
                                  criterion, device, epoch)
        t_train = time.perf_counter() - t0

        t0 = time.perf_counter()
        m = validate_epoch(model, val_loader, criterion, device,
                            attack_ids=val_ids, aggregate=True, label="dev")
        t_dev = time.perf_counter() - t0

        t0 = time.perf_counter()
        vc_dev_m = (validate_epoch(model, vc_dev_loader, criterion, device,
                                    aggregate=True, label="vc_dev")
                    if vc_dev_loader is not None else None)
        t_vc = time.perf_counter() - t0

        t0 = time.perf_counter()
        clone_dev_m = (validate_epoch(model, clone_dev_loader, criterion, device,
                                       aggregate=True, label="clone_dev")
                       if clone_dev_loader is not None else None)
        t_clone = time.perf_counter() - t0

        t_total = time.perf_counter() - t_epoch

        print_dashboard(epoch, train_loss, m, vc_dev=vc_dev_m, clone_dev=clone_dev_m)
        print(f"  Timing: train {t_train:.1f}s | dev {t_dev:.1f}s | "
              f"vc_dev {t_vc:.1f}s | clone_dev {t_clone:.1f}s | epoch {t_total:.1f}s")

        # --- Checkpoint selection: macro-EER with VC constraint (same as V4) ---
        fam_eers = {
            n: m[f"{n.lower()}_eer"]
            for n in TRAINED_ATTACK_CLASSES
            if m.get(f"{n.lower()}_n", 0) >= MIN_FAMILY_N
            and not np.isnan(m[f"{n.lower()}_eer"])
        }
        macro_eer = float(np.mean(list(fam_eers.values()))) if fam_eers else float("nan")

        vc_eer = fam_eers.get("VC", float("nan"))
        other_eers = [v for k, v in fam_eers.items() if k != "VC"]
        vc_constraint_ok = True
        if other_eers and not np.isnan(vc_eer):
            worst_other = max(other_eers)
            if worst_other > 0 and vc_eer > 2 * worst_other:
                vc_constraint_ok = False
                print(f"  [warn] VC-EER ({vc_eer*100:.1f}%) > 2x worst other "
                      f"({worst_other*100:.1f}%) - checkpoint skipped")

        log = {
            "epoch": epoch, "train/epoch_loss": train_loss,
            "time/train_sec": t_train, "time/dev_sec": t_dev,
            "time/epoch_sec": t_total,
            "val/macro_eer": macro_eer,
            "val/epoch_loss": m["val_loss"],
            "val/ce_eer": m["ce_eer"],
            "val/ce_threshold": m["ce_thresh"],
        }
        for name in ATTACK_CLASSES:
            key = name.lower()
            log[f"val/{key}_eer"] = m[f"{key}_eer"]
        for aid, info in m.get("per_attack", {}).items():
            log[f"val/attack_{aid}_eer"] = info["eer"]
        if vc_dev_m is not None:
            log["val/vc_dev_eer"] = vc_dev_m["ce_eer"]
        if clone_dev_m is not None:
            log["val/clone_dev_eer"] = clone_dev_m["ce_eer"]
        wandb.log(log)

        # --- Save checkpoint ---
        if np.isnan(macro_eer):
            print("Warning: selection metric is NaN, skipping.")
        elif macro_eer < best_macro_eer and vc_constraint_ok:
            best_macro_eer = macro_eer
            patience_counter = 0
            print(f"New best macro-EER: {macro_eer * 100:.2f}%. Saving checkpoint...")

            checkpoint = {
                "epoch": epoch,
                "model_config": {
                    "wavlm_pretrained": "microsoft/wavlm-base-plus",
                    "freeze_backbone": True,
                    "emb_dim": 768, "hidden_dim": 128, "num_classes": 2,
                    "sample_rate": SAMPLE_RATE, "clip_samples": CLIP_SAMPLES,
                    "attack_classes": ATTACK_CLASSES,
                    "label_map": {0: "bonafide_real", 1: "spoofed_fake"},
                },
                "model_state_dict": collect_trainable_state(model),
                "ce_optimal_threshold": m["ce_thresh"],
                "val_metrics": {k: float(v) for k, v in m.items()
                                if isinstance(v, (int, float))},
                "vc_dev_eer": float(vc_dev_m["ce_eer"]) if vc_dev_m else None,
                "clone_dev_eer": float(clone_dev_m["ce_eer"]) if clone_dev_m else None,
                "per_attack_eer": m.get("per_attack", {}),
                "selection_metric": "macro-EER",
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
            }
            torch.save(checkpoint, OUTPUT_CHECKPOINT)

            artifact = wandb.Artifact(
                name="detector-best-basic-v1", type="model",
                description=f"Best basic-v1 (Epoch {epoch}, macro-EER)",
                metadata={"epoch": epoch, "macro_eer": macro_eer,
                          "ce_eer": m["ce_eer"], "vc_eer": fam_eers.get("VC", float("nan"))},
            )
            artifact.add_file(OUTPUT_CHECKPOINT)
            wandb.log_artifact(artifact)
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"\nEarly stopping: no improvement for {EARLY_STOP_PATIENCE} epochs.")
                break

        # --- Full uncapped eval at the end ---
        if epoch in FULL_EVAL_EPOCHS:
            print(f"\n{'=' * 68}\nFinal uncapped evaluation\n{'=' * 68}")
            full_ds, full_loader = _loader(VAL_MANIFEST, caps=None)
            full_vc_ds, full_vc_loader = _loader(VC_DEV_MANIFEST, caps=None)
            full_clone_ds, full_clone_loader = _loader(CLONE_DEV_MANIFEST, caps=None)

            fm = validate_epoch(model, full_loader, criterion, device,
                                 attack_ids=full_ds.attack_ids(), aggregate=True,
                                 label="dev-full")
            fvc = (validate_epoch(model, full_vc_loader, criterion, device,
                                   aggregate=True, label="vc_dev-full")
                   if full_vc_loader is not None else None)
            fcl = (validate_epoch(model, full_clone_loader, criterion, device,
                                   aggregate=True, label="clone_dev-full")
                   if full_clone_loader is not None else None)

            print_dashboard(epoch, train_loss, fm, vc_dev=fvc, clone_dev=fcl)

    print("\nTraining complete.")
    wandb.finish()


# ============================================================================
# 9. INFERENCE UTILITY
# ============================================================================
def predict_audio_file(audio_path: str, model_path: str = OUTPUT_CHECKPOINT, threshold: float = 0.5):
    """Classify a single audio file directly in a notebook cell."""
    model = WavLMDeepfakeDetector(freeze_backbone=True)
    checkpoint = torch.load(model_path, map_location=DEVICE)
    # strict=False: the checkpoint holds only the trainable head (pool +
    # classifier); the frozen WavLM backbone already loaded pretrained weights.
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.to(DEVICE)
    model.eval()

    data, sr = sf.read(audio_path, dtype="float32", always_2d=False)
    wav = torch.from_numpy(data)
    if wav.dim() > 1:
        wav = wav.mean(dim=-1)
    if sr != SAMPLE_RATE:
        wav = aF.resample(wav, sr, SAMPLE_RATE)

    if wav.shape[0] < CLIP_SAMPLES:
        wav = F.pad(wav, (0, CLIP_SAMPLES - wav.shape[0]))
    else:
        start = (wav.shape[0] - CLIP_SAMPLES) // 2
        wav = wav[start:start + CLIP_SAMPLES]

    wav = wav.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        out = model(wav)
        fake_prob = out["probs"][0, 1].item()
        real_prob = out["probs"][0, 0].item()

    is_fake = fake_prob >= threshold
    verdict = "FAKE / SYNTHETIC" if is_fake else "REAL / BONAFIDE"

    print("\n" + "=" * 45)
    print(f"File: {os.path.basename(audio_path)}")
    print(f"Verdict: {verdict}")
    print(f"Fake Probability: {fake_prob * 100:.2f}%")
    print(f"Real Probability: {real_prob * 100:.2f}%")
    print("=" * 45 + "\n")

    return {"verdict": verdict, "fake_prob": fake_prob, "real_prob": real_prob}


# ============================================================================
# RUN TRAINING
# ============================================================================
# Uncomment to run once TRAIN_MANIFEST / VAL_MANIFEST etc. point at real data:
# run_training_pipeline()
