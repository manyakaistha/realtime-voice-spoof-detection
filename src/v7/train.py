"""Train V7 on ASVspoof5 train and select by robust dev minDCF.

The eval partition is not used during training or model selection.
"""

import math
import os
import time

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import (
    wandb, TRAIN_MANIFEST, VAL_MANIFEST, OUTPUT_CHECKPOINT, NUM_EPOCHS, BATCH_SIZE,
    GRAD_ACCUM_STEPS, NUM_WORKERS, USE_AMP, EARLY_STOP_PATIENCE, SAMPLE_RATE,
    CLIP_SAMPLES, EVAL_BATCH_SIZE, MIN_ATTACK_N, IGNORE_INDEX,
    DA_ENABLED, DA_LAMBDA, DA_RAMP_EPOCHS, TRAIN_ATTACKS, FAMILY_CLASSES,
    LR_LORA, LR_SSL_HEAD, LR_BRANCHES, LR_CLASSIFIER, LR_DA_HEAD, WEIGHT_DECAY,
    WANDB_PROJECT, WANDB_RUN_NAME, WANDB_ENTITY, WAVLM_PRETRAINED, LORA_R, LORA_ALPHA,
    LORA_TARGET_MODULES, LORA_LAYERS, CROSS_ATTN_HEADS, GAT_HIDDEN,
    EMBEDDING_DIM, RAW_DIM, MEL_DIM, AUG_NOISE_P, AUG_GAIN_P, AUG_CODEC_P,
)
from model import DeepfakeDetector, compute_losses, compute_da_loss
from dataset import AudioDataset, build_sampler, CODEC_AUG_MODE
from metrics import (
    compute_eer, compute_min_dcf, breakdown, per_family_eer, aggregate_by_utterance, grad_norm,
    robust_selection_score,
)


def collect_trainable_state(model):
    """Trainable params + their buffers only, so the frozen WavLM backbone isn't saved."""
    named_params = dict(model.named_parameters())
    state = {k: v for k, v in model.state_dict().items()
             if k in named_params and named_params[k].requires_grad}

    trainable_modules = {name for name, mod in model.named_modules()
                         if any(p.requires_grad for p in mod.parameters(recurse=False))}
    for name, buf in model.named_buffers():
        parent = name.rsplit(".", 1)[0] if "." in name else ""
        if parent in trainable_modules:
            state[name] = buf
    return state


def train_epoch(model, dataloader, optimizer, scaler, scheduler, ce_criterion,
                device, epoch, clip_params, param_groups_for_logging):
    model.train()
    running_loss, n_batches, n_skipped = 0.0, 0, 0

    # DA alpha ramps 0 -> 1 across DA_RAMP_EPOCHS, advanced per OPTIMIZER STEP.
    # Stepping per epoch instead would start the very first batch at ~93% strength,
    # putting near-full adversarial pressure on a randomly-initialized embedding --
    # which is the thing the ramp exists to prevent.
    steps_per_epoch = max(len(dataloader) // GRAD_ACCUM_STEPS, 1)
    ramp_total = max(DA_RAMP_EPOCHS * steps_per_epoch, 1)
    step_offset = (epoch - 1) * steps_per_epoch

    accum_loss = torch.tensor(0.0, device=device)
    accum_parts = {"ce": 0.0, "da": 0.0}
    accum_count, da_alpha = 0, 0.0

    for batch_idx, (audio, labels, da_targets, _row) in enumerate(dataloader):
        audio = audio.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        da_targets = da_targets.to(device, non_blocking=True)

        # The head is absent in the default V7 run. Keep alpha at zero so the
        # logs reflect the effective objective, not an unused schedule.
        if model.da_head is not None and DA_LAMBDA > 0:
            progress = min((step_offset + n_batches) / ramp_total, 1.0)
            da_alpha = 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0
        else:
            da_alpha = 0.0
        model.da_alpha = da_alpha

        with torch.amp.autocast('cuda', enabled=USE_AMP):
            outputs = model(audio)
            loss, parts = compute_losses(outputs, labels, da_targets, ce_criterion)
            loss = loss / GRAD_ACCUM_STEPS

        if not torch.isfinite(loss):
            n_skipped += 1
            print(f"  [warn] epoch {epoch} batch {batch_idx}: non-finite loss, skipped")
            continue

        scaler.scale(loss).backward()
        accum_loss += loss.detach()
        accum_parts["ce"] += parts["ce"].item() / GRAD_ACCUM_STEPS
        accum_parts["da"] += parts["da"].item() / GRAD_ACCUM_STEPS
        accum_count += 1

        if accum_count % GRAD_ACCUM_STEPS == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(clip_params, max_norm=1.0)
            next_step = n_batches + 1
            grad_values = ({name: grad_norm(params)
                            for name, params in param_groups_for_logging.items()}
                           if next_step % 200 == 0 else {})
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            step_loss = accum_loss.item()
            running_loss += step_loss
            n_batches += 1

            log = {
                "train/batch_total_loss": step_loss,
                "train/batch_ce_loss": accum_parts["ce"],
                "train/batch_da_loss": accum_parts["da"],
                "train/da_alpha": da_alpha,
                "train/lr_lora": optimizer.param_groups[0]['lr'],
                "epoch_progress": epoch + (batch_idx / max(len(dataloader), 1)),
            }
            if n_batches % 200 == 0:
                for name, value in grad_values.items():
                    log[f"grad/{name}"] = value
                emb = outputs["embedding"].float().detach()
                log["feat/embedding_norm"] = emb.norm(dim=-1).mean().item()
                log["feat/embedding_std"] = emb.std().item()
                # Attack-discrimination accuracy is the diagnostic that says whether
                # the adversarial head is doing its job: it should FALL toward chance
                # (1/8) as the embedding becomes attack-invariant.
                if outputs["da_logits"] is not None:
                    valid = da_targets != IGNORE_INDEX
                    if valid.any():
                        pred = outputs["da_logits"][valid].argmax(-1)
                        acc = (pred == da_targets[valid]).float().mean().item()
                        log["da/attack_acc"] = acc
                        log["da/attack_confusion"] = 1.0 - acc
            wandb.log(log)

            if n_batches % 50 == 0:
                da_text = (f"DA {accum_parts['da']:.4f}, alpha {da_alpha:.3f}"
                           if model.da_head is not None else "DA disabled")
                print(f"Epoch [{epoch}] Step [{n_batches}] Loss: {step_loss:.4f} "
                      f"(CE {accum_parts['ce']:.4f}, {da_text})")

            accum_loss = torch.tensor(0.0, device=device)
            accum_parts = {"ce": 0.0, "da": 0.0}

    if n_skipped:
        print(f"  [warn] epoch {epoch}: skipped {n_skipped} non-finite batch(es)")
    return running_loss / max(n_batches, 1)


def validate_epoch(model, dataloader, ce_criterion, device, attack_ids,
                   aggregate=True, label="dev"):
    """Pooled EER plus per-attack and per-family breakdowns."""
    model.eval()
    val_loss, n_batches = 0.0, 0
    all_labels, all_scores, all_rows = [], [], []

    with torch.no_grad():
        for batch_idx, (audio, labels, _da, rows) in enumerate(dataloader):
            audio = audio.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast('cuda', enabled=USE_AMP):
                outputs = model(audio)

            ce_loss = ce_criterion(outputs["logits"], labels)
            if torch.isfinite(ce_loss):
                val_loss += ce_loss.item()
                n_batches += 1

            probs = F.softmax(outputs["logits"].float(), dim=-1)
            all_labels.extend(labels.cpu().numpy())
            all_scores.extend(probs[:, 1].cpu().numpy())
            all_rows.extend(rows.cpu().numpy())

            if batch_idx % 50 == 0:
                print(f"  [{label}] batch [{batch_idx}/{len(dataloader)}]")

    if aggregate:
        agg_labels, agg_scores, agg_attacks = aggregate_by_utterance(
            all_rows, all_labels, all_scores, attack_ids)
    else:
        agg_labels, agg_scores, agg_attacks = all_labels, all_scores, attack_ids

    eer, thresh = compute_eer(agg_labels, agg_scores)
    min_dcf, dcf_thresh = compute_min_dcf(agg_labels, agg_scores)
    metrics = {
        "val_loss": val_loss / max(n_batches, 1),
        "eer": eer, "threshold": thresh,
        "min_dcf": min_dcf, "dcf_threshold": dcf_thresh,
        "n_windows": len(all_labels), "n_utterances": len(agg_labels),
        "per_attack": breakdown(agg_labels, agg_scores, agg_attacks, min_n=1),
        "per_family": {},
    }
    for fam in FAMILY_CLASSES:
        fam_eer, n = per_family_eer(agg_labels, agg_scores, agg_attacks, fam)
        if n:
            metrics["per_family"][fam] = {"eer": fam_eer, "n": n}
    return metrics


def print_dashboard(epoch, train_loss, m):
    print(f"\n{'=' * 70}\nEpoch {epoch} Summary\n{'=' * 70}")
    print(f"Train Loss: {train_loss:.4f} | Val Loss: {m['val_loss']:.4f}")
    print(f"Pooled dev EER: {m['eer'] * 100:.2f}%  (thr {m['threshold']:.4f})")
    print(f"Pooled dev minDCF: {m['min_dcf']:.4f}  (thr {m['dcf_threshold']:.4f})")
    print(f"Robust selection score: {robust_selection_score(m['min_dcf'], m['per_attack']):.4f}")
    if m["n_windows"] != m["n_utterances"]:
        print(f"  ({m['n_windows']:,} windows aggregated to {m['n_utterances']:,} utterances)")

    if m["per_attack"]:
        print("\n  Per-attack EER (all UNSEEN in training):")
        for atk, info in sorted(m["per_attack"].items()):
            flag = "  [thin]" if info["n"] < MIN_ATTACK_N else ""
            print(f"    {atk:<5}: EER {info['eer'] * 100:6.2f}%  "
                  f"minDCF {info['min_dcf']:.4f}  n={info['n']:<6}{flag}")
        eers = [i["eer"] for i in m["per_attack"].values() if not np.isnan(i["eer"])]
        if eers:
            print(f"    {'worst':<5}: EER {max(eers) * 100:6.2f}%   "
                  f"(spread {min(eers) * 100:.2f}-{max(eers) * 100:.2f}%)")

    if m["per_family"]:
        print("\n  Per-family EER:")
        for fam, info in sorted(m["per_family"].items()):
            print(f"    {fam:<12}: EER {info['eer'] * 100:6.2f}%   n={info['n']:,}")
    print(f"{'=' * 70}\n")


def build_optimizer(model):
    """Per-branch learning rates (LoRA lowest, classifier/DA head highest)."""
    groups = {k: [] for k in ["lora", "ssl", "raw", "mel", "cls", "da", "other"]}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "wavlm" in name and "lora" in name:
            groups["lora"].append(param)
        elif "wavlm" in name:
            groups["ssl"].append(param)
        elif "raw_branch" in name or "sinc" in name:
            groups["raw"].append(param)
        elif "mel_branch" in name:
            groups["mel"].append(param)
        elif "classifier" in name:
            groups["cls"].append(param)
        elif "da_head" in name:
            groups["da"].append(param)
        else:
            groups["other"].append(param)

    def split_decay(params, lr, name):
        decay = [p for p in params if p.ndim > 1]
        no_decay = [p for p in params if p.ndim <= 1]
        out = []
        if decay:
            out.append({"params": decay, "lr": lr, "weight_decay": WEIGHT_DECAY, "name": name})
        if no_decay:
            out.append({"params": no_decay, "lr": lr, "weight_decay": 0.0, "name": f"{name}_nodecay"})
        return out

    opt_groups = []
    for key, lr in [("lora", LR_LORA), ("ssl", LR_SSL_HEAD), ("raw", LR_BRANCHES),
                    ("mel", LR_BRANCHES), ("cls", LR_CLASSIFIER), ("da", LR_DA_HEAD),
                    ("other", LR_CLASSIFIER)]:
        opt_groups += split_decay(groups[key], lr, key)

    logging_groups = {"wavlm_lora": groups["lora"], "raw_branch": groups["raw"],
                      "mel_branch": groups["mel"], "classifier": groups["cls"]}
    if groups["da"]:
        logging_groups["da_head"] = groups["da"]
    return torch.optim.AdamW(opt_groups), logging_groups


class _NoOpWandb:
    """Stand-in used when W&B is unavailable, so logging can never kill a run."""
    def __getattr__(self, name):
        return lambda *a, **k: None
    class Artifact:
        def __init__(self, *a, **k): pass
        def add_file(self, *a, **k): pass


def _init_wandb(cfg):
    """Start W&B, falling back to disabled mode and then to a no-op stub.

    Without credentials (or offline) init() raises, and because every later
    wandb.log() would raise too, an unconfigured logger would otherwise take the
    whole training run down with it.
    """
    global wandb
    try:
        wandb.init(project=WANDB_PROJECT, entity=WANDB_ENTITY, name=WANDB_RUN_NAME, config=cfg)
        return
    except Exception as e:
        print(f"  [warn] W&B unavailable ({type(e).__name__}: {e}); continuing without it.")
    try:
        wandb.init(mode="disabled")
    except Exception:
        wandb = _NoOpWandb()


def _wandb_config(n_attacks, trainable):
    return {
        "num_epochs": NUM_EPOCHS, "batch_size": BATCH_SIZE,
        "grad_accum": GRAD_ACCUM_STEPS, "use_amp": USE_AMP,
        "objective": "generalize from ASVspoof5 A01-A08 to unseen A09-A32",
        "architecture": "WavLM(LoRA)+LogMel+SincRaw -> BiCrossAttn -> temporal/spectral HeteroGAT(160)",
        "corpus": "ASVspoof5 only", "train_attacks": TRAIN_ATTACKS,
        "da_enabled": DA_ENABLED, "da_lambda": DA_LAMBDA,
        "da_ramp_epochs": DA_RAMP_EPOCHS, "n_attacks": n_attacks,
        "codec_augmentation": CODEC_AUG_MODE,
        "lora_r": LORA_R, "lora_alpha": LORA_ALPHA, "lora_layers": LORA_LAYERS,
        "cross_attn_heads": CROSS_ATTN_HEADS, "gat_hidden": GAT_HIDDEN,
        "embedding_dim": EMBEDDING_DIM, "sample_rate": SAMPLE_RATE,
        "augmentation": {"noise_p": AUG_NOISE_P, "gain_p": AUG_GAIN_P, "codec_p": AUG_CODEC_P},
        "lr": {"lora": LR_LORA, "ssl_head": LR_SSL_HEAD, "branches": LR_BRANCHES,
               "classifier": LR_CLASSIFIER, "da_head": LR_DA_HEAD},
        "trainable_params": trainable,
    }


def run_training_pipeline():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Initializing V7 ASVspoof5 detector on {device} ...")
    print(f"Channel/codec augmentation: {CODEC_AUG_MODE}")
    torch.backends.cudnn.benchmark = True

    if not os.path.exists(TRAIN_MANIFEST):
        raise FileNotFoundError(f"{TRAIN_MANIFEST} not found. Run build_dataset.py first.")

    train_dataset = AudioDataset(TRAIN_MANIFEST, train=True, augment=True)
    n_attacks = train_dataset.n_train_attacks() if DA_ENABLED else 0
    print(f"Training set: {len(train_dataset):,} clips; "
          f"DA head {'enabled' if n_attacks > 1 else 'disabled'}")
    if DA_ENABLED and n_attacks < 2:
        print("  [warn] fewer than 2 training attacks present -- DA head disabled")

    model = DeepfakeDetector(n_attacks=n_attacks).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Model loaded: {trainable:,} trainable / {total:,} total parameters")

    atk_mix = train_dataset.df[train_dataset.df["label"] == 1]["attack_id"].value_counts()
    for atk, n in atk_mix.sort_index().items():
        print(f"    {atk:<5} {n:>7,}")

    _init_wandb(_wandb_config(n_attacks, trainable))

    ce_criterion = nn.CrossEntropyLoss().to(device)
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
    optimizer, logging_groups = build_optimizer(model)
    clip_params = [p for p in model.parameters() if p.requires_grad]

    sampler = build_sampler(train_dataset.df)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)

    val_dataset = AudioDataset(VAL_MANIFEST, train=False, augment=False)
    val_loader = DataLoader(val_dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True)
    val_attacks = val_dataset.attack_ids()
    print(f"Dev set: {len(val_dataset):,} windows over "
          f"{val_dataset.df['speaker_id'].nunique()} unseen speakers")

    total_steps = NUM_EPOCHS * (len(train_dataset) // (BATCH_SIZE * GRAD_ACCUM_STEPS))
    warmup_steps = int(0.05 * total_steps)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(1e-6 / LR_CLASSIFIER, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_eer = float("inf")
    best_score = float("inf")
    patience_counter = 0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch} | Training clips: {len(train_dataset):,}")
        t_epoch = time.perf_counter()

        t0 = time.perf_counter()
        train_loss = train_epoch(model, train_loader, optimizer, scaler, scheduler,
                                 ce_criterion, device, epoch, clip_params, logging_groups)
        t_train = time.perf_counter() - t0

        t0 = time.perf_counter()
        m = validate_epoch(model, val_loader, ce_criterion, device, val_attacks, label="dev")
        t_dev = time.perf_counter() - t0
        t_total = time.perf_counter() - t_epoch

        print_dashboard(epoch, train_loss, m)
        print(f"  Timing: train {t_train:.1f}s | dev {t_dev:.1f}s | epoch {t_total:.1f}s")

        log = {
            "epoch": epoch, "train/epoch_loss": train_loss,
            "time/train_sec": t_train, "time/dev_sec": t_dev, "time/epoch_sec": t_total,
            "val/epoch_loss": m["val_loss"], "val/eer": m["eer"],
            "val/threshold": m["threshold"],
            "val/min_dcf": m["min_dcf"],
            "val/robust_selection_score": robust_selection_score(m["min_dcf"], m["per_attack"]),
        }
        for atk, info in m["per_attack"].items():
            log[f"val/attack_{atk}_eer"] = info["eer"]
            log[f"val/attack_{atk}_min_dcf"] = info["min_dcf"]
        for fam, info in m["per_family"].items():
            log[f"val/family_{fam.lower()}_eer"] = info["eer"]
        eers = [i["eer"] for i in m["per_attack"].values() if not np.isnan(i["eer"])]
        if eers:
            log["val/worst_attack_eer"] = max(eers)
        wandb.log(log)

        selection_score = robust_selection_score(m["min_dcf"], m["per_attack"])
        if np.isnan(selection_score):
            print("Warning: selection metric is NaN, skipping.")
        elif selection_score < best_score:
            best_score = selection_score
            best_eer = m["eer"]
            patience_counter = 0
            print(f"New best robust score: {best_score:.4f} "
                  f"(pooled EER {best_eer * 100:.2f}%). Saving checkpoint ...")

            checkpoint = {
                "epoch": epoch,
                "model_config": {
                    "wavlm_pretrained": WAVLM_PRETRAINED, "lora_r": LORA_R,
                    "lora_alpha": LORA_ALPHA, "lora_target_modules": LORA_TARGET_MODULES,
                    "lora_layers": LORA_LAYERS, "cross_attn_heads": CROSS_ATTN_HEADS,
                    "gat_hidden": GAT_HIDDEN, "embedding_dim": EMBEDDING_DIM,
                    "raw_dim": RAW_DIM, "mel_dim": MEL_DIM, "n_attacks": n_attacks,
                    "da_lambda": DA_LAMBDA if DA_ENABLED else 0.0,
                    "sample_rate": SAMPLE_RATE, "clip_samples": CLIP_SAMPLES,
                    "label_map": {0: "bonafide_real", 1: "spoofed_fake"},
                },
                "model_state_dict": collect_trainable_state(model),
                "ce_optimal_threshold": m["threshold"],
                "dev_min_dcf": m["min_dcf"],
                "dcf_optimal_threshold": m["dcf_threshold"],
                "dev_eer": m["eer"],
                "dev_robust_selection_score": selection_score,
                "dev_per_attack_eer": m["per_attack"],
                "dev_per_family_eer": m["per_family"],
                "selection_metric": "0.5 pooled + 0.5 worst attack dev minDCF (A09-A16)",
                "corpus": "ASVspoof5 only",
                "train_attacks": TRAIN_ATTACKS,
                "codec_augmentation": CODEC_AUG_MODE,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
            }
            torch.save(checkpoint, OUTPUT_CHECKPOINT)

            artifact = wandb.Artifact(
                name="detector-best-v7", type="model",
                description=f"Best V7 ASVspoof5 detector (Epoch {epoch})",
                metadata={"epoch": epoch, "dev_eer": m["eer"]},
            )
            artifact.add_file(OUTPUT_CHECKPOINT)
            wandb.log_artifact(artifact)
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"\nEarly stopping: no improvement for {EARLY_STOP_PATIENCE} epochs.")
                break

    print("\nTraining complete.")
    print(f"Best dev EER (A09-A16, unseen attacks/speakers): {best_eer * 100:.2f}% "
          f"-> {OUTPUT_CHECKPOINT}")
    print("Run evaluate.py to score the held-out eval partition (A17-A32). That set has")
    print("not been read during training and should be scored exactly once.")
    wandb.finish()


if __name__ == "__main__":
    run_training_pipeline()
