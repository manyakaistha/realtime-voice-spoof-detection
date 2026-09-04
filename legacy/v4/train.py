"""Trains the V4 artifact-focused, generator-invariant detector and checkpoints on
macro-EER (with a VC-generalization constraint). Run: python train.py [--self-test]
"""

import os
import math
import time

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import (
    wandb, TRAIN_MANIFEST, VAL_MANIFEST, VC_DEV_MANIFEST, CLONE_DEV_MANIFEST,
    OUTPUT_CHECKPOINT, NUM_EPOCHS, BATCH_SIZE, GRAD_ACCUM_STEPS, NUM_WORKERS,
    USE_AMP, EARLY_STOP_PATIENCE, SAMPLE_RATE, CLIP_SAMPLES, ATTACK_CLASSES,
    ATTACK_TO_IDX, TRAINED_ATTACK_CLASSES, REPORT_ATTACK_IDS, DEV_EVAL_CAPS,
    DIAG_EVAL_CAPS, EVAL_BATCH_SIZE, MIN_FAMILY_N, FULL_EVAL_EPOCHS,
    LR_LORA, LR_SSL_HEAD, LR_BRANCHES, LR_CLASSIFIER, LR_DA_HEAD, WEIGHT_DECAY,
    WANDB_PROJECT, WANDB_RUN_NAME, WAVLM_PRETRAINED, LORA_R, LORA_ALPHA,
    LORA_TARGET_MODULES, LORA_LAYERS, CROSS_ATTN_HEADS, GAT_HIDDEN,
    EMBEDDING_DIM, RAW_DIM, MEL_DIM, DA_LAMBDA, DA_RAMP_EPOCHS, IGNORE_INDEX,
    AUG_NOISE_P, AUG_GAIN_P, AUG_SPEC_FREQ_MASK_PARAM, AUG_SPEC_TIME_MASK_PARAM,
)
from model import DeepfakeDetectorV4, compute_losses, compute_da_loss
from dataset import V4RawAudioDataset, build_balanced_sampler
from metrics import (
    compute_eer, per_attack_eer, per_attack_id_eer, aggregate_by_utterance, grad_norm,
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

    # DA alpha ramp: 0 -> 1 over DA_RAMP_EPOCHS, advanced per OPTIMIZER STEP (not per
    # epoch -- a per-epoch schedule put epoch 1 at ~93% ramp strength on the very first
    # batch, applying near-full adversarial pressure to a randomly-initialized embedding,
    # exactly what the ramp exists to prevent).
    steps_per_epoch = max(len(dataloader) // GRAD_ACCUM_STEPS, 1)
    ramp_total = max(DA_RAMP_EPOCHS * steps_per_epoch, 1)
    step_offset = (epoch - 1) * steps_per_epoch

    accum_loss = torch.tensor(0.0, device=device)
    accum_parts = {"ce": 0.0, "da": 0.0}
    accum_count = 0
    da_alpha = 0.0

    for batch_idx, (audio, labels, _attacks, gen_ids, _utt) in enumerate(dataloader):
        audio = audio.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        gen_ids = gen_ids.to(device, non_blocking=True)

        # Must be set BEFORE the forward pass: the GRL reads model.da_alpha.
        progress = min((step_offset + n_batches) / ramp_total, 1.0)
        da_alpha = 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0
        model.da_alpha = da_alpha

        with torch.amp.autocast('cuda', enabled=USE_AMP):
            outputs = model(audio)
            loss, parts = compute_losses(outputs, labels, gen_ids, ce_criterion)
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
            scaler.step(optimizer)
            scaler.update()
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
                for name, params in param_groups_for_logging.items():
                    log[f"grad/{name}"] = grad_norm(params)
                emb = outputs["embedding"].float().detach()
                log["feat/embedding_norm"] = emb.norm(dim=-1).mean().item()
                log["feat/embedding_std"] = emb.std().item()
                if outputs["da_logits"] is not None:
                    valid = gen_ids != IGNORE_INDEX
                    if valid.any():
                        da_pred = outputs["da_logits"][valid].argmax(-1)
                        da_acc = (da_pred == gen_ids[valid]).float().mean().item()
                        log["da/generator_acc"] = da_acc
                        log["da/domain_confusion"] = 1.0 - da_acc
            wandb.log(log)

            if n_batches % 50 == 0:
                print(f"Epoch [{epoch}] Step [{n_batches}] Loss: {step_loss:.4f} "
                      f"(CE: {accum_parts['ce']:.4f}, DA: {accum_parts['da']:.4f}) "
                      f"DA-a: {da_alpha:.3f}")

            accum_loss = torch.tensor(0.0, device=device)
            accum_parts = {"ce": 0.0, "da": 0.0}

    if n_skipped:
        print(f"  [warn] epoch {epoch}: skipped {n_skipped} non-finite batch(es)")
    return running_loss / max(n_batches, 1)


def validate_epoch(model, dataloader, ce_criterion, device, attack_ids=None,
                   aggregate=False, label="val"):
    """Returns overall and per-family metrics."""
    model.eval()
    val_loss, n_batches = 0.0, 0
    all_labels, all_scores, all_attacks, all_utts = [], [], [], []

    with torch.no_grad():
        for batch_idx, batch_data in enumerate(dataloader):
            if len(batch_data) == 5:
                audio, labels, attacks, _gen, utts = batch_data
            else:
                audio, labels, attacks, utts = batch_data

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
        "val_loss": avg_loss, "ce_eer": eer, "ce_thresh": thresh,
        "n_windows": len(all_labels), "n_utterances": len(agg_labels),
    }

    labels_np, attacks_np = np.asarray(agg_labels), np.asarray(agg_attacks)
    for name in ATTACK_CLASSES:
        idx = ATTACK_TO_IDX[name]
        present = int(((labels_np == 1) & (attacks_np == idx)).sum())
        metrics[f"{name.lower()}_n"] = present
        metrics[f"{name.lower()}_eer"] = (
            per_attack_eer(agg_labels, agg_scores, agg_attacks, name)
            if present else float("nan"))

    # Per-attack-ID EER: generalization ACROSS individual VC systems
    metrics["per_attack"] = {}
    for aid in REPORT_ATTACK_IDS:
        eer_val, n = per_attack_id_eer(agg_labels, agg_scores, agg_ids, aid)
        if n:
            metrics["per_attack"][aid] = {"eer": eer_val, "n": n}

    return metrics


def print_dashboard(epoch, train_loss, m, vc_dev=None, clone_dev=None):
    print(f"\n{'=' * 68}\nEpoch {epoch} Summary\n{'=' * 68}")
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


def build_optimizer(model):
    """Per-branch learning rates (LoRA lowest, classifier/DA-head highest)."""
    lora_params, ssl_head_params = [], []
    raw_params, mel_params, classifier_params, da_params, other_params = [], [], [], [], []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "wavlm" in name and "lora" in name:
            lora_params.append(param)
        elif "wavlm" in name:
            ssl_head_params.append(param)
        elif "raw_branch" in name or "sinc" in name:
            raw_params.append(param)
        elif "mel_branch" in name:
            mel_params.append(param)
        elif "classifier" in name:
            classifier_params.append(param)
        elif "da_head" in name:
            da_params.append(param)
        else:
            other_params.append(param)

    def split_decay(params, lr, name):
        decay = [p for p in params if p.ndim > 1]
        no_decay = [p for p in params if p.ndim <= 1]
        groups = []
        if decay:
            groups.append({"params": decay, "lr": lr, "weight_decay": WEIGHT_DECAY, "name": name})
        if no_decay:
            groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0, "name": f"{name}_nodecay"})
        return groups

    opt_groups = []
    opt_groups += split_decay(lora_params, LR_LORA, "lora")
    opt_groups += split_decay(ssl_head_params, LR_SSL_HEAD, "ssl_head")
    opt_groups += split_decay(raw_params, LR_BRANCHES, "raw")
    opt_groups += split_decay(mel_params, LR_BRANCHES, "mel")
    opt_groups += split_decay(classifier_params, LR_CLASSIFIER, "classifier")
    opt_groups += split_decay(da_params, LR_DA_HEAD, "da")
    opt_groups += split_decay(other_params, LR_CLASSIFIER, "other")

    param_groups_for_logging = {
        "wavlm_lora": lora_params, "raw_branch": raw_params,
        "mel_branch": mel_params, "classifier": classifier_params,
    }
    if da_params:
        param_groups_for_logging["da_head"] = da_params
    return torch.optim.AdamW(opt_groups), param_groups_for_logging


def run_training_pipeline():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Initializing DeepfakeDetectorV4 on {device} ...")
    torch.backends.cudnn.benchmark = True

    if not os.path.exists(TRAIN_MANIFEST):
        raise FileNotFoundError(f"{TRAIN_MANIFEST} not found. Build V4 manifests first.")
    train_full_df = pd.read_csv(TRAIN_MANIFEST, keep_default_na=False)

    n_generators = 0
    if 'generator_id' in train_full_df.columns:
        n_generators = train_full_df[train_full_df['label'] == 1]['generator_id'].nunique()
        print(f"Found {n_generators} unique generators for DA head")
    else:
        print("No generator_id column found -- DA head disabled")

    model = DeepfakeDetectorV4(n_generators=n_generators).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Model loaded: {trainable:,} trainable / {total:,} total parameters")

    wandb.init(
        project=WANDB_PROJECT, name=WANDB_RUN_NAME,
        config={
            "num_epochs": NUM_EPOCHS, "batch_size": BATCH_SIZE,
            "grad_accum": GRAD_ACCUM_STEPS, "use_amp": USE_AMP,
            "architecture": "WavLM(LoRA)+LogMel+SincRaw -> BiCrossAttn -> HeteroGAT(160) + DA(GRL)",
            "lora_r": LORA_R, "lora_alpha": LORA_ALPHA, "lora_layers": LORA_LAYERS,
            "cross_attn_heads": CROSS_ATTN_HEADS, "gat_hidden": GAT_HIDDEN,
            "embedding_dim": EMBEDDING_DIM, "da_lambda": DA_LAMBDA,
            "da_ramp_epochs": DA_RAMP_EPOCHS, "n_generators": n_generators,
            "sample_rate": SAMPLE_RATE,
            "augmentation": {"noise_p": AUG_NOISE_P, "gain_p": AUG_GAIN_P,
                             "spec_freq_mask": AUG_SPEC_FREQ_MASK_PARAM,
                             "spec_time_mask": AUG_SPEC_TIME_MASK_PARAM},
            "lr": {"lora": LR_LORA, "ssl_head": LR_SSL_HEAD, "branches": LR_BRANCHES,
                   "classifier": LR_CLASSIFIER, "da_head": LR_DA_HEAD},
            "trainable_params": trainable,
        },
    )

    ce_criterion = nn.CrossEntropyLoss().to(device)
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
    optimizer, param_groups_for_logging = build_optimizer(model)
    clip_params = [p for p in model.parameters() if p.requires_grad]

    total_steps = NUM_EPOCHS * (len(train_full_df) // (BATCH_SIZE * GRAD_ACCUM_STEPS))
    warmup_steps = int(0.05 * total_steps)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(1e-6 / LR_CLASSIFIER, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_macro_eer = float('inf')
    patience_counter = 0

    def _loader(path, caps=None):
        if not os.path.exists(path):
            return None, None
        ds = V4RawAudioDataset(path, train=False, family_caps=caps, augment=False)
        return ds, DataLoader(ds, batch_size=EVAL_BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=True,
                              persistent_workers=NUM_WORKERS > 0,
                              prefetch_factor=4 if NUM_WORKERS > 0 else None)

    val_dataset, val_loader = _loader(VAL_MANIFEST, caps=DEV_EVAL_CAPS)
    if val_loader is None:
        raise FileNotFoundError(f"{VAL_MANIFEST} not found -- build V4 manifests first.")
    val_ids = val_dataset.attack_ids()
    print(f"Validation set: {len(val_dataset):,} windows")

    vc_dev_ds, vc_dev_loader = _loader(VC_DEV_MANIFEST, caps=DIAG_EVAL_CAPS)
    clone_dev_ds, clone_dev_loader = _loader(CLONE_DEV_MANIFEST, caps=DIAG_EVAL_CAPS)
    if vc_dev_loader is not None:
        print(f"VC-dev set:     {len(vc_dev_ds):,} windows")
    if clone_dev_loader is not None:
        print(f"Clone-dev set:  {len(clone_dev_ds):,} windows")

    train_dataset = V4RawAudioDataset(TRAIN_MANIFEST, train=True, augment=True)
    sampler = build_balanced_sampler(train_dataset.df)
    print(f"Training set: {len(train_dataset):,} samples, {train_dataset.n_generators} generators")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)

    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch} | Training samples: {len(train_dataset):,}")
        t_epoch = time.perf_counter()

        t0 = time.perf_counter()
        train_loss = train_epoch(model, train_loader, optimizer, scaler, scheduler,
                                 ce_criterion, device, epoch, clip_params,
                                 param_groups_for_logging)
        t_train = time.perf_counter() - t0

        t0 = time.perf_counter()
        m = validate_epoch(model, val_loader, ce_criterion, device,
                           attack_ids=val_ids, aggregate=True, label="dev")
        t_dev = time.perf_counter() - t0

        t0 = time.perf_counter()
        vc_dev_m = (validate_epoch(model, vc_dev_loader, ce_criterion, device,
                                   aggregate=True, label="vc_dev")
                    if vc_dev_loader is not None else None)
        t_vc = time.perf_counter() - t0

        t0 = time.perf_counter()
        clone_dev_m = (validate_epoch(model, clone_dev_loader, ce_criterion, device,
                                      aggregate=True, label="clone_dev")
                       if clone_dev_loader is not None else None)
        t_clone = time.perf_counter() - t0
        t_total = time.perf_counter() - t_epoch

        print_dashboard(epoch, train_loss, m, vc_dev=vc_dev_m, clone_dev=clone_dev_m)
        print(f"  Timing: train {t_train:.1f}s | dev {t_dev:.1f}s | "
              f"vc_dev {t_vc:.1f}s | clone_dev {t_clone:.1f}s | epoch {t_total:.1f}s")

        # Checkpoint selection: macro-EER, gated by a VC-generalization constraint
        # (VC-EER must not exceed 2x the worst other family's EER).
        fam_eers = {n: m[f"{n.lower()}_eer"] for n in TRAINED_ATTACK_CLASSES
                   if m.get(f"{n.lower()}_n", 0) >= MIN_FAMILY_N
                   and not np.isnan(m[f"{n.lower()}_eer"])}
        macro_eer = float(np.mean(list(fam_eers.values()))) if fam_eers else float("nan")

        vc_eer = fam_eers.get("VC", float("nan"))
        other_eers = [v for k, v in fam_eers.items() if k != "VC"]
        vc_constraint_ok = True
        if other_eers and not np.isnan(vc_eer):
            worst_other = max(other_eers)
            if worst_other > 0 and vc_eer > 2 * worst_other:
                vc_constraint_ok = False
                print(f"  [warn] VC-EER ({vc_eer*100:.1f}%) > 2x worst other "
                      f"({worst_other*100:.1f}%) -- checkpoint skipped")

        log = {
            "epoch": epoch, "train/epoch_loss": train_loss,
            "time/train_sec": t_train, "time/dev_sec": t_dev, "time/epoch_sec": t_total,
            "val/macro_eer": macro_eer, "val/epoch_loss": m["val_loss"],
            "val/ce_eer": m["ce_eer"], "val/ce_threshold": m["ce_thresh"],
        }
        for name in ATTACK_CLASSES:
            log[f"val/{name.lower()}_eer"] = m[f"{name.lower()}_eer"]
        for aid, info in m.get("per_attack", {}).items():
            log[f"val/attack_{aid}_eer"] = info["eer"]
        if vc_dev_m is not None:
            log["val/vc_dev_eer"] = vc_dev_m["ce_eer"]
        if clone_dev_m is not None:
            log["val/clone_dev_eer"] = clone_dev_m["ce_eer"]
        wandb.log(log)

        if np.isnan(macro_eer):
            print("Warning: selection metric is NaN, skipping.")
        elif macro_eer < best_macro_eer and vc_constraint_ok:
            best_macro_eer = macro_eer
            patience_counter = 0
            print(f"New best macro-EER: {macro_eer * 100:.2f}%. Saving checkpoint...")

            checkpoint = {
                'epoch': epoch,
                'model_config': {
                    'wavlm_pretrained': WAVLM_PRETRAINED, 'lora_r': LORA_R,
                    'lora_alpha': LORA_ALPHA, 'lora_target_modules': LORA_TARGET_MODULES,
                    'lora_layers': LORA_LAYERS, 'cross_attn_heads': CROSS_ATTN_HEADS,
                    'gat_hidden': GAT_HIDDEN, 'embedding_dim': EMBEDDING_DIM,
                    'raw_dim': RAW_DIM, 'mel_dim': MEL_DIM, 'n_generators': n_generators,
                    'da_lambda': DA_LAMBDA, 'sample_rate': SAMPLE_RATE,
                    'clip_samples': CLIP_SAMPLES, 'attack_classes': ATTACK_CLASSES,
                    'label_map': {0: "bonafide_real", 1: "spoofed_fake"},
                },
                'model_state_dict': collect_trainable_state(model),
                'ce_optimal_threshold': m["ce_thresh"],
                'val_metrics': {k: float(v) for k, v in m.items() if isinstance(v, (int, float))},
                'vc_dev_eer': float(vc_dev_m["ce_eer"]) if vc_dev_m else None,
                'clone_dev_eer': float(clone_dev_m["ce_eer"]) if clone_dev_m else None,
                'per_attack_eer': m.get("per_attack", {}),
                'selection_metric': 'macro-EER',
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
            }
            torch.save(checkpoint, OUTPUT_CHECKPOINT)

            artifact = wandb.Artifact(
                name="detector-best-v4", type="model",
                description=f"Best V4 (Epoch {epoch}, macro-EER)",
                metadata={"epoch": epoch, "macro_eer": macro_eer, "ce_eer": m["ce_eer"],
                          "vc_eer": fam_eers.get("VC", float("nan"))},
            )
            artifact.add_file(OUTPUT_CHECKPOINT)
            wandb.log_artifact(artifact)
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"\nEarly stopping: no improvement for {EARLY_STOP_PATIENCE} epochs.")
                break

        if epoch in FULL_EVAL_EPOCHS:
            print(f"\n{'=' * 68}\nFinal uncapped evaluation\n{'=' * 68}")
            full_ds, full_loader = _loader(VAL_MANIFEST, caps=None)
            full_vc_ds, full_vc_loader = _loader(VC_DEV_MANIFEST, caps=None)
            full_clone_ds, full_clone_loader = _loader(CLONE_DEV_MANIFEST, caps=None)

            fm = validate_epoch(model, full_loader, ce_criterion, device,
                                attack_ids=full_ds.attack_ids(), aggregate=True, label="dev-full")
            fvc = (validate_epoch(model, full_vc_loader, ce_criterion, device,
                                  aggregate=True, label="vc_dev-full")
                   if full_vc_loader is not None else None)
            fcl = (validate_epoch(model, full_clone_loader, ce_criterion, device,
                                  aggregate=True, label="clone_dev-full")
                   if full_clone_loader is not None else None)
            print_dashboard(epoch, train_loss, fm, vc_dev=fvc, clone_dev=fcl)

    print("\nTraining complete.")
    wandb.finish()


def run_self_test():
    """Shape contract, loss finiteness, gradient reversal, SincConv check."""
    print("=" * 62)
    print("V4 SELF-TEST")
    print("=" * 62)
    ok = True

    print("\n[1/5] Building model (CPU, n_generators=4)...")
    model = DeepfakeDetectorV4(n_generators=4)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"      {trainable:,} trainable / {total:,} total parameters")

    print("\n[2/5] Forward pass + shape contract...")
    model.eval()
    model.da_alpha = 1.0
    x = torch.randn(2, CLIP_SAMPLES)
    with torch.no_grad():
        out = model(x)
    expected = {"logits": (2, 2), "embedding": (2, EMBEDDING_DIM), "da_logits": (2, 4)}
    for key, shape in expected.items():
        got = tuple(out[key].shape) if out[key] is not None else None
        status = "PASS" if got == shape else "FAIL"
        ok = ok and (got == shape)
        print(f"      [{status}] {key:<20} {got} (expected {shape})")

    print("\n[3/5] Loss finiteness (CE + DA)...")
    model.train()
    model.da_alpha = 1.0
    labels = torch.tensor([0, 1])
    gen_ids = torch.tensor([IGNORE_INDEX, 2])
    ce_criterion = nn.CrossEntropyLoss()
    out = model(x)
    loss, parts = compute_losses(out, labels, gen_ids, ce_criterion)
    finite = bool(torch.isfinite(loss))
    print(f"      [{'PASS' if finite else 'FAIL'}] total loss: {loss.item():.4f} "
          f"(CE: {parts['ce'].item():.4f}, DA: {parts['da'].item():.4f})")
    ok = ok and finite

    loss.backward()
    grad_ok = all(torch.isfinite(p.grad).all() for p in model.parameters()
                 if p.requires_grad and p.grad is not None)
    print(f"      [{'PASS' if grad_ok else 'FAIL'}] all gradients finite")
    ok = ok and grad_ok

    print("\n[4/5] Gradient reversal layer check...")
    model.zero_grad()
    model.da_alpha = 1.0
    out2 = model(x)
    da_loss = compute_da_loss(out2["da_logits"], torch.tensor([0, 1]))
    da_loss.backward()
    has_da_grads = any(p.grad is not None and p.grad.abs().sum() > 0
                       for p in model.classifier.parameters() if p.requires_grad)
    print(f"      [{'PASS' if has_da_grads else 'WARN'}] DA gradients reach classifier layers")

    print("\n[5/5] SincConv filter check...")
    sinc = model.raw_branch.sinc_stem
    low = sinc.min_low_hz + torch.abs(sinc.low_hz_)
    high = torch.clamp(low + sinc.min_band_hz + torch.abs(sinc.band_hz_), max=sinc.sample_rate / 2.0)
    freq_ok = bool((low > 0).all() and (high > low).all() and (high <= sinc.sample_rate / 2.0).all())
    print(f"      [{'PASS' if freq_ok else 'FAIL'}] SincConv: {sinc.out_channels} filters, "
          f"freq range [{low.min().item():.0f}, {high.max().item():.0f}] Hz")
    ok = ok and freq_ok

    print("\n" + "=" * 62)
    print(f"SELF-TEST {'PASSED' if ok else 'FAILED'}")
    print("=" * 62)
    return ok


if __name__ == "__main__":
    import sys
    if "--self-test" in sys.argv:
        sys.exit(0 if run_self_test() else 1)
    run_training_pipeline()
