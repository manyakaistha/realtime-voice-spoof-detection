"""Fit V8 on A01-A08; select on unseen A09-A16. Never score eval here."""
import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import (ACCUM_STEPS, BATCH_SIZE, CHECKPOINT, DEV_FAMILIES,
                    DEV_MANIFEST, EPOCHS,
                    EVAL_BATCH_SIZE, LR_HEAD, LR_LORA, NUM_WORKERS, PATIENCE,
                    SEED, TRAIN_EPOCH_SPOOF, TRAIN_MANIFEST, WANDB_NAME,
                    WANDB_PROJECT, WANDB_ENTITY, WAVLM_NAME, WEIGHT_DECAY)
from dataset import AudioDataset, BalancedEpochSampler, audit_partitions
from metrics import aggregate, eer, min_dcf, per_attack, per_family, selection_score
from model import DetectorV8, trainable_state, training_loss


def choose_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def make_optimizer(model):
    lora, head = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (lora if "lora_" in name else head).append(parameter)
    return torch.optim.AdamW([{"params": lora, "lr": LR_LORA},
                              {"params": head, "lr": LR_HEAD}],
                             weight_decay=WEIGHT_DECAY)


@torch.no_grad()
def score_dataset(model, loader, dataset, device):
    model.eval()
    labels, rows = [], []
    scores = {name: [] for name in ("ssl", "spectral")}
    losses = []
    for batch_no, (audio, y, row) in enumerate(loader):
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            out = model(audio.to(device, non_blocking=True))
            loss = training_loss(out, y.to(device))
        losses.append((float(loss), len(y)))
        labels.extend(y.tolist())
        rows.extend(row.tolist())
        for name in scores:
            scores[name].extend(out[name].float().cpu().tolist())
        if batch_no % 50 == 0:
            print(f"  [dev] batch {batch_no}/{len(loader)}", flush=True)
    agg_labels, *agg_scores, agg_rows = aggregate(rows, labels,
                                                  *(scores[name] for name in scores))
    aggregate_map = dict(zip(scores, agg_scores))
    attacks = dataset.df.iloc[agg_rows]["attack_id"].astype(str).tolist()
    report = {}
    for name in ("ssl", "spectral"):
        value = aggregate_map[name]
        report[name] = {"eer": eer(agg_labels, value)[0],
                        "min_dcf": min_dcf(agg_labels, value)[0]}
    best = None
    for ssl_weight in (0.0, 0.25, 0.5, 0.75, 1.0):
        fused_scores = (ssl_weight * np.asarray(aggregate_map["ssl"]) +
                        (1 - ssl_weight) * np.asarray(aggregate_map["spectral"]))
        attack_stats = per_attack(agg_labels, fused_scores, attacks)
        pooled_eer, threshold = eer(agg_labels, fused_scores)
        pooled_dcf, _ = min_dcf(agg_labels, fused_scores)
        selection = selection_score(pooled_eer, attack_stats)
        candidate = (selection, abs(ssl_weight - 0.5), ssl_weight,
                     fused_scores, attack_stats, threshold, pooled_dcf, pooled_eer)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    selection, _, ssl_weight, fused_scores, attack_stats, threshold, pooled_dcf, pooled_eer = best
    report["fused"] = {"eer": pooled_eer,
                       "min_dcf": pooled_dcf}
    report.update({"val_loss": sum(v * n for v, n in losses) / sum(n for _, n in losses),
                   "selection": selection, "ssl_fusion_weight": ssl_weight,
                   "threshold": threshold, "per_attack": attack_stats,
                   "per_family": per_family(agg_labels, fused_scores,
                                            attacks, DEV_FAMILIES),
                   "n_utterances": len(agg_labels), "n_windows": len(labels)})
    return report


def train_one_epoch(model, loader, optimizer, scheduler, scaler, device, epoch):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total, n = 0.0, 0
    for step, (audio, labels, _) in enumerate(loader):
        audio = audio.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            output = model(audio)
            raw_loss = training_loss(output, labels)
            group_start = (step // ACCUM_STEPS) * ACCUM_STEPS
            group_size = min(ACCUM_STEPS, len(loader) - group_start)
            loss = raw_loss / group_size
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch} step {step}")
        scaler.scale(loss).backward()
        total += float(raw_loss.detach()) * len(labels)
        n += len(labels)
        if (step + 1) % ACCUM_STEPS == 0 or step + 1 == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters()
                                            if p.requires_grad), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
        if (step + 1) % 100 == 0:
            print(f"Epoch {epoch} step {step + 1}/{len(loader)} "
                  f"loss {total / n:.4f}", flush=True)
    return total / n


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=TRAIN_MANIFEST)
    parser.add_argument("--dev", default=DEV_MANIFEST)
    parser.add_argument("--checkpoint", default=CHECKPOINT)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args(argv)
    seed_all(SEED)
    device = choose_device()
    print(f"Device: {device}; model: {WAVLM_NAME}", flush=True)
    print(f"Loading train manifest: {args.train}", flush=True)
    train_ds = AudioDataset(args.train, train=True)
    print(f"Loaded {len(train_ds.df):,} training utterances", flush=True)
    print(f"Loading dev manifest: {args.dev}", flush=True)
    dev_ds = AudioDataset(args.dev)
    print(f"Loaded {len(dev_ds.df):,} dev utterances; auditing partitions", flush=True)
    audit_partitions(train_ds.df, dev_ds.df)
    print("Partition audit passed", flush=True)
    attack_counts = train_ds.df.loc[train_ds.df.label == 1, "attack_id"].value_counts()
    spoof_per_epoch = min(TRAIN_EPOCH_SPOOF, int(attack_counts.min()) * 8)
    sampler = BalancedEpochSampler(train_ds.df, spoof_per_epoch, SEED)
    print(f"Train pool: {len(train_ds.df):,} ({(train_ds.df.label == 0).sum():,} real, "
          f"{(train_ds.df.label == 1).sum():,} spoof); epoch draws: {len(sampler):,}")
    print(f"Dev: {len(dev_ds.df):,} utterances, {len(dev_ds):,} windows; "
          f"attack counts: {attack_counts.sort_index().to_dict()}")
    loader_kwargs = {"num_workers": NUM_WORKERS, "pin_memory": device.type == "cuda",
                     "worker_init_fn": seed_worker, "persistent_workers": NUM_WORKERS > 0}
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                              **loader_kwargs)
    dev_loader = DataLoader(dev_ds, batch_size=EVAL_BATCH_SIZE, shuffle=False,
                            **loader_kwargs)
    print("Loading WavLM Base Plus and building V8 model", flush=True)
    model = DetectorV8().to(device)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    optimizer = make_optimizer(model)
    steps_per_epoch = math.ceil(len(train_loader) / ACCUM_STEPS)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(0.05 * total_steps))

    def factor(step):
        if step < warmup_steps:
            return max(0.1, (step + 1) / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(progress, 1)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    run = None
    if not args.no_wandb:
        try:
            import wandb
            run = wandb.init(project=WANDB_PROJECT, entity=WANDB_ENTITY,
                             name=WANDB_NAME,
                             config={"train_pool": len(train_ds.df),
                                     "epoch_draws": len(sampler), "architecture": "v8"})
        except Exception as exc:
            print(f"W&B unavailable: {exc}")
    best, stale = float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        sampler.set_epoch(epoch - 1)
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler,
                                     scaler, device, epoch)
        report = score_dataset(model, dev_loader, dev_ds, device)
        print(f"Epoch {epoch}: train loss {train_loss:.4f}; dev loss {report['val_loss']:.4f}; "
              f"fused EER {report['fused']['eer'] * 100:.2f}%; "
              f"minDCF {report['fused']['min_dcf']:.4f}; "
              f"selection {report['selection']:.4f}")
        print("Branch EER: SSL %.2f%%, spectral %.2f%%" %
              (report["ssl"]["eer"] * 100, report["spectral"]["eer"] * 100))
        print(f"Dev-selected SSL fusion weight: {report['ssl_fusion_weight']:.2f}")
        print("Per attack:", {a: round(v["eer"] * 100, 2)
                              for a, v in report["per_attack"].items()})
        print("Per family:", {a: round(v["eer"] * 100, 2)
                              for a, v in report["per_family"].items()})
        if run:
            metrics = {"epoch": epoch, "train_loss": train_loss,
                       "dev_loss": report["val_loss"],
                       "dev_eer": report["fused"]["eer"],
                       "dev_min_dcf": report["fused"]["min_dcf"],
                       "selection": report["selection"],
                       "ssl_fusion_weight": report["ssl_fusion_weight"],
                       "ssl_eer": report["ssl"]["eer"],
                       "spectral_eer": report["spectral"]["eer"]}
            metrics.update({f"dev_attack/{a}_eer": values["eer"]
                            for a, values in report["per_attack"].items()})
            metrics.update({f"dev_family/{family}_eer": values["eer"]
                            for family, values in report["per_family"].items()})
            run.log(metrics)
        if report["selection"] < best - 1e-4:
            best, stale = report["selection"], 0
            checkpoint = {"version": 8, "epoch": epoch, "pretrained": WAVLM_NAME,
                          "model_state_dict": trainable_state(model),
                          "dev": report, "score_direction": "higher_is_spoof",
                          "selection_metric": "0.6 pooled EER + 0.4 mean of three highest attack EERs"}
            Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint, args.checkpoint)
            print(f"Saved {args.checkpoint}")
            if run:
                run.summary["best_epoch"] = epoch
                run.summary["best_dev_eer"] = report["fused"]["eer"]
                run.summary["best_dev_selection"] = report["selection"]
        else:
            stale += 1
            if stale >= PATIENCE:
                print(f"Early stopping after {PATIENCE} epochs without improvement")
                break
    if run:
        run.finish()
    print(f"Best dev selection {best:.4f} -> {args.checkpoint}")
    print("Held-out eval has not been scored. Run evaluate.py once after final selection.")


if __name__ == "__main__":
    main()
