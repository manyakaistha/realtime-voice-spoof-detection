"""Fit V9 on A01-A08; select on unseen A09-A16. Never score eval here."""
import argparse
import math
import random
import json
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import (ACCUM_STEPS, BATCH_SIZE, CHECKPOINT, DEV_FAMILIES,
                    DEV_MANIFEST, EPOCHS,
                    EVAL_BATCH_SIZE, LR_HEAD, LR_LORA, NUM_WORKERS, PATIENCE,
                    MODEL_VARIANT, SEED, TRAIN_EPOCH_SPOOF, TRAIN_MANIFEST, WANDB_NAME,
                    WANDB_PROJECT, WANDB_ENTITY, WAVLM_NAME, WEIGHT_DECAY)
from dataset import AudioDataset, BalancedEpochSampler, audit_partitions
from metrics import aggregate, eer, min_dcf, per_attack, per_family, selection_score
from model import DetectorV9, trainable_state, training_loss, load_trainable_state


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
    y, ssl, spectral, row_ids = aggregate(rows, labels, scores["ssl"], scores["spectral"])
    return {"labels": y, "ssl": ssl, "spectral": spectral,
            "attacks": dataset.df.iloc[row_ids]["attack_id"].astype(str).tolist(),
            "n_windows": len(labels),
            "val_loss": sum(v*n for v,n in losses)/sum(n for _,n in losses)}


def report_at_weight(raw, weight):
    fused = weight*np.asarray(raw["ssl"]) + (1-weight)*np.asarray(raw["spectral"])
    attack_stats = per_attack(raw["labels"], fused, raw["attacks"])
    pooled_eer, threshold = eer(raw["labels"], fused)
    return {"val_loss": raw["val_loss"], "ssl_fusion_weight": weight,
            "fused": {"eer": pooled_eer, "min_dcf": min_dcf(raw["labels"], fused)[0]},
            "ssl": {"eer": eer(raw["labels"], raw["ssl"])[0]},
            "spectral": {"eer": eer(raw["labels"], raw["spectral"])[0]},
            "selection": selection_score(pooled_eer, attack_stats),
            "threshold": threshold, "per_attack": attack_stats,
            "per_family": per_family(raw["labels"], fused, raw["attacks"], DEV_FAMILIES),
            "n_utterances": len(raw["labels"]), "n_windows": raw["n_windows"]}


def score_validation(model, clean_loader, clean_ds, channel_views, device):
    raw_clean = score_dataset(model, clean_loader, clean_ds, device)
    raw_channels = []
    for name, loader, ds in channel_views:
        print(f"Scoring fixed dev channel: {name}", flush=True)
        raw_channels.append((name, score_dataset(model, loader, ds, device)))
    best = None
    for weight in ((1.0,) if model.variant == "ssl" else (0.0, 0.25, 0.5, 0.75, 1.0)):
        clean = report_at_weight(raw_clean, weight)
        channels = {name: report_at_weight(raw, weight) for name,raw in raw_channels}
        selection = (0.5*clean["selection"] +
                     0.5*max(v["selection"] for v in channels.values())) if channels else clean["selection"]
        key = (selection, abs(weight-0.5))
        if best is None or key < best[0]:
            best = (key, clean, channels, weight)
    key, report, channels, weight = best
    report["clean_selection"] = report["selection"]
    report["selection"] = key[0]
    report["channel_views"] = channels
    report["clean_threshold"] = report["threshold"]
    # Equal weight for clean and each channel condition when choosing a single
    # balanced operating threshold. Duplicated views are not independent trials.
    conditions = [raw_clean] + [raw for _,raw in raw_channels]
    labels_all, scores_all, weights_all = [], [], []
    for raw in conditions:
        labels_all.extend(raw["labels"])
        scores_all.extend(weight*np.asarray(raw["ssl"]) + (1-weight)*np.asarray(raw["spectral"]))
        y = np.asarray(raw["labels"])
        weights_all.extend([0.5/((y == label).sum()*len(conditions)) for label in y])
    from sklearn.metrics import roc_curve
    fpr,tpr,thresholds = roc_curve(labels_all, scores_all, sample_weight=weights_all,
                                  drop_intermediate=False)
    report["threshold"] = float(thresholds[np.argmin(np.abs(fpr-(1-tpr)))])
    real_cutoffs = [float(np.nextafter(np.quantile(
        (weight*np.asarray(raw["ssl"]) + (1-weight)*np.asarray(raw["spectral"]))[
            np.asarray(raw["labels"]) == 0], 0.99, method="higher"), np.inf))
                    for raw in conditions]
    report["operating_thresholds"] = {"balanced": report["threshold"],
                                      "real_fpr_1pct": max(real_cutoffs)}
    report["threshold_policy"] = "equal condition and class weights on clean and fixed codec dev views"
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
        if step == 0:
            disconnected = [name for name,p in model.named_parameters()
                            if p.requires_grad and "lora_" in name and p.grad is None]
            if disconnected:
                raise RuntimeError(f"Adapters disconnected from task gradient: {disconnected}")
            print("Adapter gradient connectivity check passed", flush=True)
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
    parser.add_argument("--channel-dev", nargs="*", default=[])
    parser.add_argument("--resume", default=None)
    parser.add_argument("--variant", choices=["fusion", "ssl"], default=MODEL_VARIANT)
    args = parser.parse_args(argv)
    Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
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
                     "worker_init_fn": seed_worker, "persistent_workers": False}
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                              **loader_kwargs)
    dev_loader = DataLoader(dev_ds, batch_size=EVAL_BATCH_SIZE, shuffle=False,
                            **loader_kwargs)
    channel_views = []
    for manifest in args.channel_dev:
        ds = AudioDataset(manifest)
        if set(ds.df.partition) != {"dev"}:
            raise ValueError("Channel selection data must belong to dev")
        channel_views.append((Path(manifest).stem, DataLoader(ds, batch_size=EVAL_BATCH_SIZE,
                              shuffle=False, **loader_kwargs), ds))
    print("Loading WavLM Base Plus and building V9 model", flush=True)
    model = DetectorV9(variant=args.variant).to(device)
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
                             name=WANDB_NAME + "-" + args.variant,
                             config={"train_pool": len(train_ds.df),
                                     "epoch_draws": len(sampler), "architecture": "v9", "variant": args.variant,
                                     "epochs": args.epochs, "seed": SEED,
                                     "channel_views": [name for name,_,_ in channel_views]})
        except Exception as exc:
            print(f"W&B unavailable: {exc}")
    validation_sha256 = hashlib.sha256(b"".join(Path(p).read_bytes() for p in [args.dev, *args.channel_dev])).hexdigest()
    best, stale, start_epoch = float("inf"), 0, 1
    history = []
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        if saved.get("version") != 9 or saved.get("model_variant") != args.variant:
            raise ValueError("Resume requires matching V9 variant")
        if saved["planned_epochs"] != args.epochs or saved["train_manifest_sha256"] != hashlib.sha256(Path(args.train).read_bytes()).hexdigest():
            raise ValueError("Resume requires the same epoch schedule and train manifest")
        if saved.get("validation_sha256") != validation_sha256:
            raise ValueError("Resume requires unchanged clean and channel dev manifests")
        load_trainable_state(model, saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        best, stale, start_epoch = saved["best"], saved["stale"], saved["epoch"] + 1
        history = saved["history"]
        random.setstate(saved["random_state"])
        np.random.set_state(saved["numpy_state"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        best_path = Path(args.checkpoint)
        torch.save(saved["best_checkpoint"], best_path)
        print(f"Resuming at epoch {start_epoch}", flush=True)
    for epoch in range(start_epoch, args.epochs + 1):
        sampler.set_epoch(epoch - 1)
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler,
                                     scaler, device, epoch)
        report = score_validation(model, dev_loader, dev_ds, channel_views, device)
        print(f"Epoch {epoch}: train loss {train_loss:.4f}; dev loss {report['val_loss']:.4f}; "
              f"fused EER {report['fused']['eer'] * 100:.2f}%; "
              f"minDCF {report['fused']['min_dcf']:.4f}; "
              f"selection {report['selection']:.4f}")
        print("Branch EER: SSL %.2f%%, spectral %.2f%%" %
              (report["ssl"]["eer"] * 100, report["spectral"]["eer"] * 100))
        print(f"Dev-selected SSL fusion weight: {report['ssl_fusion_weight']:.2f}")
        print("Channel EER (%):", {name: round(v["fused"]["eer"]*100, 2)
                                       for name,v in report["channel_views"].items()})
        history.append({"epoch": epoch, "train_loss": train_loss, "dev": report})
        Path(args.checkpoint).with_name("training_history.json").write_text(json.dumps(history, indent=2))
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
            metrics.update({f"dev_channel/{name}_eer": v["fused"]["eer"]
                            for name,v in report["channel_views"].items()})
            run.log(metrics)
        if report["selection"] < best - 1e-4:
            best, stale = report["selection"], 0
            checkpoint = {"version": 9, "model_variant": args.variant, "epoch": epoch, "pretrained": WAVLM_NAME,
                          "model_state_dict": trainable_state(model),
                          "dev": report, "score_direction": "higher_is_spoof",
                          "selection_metric": "0.5 clean robust EER + 0.5 worst channel robust EER"}
            Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
            temporary = Path(args.checkpoint).with_suffix(".partial.pth")
            torch.save(checkpoint, temporary)
            temporary.replace(args.checkpoint)
            print(f"Saved {args.checkpoint}")
            if run:
                run.summary["best_epoch"] = epoch
                run.summary["best_dev_eer"] = report["fused"]["eer"]
                run.summary["best_dev_selection"] = report["selection"]
        else:
            stale += 1
        last_state = {"version": 9, "model_variant": args.variant,
                      "epoch": epoch, "planned_epochs": args.epochs,
                      "validation_sha256": validation_sha256,
                      "train_manifest_sha256": hashlib.sha256(Path(args.train).read_bytes()).hexdigest(),
                      "model_state_dict": trainable_state(model),
                      "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                      "scaler": scaler.state_dict(), "best": best, "stale": stale,
                      "history": history, "random_state": random.getstate(),
                      "numpy_state": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                      "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                      "best_checkpoint": torch.load(args.checkpoint, map_location="cpu", weights_only=False)}
        last_path = Path(args.checkpoint).with_name("last_training_state.pth")
        temp = last_path.with_suffix(".partial.pth")
        torch.save(last_state, temp)
        temp.replace(last_path)
        if stale >= PATIENCE:
            print(f"Early stopping after {PATIENCE} epochs without improvement")
            break
    if run:
        run.finish()
    print(f"Best dev selection {best:.4f} -> {args.checkpoint}")
    print("Training used train and dev only. The inspected V8 eval subset is an optional diagnostic.")


if __name__ == "__main__":
    main()
