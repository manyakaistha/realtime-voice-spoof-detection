"""Scores a trained V7 checkpoint on the held-out ASVspoof5 eval partition.
Run: python evaluate.py [checkpoint] [manifest]

This is the number that backs the generalization claim: 16 attacks (A17-A32) and
737 speakers that appear nowhere in training, plus 11 codecs the model never saw.
The threshold is the one dev chose -- picking a threshold on eval would quietly
convert the held-out set into a tuning set.
"""

import sys
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import (
    OUTPUT_CHECKPOINT, EVAL_MANIFEST, EVAL_BATCH_SIZE, NUM_WORKERS, USE_AMP,
    MIN_ATTACK_N, FAMILY_CLASSES, ATTACK_SYSTEMS, ATTACK_FAMILY,
)
from model import DeepfakeDetector
from dataset import AudioDataset
from metrics import (
    compute_eer, compute_min_dcf, dcf_at_threshold, breakdown,
    matched_breakdown, per_family_eer,
    aggregate_by_utterance, accuracy_at,
)


def evaluate_model(checkpoint_path=None, manifest_path=None, threshold=None,
                   device=None, batch_size=None, scores_out=None):
    """Load a checkpoint and report pooled / per-attack / per-family / per-codec EER."""
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    checkpoint_path = checkpoint_path or OUTPUT_CHECKPOINT
    manifest_path = manifest_path or EVAL_MANIFEST
    batch_size = batch_size or EVAL_BATCH_SIZE

    print(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt.get("model_config", {})

    model = DeepfakeDetector(n_attacks=cfg.get("n_attacks", 0)).to(device)
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if unexpected:
        print(f"  [warn] {len(unexpected)} unexpected keys in checkpoint: {unexpected[:5]}")
    model.eval()

    dev_thresh = ckpt.get("dcf_optimal_threshold",
                          ckpt.get("ce_optimal_threshold", 0.5))
    thr = threshold if threshold is not None else dev_thresh
    print(f"Checkpoint epoch {ckpt.get('epoch', '?')} | dev EER "
          f"{ckpt.get('dev_eer', float('nan')) * 100:.2f}%")
    print(f"Operating threshold {thr:.4f} "
          f"({'chosen on dev' if threshold is None else 'override'})")

    print(f"\nLoading manifest: {manifest_path}")
    ds = AudioDataset(manifest_path, train=False, augment=False)
    attacks = ds.attack_ids()
    codecs = ds.codec_ids()
    print(f"  {len(ds):,} windows | {ds.df['speaker_id'].nunique()} speakers | "
          f"{ds.df[ds.df['label'] == 1]['attack_id'].nunique()} attacks")

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=True)

    all_labels, all_scores, all_rows = [], [], []
    with torch.no_grad():
        for i, (audio, labels, _da, rows) in enumerate(loader):
            audio = audio.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=USE_AMP):
                out = model(audio)
            probs = F.softmax(out["logits"].float(), dim=-1)
            all_labels.extend(labels.numpy())
            all_scores.extend(probs[:, 1].cpu().numpy())
            all_rows.extend(rows.numpy())
            if i % 20 == 0:
                print(f"  batch [{i}/{len(loader)}]")

    agg_labels, agg_scores, agg_attacks, agg_codecs = aggregate_by_utterance(
        all_rows, all_labels, all_scores, attacks, codecs)

    if scores_out:
        first_rows = list(dict.fromkeys(all_rows))
        selected = ds.df.iloc[first_rows]
        score_frame = pd.DataFrame({
            "path": selected["path"].map(os.path.basename).to_numpy(),
            "label": agg_labels,
            "attack_id": agg_attacks,
            "codec_id": agg_codecs,
            "spoof_score": agg_scores,
            "bonafide_score": [-float(s) for s in agg_scores],
        })
        score_frame.to_csv(scores_out, index=False)
        print(f"Saved utterance scores: {scores_out}")

    pooled_eer, eval_thresh = compute_eer(agg_labels, agg_scores)
    min_dcf, _ = compute_min_dcf(agg_labels, agg_scores)
    fixed_dcf = dcf_at_threshold(agg_labels, agg_scores, thr)
    acc = accuracy_at(agg_labels, agg_scores, thr)
    per_attack = breakdown(agg_labels, agg_scores, agg_attacks, min_n=1)
    per_codec = matched_breakdown(agg_labels, agg_scores, agg_codecs, min_n=1)

    print(f"\n{'=' * 72}")
    print(f"V7 EVALUATION -- ASVspoof5 eval (A17-A32), {len(agg_labels):,} utterances")
    print(f"{'=' * 72}")
    print(f"Pooled EER: {pooled_eer * 100:.2f}%")
    print(f"Pooled normalized minDCF (official Track 1 primary): {min_dcf:.4f}")
    print(f"Normalized DCF at dev-selected threshold: {fixed_dcf:.4f}")
    print(f"  (eval's own optimal threshold would be {eval_thresh:.4f}; "
          f"reporting at dev's {thr:.4f})")
    print(f"\nAt the dev-chosen threshold:")
    print(f"  overall accuracy          {acc['overall'] * 100:6.2f}%")
    print(f"  bona fide -> real         {acc['real'] * 100:6.2f}%  (n={acc['n_real']:,})")
    print(f"  spoof     -> fake         {acc['spoof'] * 100:6.2f}%  (n={acc['n_spoof']:,})")

    print("\n  Per-attack EER (every one unseen in training):")
    for atk, info in sorted(per_attack.items()):
        sys_name = ATTACK_SYSTEMS.get(atk, "")
        fam = ATTACK_FAMILY.get(atk, "") or "-"
        flag = "  [thin]" if info["n"] < MIN_ATTACK_N else ""
        print(f"    {atk:<5} {fam:<12} {sys_name:<22} EER {info['eer'] * 100:6.2f}%  "
              f"minDCF {info['min_dcf']:.4f}  "
              f"n={info['n']:<6}{flag}")

    eers = [i["eer"] for i in per_attack.values() if not np.isnan(i["eer"])]
    if eers:
        print(f"\n    best {min(eers) * 100:.2f}%  |  median {np.median(eers) * 100:.2f}%  "
              f"|  worst {max(eers) * 100:.2f}%")

    per_family = {}
    print("\n  Per-family EER:")
    for fam in FAMILY_CLASSES:
        fam_eer, n = per_family_eer(agg_labels, agg_scores, agg_attacks, fam)
        if n:
            per_family[fam] = {"eer": fam_eer, "n": n}
            print(f"    {fam:<12}: EER {fam_eer * 100:6.2f}%   n={n:,}")

    if per_codec:
        print("\n  Per-codec EER (matched real and spoof channel):")
        for codec, info in sorted(per_codec.items()):
            print(f"    {codec:<12}: EER {info['eer'] * 100:6.2f}%   "
                  f"real={info['n_real']:,} spoof={info['n_spoof']:,}")

    print(f"{'=' * 72}")
    print("Train A01-A08 / 400 speakers -> eval A17-A32 / 737 speakers / 11 codecs.")
    print("Zero speaker, attack or file overlap (verified by build_dataset.py's audit).")

    return {
        "pooled_eer": pooled_eer,
        "min_dcf": min_dcf,
        "dcf_at_dev_threshold": fixed_dcf,
        "threshold": thr,
        "accuracy": acc,
        "per_attack": per_attack,
        "per_family": per_family,
        "per_codec": per_codec,
        "n_utterances": len(agg_labels),
    }


if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else None
    manifest = sys.argv[2] if len(sys.argv) > 2 else None
    scores_out = sys.argv[3] if len(sys.argv) > 3 else None
    evaluate_model(ckpt, manifest, scores_out=scores_out)
