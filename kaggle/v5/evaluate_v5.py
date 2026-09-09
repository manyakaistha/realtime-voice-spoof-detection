"""
V5 checkpoint evaluator: real / TTS / clone accuracy at the model's own threshold.

Run this in the SAME Kaggle notebook session as model_trainer-v5.py, after that
file's classes/constants have been defined (DeepfakeDetectorV4, V4RawAudioDataset,
aggregate_by_utterance, ATTACK_TO_IDX, OUTPUT_CHECKPOINT, VAL_MANIFEST, etc.) --
nothing here is redefined or reimported.

WHAT IT MEASURES
----------------
compute_eer (used during training) reports an error RATE at the threshold that
BALANCES false accepts against false rejects. That's the right number for
tracking training progress, but it isn't "how often does it get it right" --
this script answers that instead, at the model's actual chosen operating point
(the ce_optimal_threshold saved in the checkpoint), broken out by:

    REAL             bona fide clips correctly called real
    TTS              spoof clips (attack_type=TTS) correctly called fake
    CLONE            spoof clips (attack_type=CLONE) correctly called fake
    per-generator     same breakdown one level finer (chatterbox:clone vs
                      chatterbox:tts vs the asvspoof5:* control slice), because
                      "CLONE" also contains the asvspoof5 rows and averaging
                      them together would hide whether the model is actually
                      catching CHATTERBOX specifically.

Multi-window clips are aggregated to one score per utterance first (mean),
exactly like validate_epoch does during training, so a long clip doesn't get
counted multiple times.

Reminder inherited from build_v5_dataset.py: this manifest's train/dev split
shares speakers. These numbers say how well the model recognizes Chatterbox
clones of voices it trained on -- not whether it generalizes to new speakers or
new generators.
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


def evaluate_model(checkpoint_path=None, manifest_path=None, threshold=None,
                   device=None, batch_size=None):
    """Load a V5 checkpoint and report real/TTS/clone accuracy on a manifest.

    checkpoint_path : defaults to OUTPUT_CHECKPOINT (the path model_trainer-v5.py
                      saves its best checkpoint to).
    manifest_path   : defaults to VAL_MANIFEST (the kaggle-export dev manifest).
    threshold       : defaults to the checkpoint's own ce_optimal_threshold
                      (computed during training as the EER operating point).
                      Pass 0.5 explicitly if you want a plain softmax cutoff
                      instead.
    """
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    checkpoint_path = checkpoint_path or OUTPUT_CHECKPOINT
    manifest_path = manifest_path or VAL_MANIFEST
    batch_size = batch_size or EVAL_BATCH_SIZE

    print(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt.get("model_config", {})
    n_generators = cfg.get("n_generators", 0)

    model = DeepfakeDetectorV4(n_generators=n_generators).to(device)
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if unexpected:
        print(f"  [warn] {len(unexpected)} unexpected keys in checkpoint "
              f"(architecture mismatch?): {unexpected[:5]}")
    model.eval()

    thr = threshold if threshold is not None else ckpt.get("ce_optimal_threshold", 0.5)
    print(f"Checkpoint epoch {ckpt.get('epoch', '?')}  |  "
          f"threshold {thr:.4f} "
          f"({'model-chosen (ce_optimal_threshold)' if threshold is None else 'override'})")

    print(f"\nLoading manifest: {manifest_path}")
    ds = V4RawAudioDataset(manifest_path, train=False, augment=False)
    gens = ds.generator_ids()
    ids = ds.attack_ids()
    print(f"  {len(ds):,} windows")

    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True)

    all_labels, all_scores, all_attacks, all_utts = [], [], [], []
    with torch.no_grad():
        for batch_idx, (audio, labels, attacks, _gen_idx, utts) in enumerate(loader):
            audio = audio.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                out = model(audio)
            probs = F.softmax(out["logits"].float(), dim=-1)
            all_labels.extend(labels.numpy())
            all_scores.extend(probs[:, 1].cpu().numpy())
            all_attacks.extend(attacks.numpy())
            all_utts.extend(utts.numpy())
            if batch_idx % 20 == 0:
                print(f"  batch [{batch_idx}/{len(loader)}]")

    # Collapse multi-window clips to one score per utterance (mean), same as
    # validate_epoch, then run the SAME aggregation again keyed on generator_id
    # and attack_id so all three line up index-for-index with agg_labels.
    agg_labels, agg_scores, agg_attacks, _ = aggregate_by_utterance(
        all_utts, all_labels, all_scores, all_attacks, ids)
    _, _, _, agg_gens = aggregate_by_utterance(
        all_utts, all_labels, all_scores, all_attacks, gens)

    import numpy as np
    labels_np = np.asarray(agg_labels)
    scores_np = np.asarray(agg_scores)
    attacks_np = np.asarray(agg_attacks)
    gens_np = np.asarray(agg_gens, dtype=object)
    preds_np = (scores_np >= thr).astype(int)

    def accuracy(mask, want_pred):
        """% of rows under `mask` where the prediction equals want_pred."""
        n = int(mask.sum())
        if n == 0:
            return float("nan"), 0
        correct = int(((preds_np == want_pred) & mask).sum())
        return 100.0 * correct / n, n

    real_mask = labels_np == 0
    tts_mask = (labels_np == 1) & (attacks_np == ATTACK_TO_IDX["TTS"])
    clone_mask = (labels_np == 1) & (attacks_np == ATTACK_TO_IDX["CLONE"])

    real_acc, real_n = accuracy(real_mask, 0)
    tts_acc, tts_n = accuracy(tts_mask, 1)
    clone_acc, clone_n = accuracy(clone_mask, 1)
    overall_acc = 100.0 * float((preds_np == labels_np).mean())

    print(f"\n{'=' * 62}")
    print(f"V5 EVALUATION -- {len(agg_labels):,} utterances "
          f"(from {len(all_labels):,} windows)")
    print(f"{'=' * 62}")
    print(f"Overall accuracy: {overall_acc:6.2f}%  (n={len(agg_labels):,})\n")
    print(f"  REAL   correctly identified as real: {real_acc:6.2f}%  (n={real_n:,})")
    print(f"  TTS    correctly identified as fake: {tts_acc:6.2f}%  (n={tts_n:,})")
    print(f"  CLONE  correctly identified as fake: {clone_acc:6.2f}%  (n={clone_n:,})")

    # Per-generator breakdown: CLONE above blends chatterbox:clone (the actual
    # target) with the asvspoof5:* control slice. Split them so a strong
    # asvspoof5 number can't hide a weak chatterbox one, or vice versa.
    print("\n  Per-generator breakdown:")
    spoof_gens = sorted(set(gens_np[labels_np == 1]) - {""})
    for gen in spoof_gens:
        mask = (labels_np == 1) & (gens_np == gen)
        acc, n = accuracy(mask, 1)
        star = "  <- TARGET" if gen == "chatterbox:clone" else ""
        print(f"    {gen:<24} {acc:6.2f}%  (n={n:,}){star}")

    print(f"{'=' * 62}")
    print("NOTE: this manifest's train/dev speakers overlap by design "
          "(build_v5_dataset.py).\nThese numbers reflect recognition of "
          "Chatterbox clones of TRAINED speakers, not\ngeneralization to new "
          "speakers or generators.")

    return {
        "overall_accuracy": overall_acc,
        "real_accuracy": real_acc, "real_n": real_n,
        "tts_accuracy": tts_acc, "tts_n": tts_n,
        "clone_accuracy": clone_acc, "clone_n": clone_n,
        "threshold": thr,
        "per_generator": {
            gen: accuracy((labels_np == 1) & (gens_np == gen), 1)[0]
            for gen in spoof_gens
        },
    }


if __name__ == "__main__":
    evaluate_model()
