"""Equal Error Rate and the per-attack / per-family / per-codec breakdowns that
carry V6's generalization claim."""

from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_curve

from config import ATTACK_FAMILY


def compute_eer(labels, scores):
    """Equal Error Rate + the threshold it occurs at."""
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


def per_key_eer(labels, scores, keys, target):
    """EER for one key value (an attack_id or codec_id), scored against ALL real.

    Scoring each attack against the full bona fide pool -- rather than against only
    the real clips that happen to share its subset -- is what makes the numbers
    comparable across attacks: the false-alarm side is held fixed, so the only thing
    moving between attacks is how well that generator is detected.
    """
    labels, scores = np.asarray(labels), np.asarray(scores)
    keys = np.asarray(keys, dtype=object)

    keep = (labels == 0) | ((labels == 1) & (keys == target))
    n_spoof = int(((labels == 1) & (keys == target)).sum())
    if n_spoof == 0 or len(np.unique(labels[keep])) < 2:
        return float("nan"), 0
    eer, _ = compute_eer(labels[keep], scores[keep])
    return eer, n_spoof


def per_family_eer(labels, scores, attack_ids, family):
    """EER for one attack family (TTS / CLONE / VC / ADVERSARIAL), vs all real."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    attack_ids = np.asarray(attack_ids, dtype=object)

    in_family = np.array([ATTACK_FAMILY.get(str(a), "") == family for a in attack_ids])
    keep = (labels == 0) | ((labels == 1) & in_family)
    n_spoof = int(((labels == 1) & in_family).sum())
    if n_spoof == 0 or len(np.unique(labels[keep])) < 2:
        return float("nan"), 0
    eer, _ = compute_eer(labels[keep], scores[keep])
    return eer, n_spoof


def breakdown(labels, scores, keys, min_n=1):
    """{key: {"eer", "n"}} over every distinct spoof key present."""
    labels_np = np.asarray(labels)
    keys_np = np.asarray(keys, dtype=object)
    present = sorted({str(k) for k, lb in zip(keys_np, labels_np) if lb == 1 and str(k)})

    out = {}
    for key in present:
        eer, n = per_key_eer(labels, scores, keys, key)
        if n >= min_n:
            out[key] = {"eer": eer, "n": n}
    return out


def aggregate_by_utterance(utt_ids, labels, scores, *parallel):
    """Collapse per-window scores to one score per utterance (mean).
    Any number of parallel per-item lists are carried through, taking the first
    window's value for each utterance."""
    order = defaultdict(list)
    for i, u in enumerate(utt_ids):
        order[u].append(i)

    out_labels, out_scores = [], []
    out_parallel = [[] for _ in parallel]
    for u, idxs in order.items():
        out_scores.append(float(np.mean([scores[i] for i in idxs])))
        out_labels.append(labels[idxs[0]])
        for slot, seq in zip(out_parallel, parallel):
            slot.append(seq[idxs[0]] if seq is not None else "")
    return (out_labels, out_scores, *out_parallel)


def accuracy_at(labels, scores, threshold):
    """(overall, real, spoof) accuracy at a fixed operating point."""
    labels_np = np.asarray(labels)
    preds = (np.asarray(scores) >= threshold).astype(int)
    overall = float((preds == labels_np).mean()) if len(labels_np) else float("nan")

    def side(mask, want):
        n = int(mask.sum())
        return (float(((preds == want) & mask).sum()) / n if n else float("nan"), n)

    real_acc, n_real = side(labels_np == 0, 0)
    spoof_acc, n_spoof = side(labels_np == 1, 1)
    return {"overall": overall, "real": real_acc, "n_real": n_real,
            "spoof": spoof_acc, "n_spoof": n_spoof}


def grad_norm(params):
    """L2 norm of gradients for a parameter group."""
    total = sum(p.grad.data.norm(2).item() ** 2 for p in params if p.grad is not None)
    return total ** 0.5
