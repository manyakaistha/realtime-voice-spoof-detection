"""Equal Error Rate, per-attack / per-attack-ID breakdowns, and gradient-norm logging."""

from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_curve

from config import ATTACK_TO_IDX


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


def per_attack_eer(labels, scores, attacks, attack_name):
    """EER for one attack family, scored against all real samples."""
    labels, scores, attacks = np.asarray(labels), np.asarray(scores), np.asarray(attacks)
    target_idx = ATTACK_TO_IDX[attack_name]
    keep = (labels == 0) | ((labels == 1) & (attacks == target_idx))
    if keep.sum() == 0 or len(np.unique(labels[keep])) < 2:
        return float("nan")
    eer, _ = compute_eer(labels[keep], scores[keep])
    return eer


def per_attack_id_eer(labels, scores, attack_ids, target_id):
    """EER for one specific ASVspoof attack ID (e.g. A13), vs all real."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    attack_ids = np.asarray(attack_ids, dtype=object)
    keep = (labels == 0) | ((labels == 1) & (attack_ids == target_id))
    n_spoof = int(((labels == 1) & (attack_ids == target_id)).sum())
    if n_spoof == 0 or len(np.unique(labels[keep])) < 2:
        return float("nan"), 0
    eer, _ = compute_eer(labels[keep], scores[keep])
    return eer, n_spoof


def aggregate_by_utterance(utt_ids, labels, scores, attacks, attack_ids):
    """Collapse per-window scores to one score per utterance (mean)."""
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


def grad_norm(params):
    """L2 norm of gradients for a parameter group."""
    total = sum(p.grad.data.norm(2).item() ** 2 for p in params if p.grad is not None)
    return total ** 0.5
