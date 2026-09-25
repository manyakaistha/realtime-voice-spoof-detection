"""EER, normalized minDCF, and diagnostic attack and codec breakdowns."""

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


def compute_min_dcf(labels, spoof_scores, p_spoof=0.05, c_miss=1.0, c_fa=10.0):
    """ASVspoof5 Track 1 normalized minDCF, with larger scores meaning spoof.

    The official submission convention is larger scores meaning bona fide. Its
    miss is a rejected real clip, and its false alarm is an accepted spoof.
    Reversing score direction gives cost = real FPR + spoof FNR here.
    """
    labels = np.asarray(labels)
    spoof_scores = np.asarray(spoof_scores)
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return float("nan"), float("nan")
    real_false_alarm, spoof_detected, thresholds = roc_curve(
        labels, spoof_scores, pos_label=1)
    spoof_miss = 1.0 - spoof_detected
    cost = c_miss * (1.0 - p_spoof) * real_false_alarm + c_fa * p_spoof * spoof_miss
    normalizer = min(c_miss * (1.0 - p_spoof), c_fa * p_spoof)
    index = int(np.argmin(cost))
    return float(cost[index] / normalizer), float(thresholds[index])


def dcf_at_threshold(labels, spoof_scores, threshold,
                     p_spoof=0.05, c_miss=1.0, c_fa=10.0):
    """Normalized Track 1 DCF at a threshold fixed before scoring eval."""
    labels = np.asarray(labels)
    scores = np.asarray(spoof_scores)
    real = labels == 0
    spoof = labels == 1
    if not real.any() or not spoof.any():
        return float("nan")
    p_reject_real = float(np.mean(scores[real] >= threshold))
    p_accept_spoof = float(np.mean(scores[spoof] < threshold))
    default = min(c_miss * (1 - p_spoof), c_fa * p_spoof)
    return ((c_miss * (1 - p_spoof) * p_reject_real +
             c_fa * p_spoof * p_accept_spoof) / default)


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
            keep = (labels_np == 0) | ((labels_np == 1) & (keys_np == key))
            min_dcf, _ = compute_min_dcf(labels_np[keep], np.asarray(scores)[keep])
            out[key] = {"eer": eer, "min_dcf": min_dcf, "n": n}
    return out


def matched_breakdown(labels, scores, keys, min_n=1):
    """EER inside each channel group, with bona fide and spoof on that channel.

    A codec EER against *all* real clips mixes channel shift into the false-alarm
    side and is not a codec-conditional detection measure.
    """
    labels_np = np.asarray(labels)
    scores_np = np.asarray(scores)
    keys_np = np.asarray(keys, dtype=object)
    out = {}
    for key in sorted({str(k) for k in keys_np}):
        keep = keys_np == key
        n_real = int(((labels_np == 0) & keep).sum())
        n_spoof = int(((labels_np == 1) & keep).sum())
        if min(n_real, n_spoof) < min_n:
            continue
        eer, _ = compute_eer(labels_np[keep], scores_np[keep])
        out[key or "uncompressed"] = {"eer": eer, "n_real": n_real,
                                      "n_spoof": n_spoof}
    return out


def robust_selection_score(pooled_min_dcf, per_attack):
    """Select on a fixed blend of pooled and worst unseen-attack minDCF."""
    attack_costs = [v["min_dcf"] for v in per_attack.values()
                    if np.isfinite(v["min_dcf"])]
    if not attack_costs or not np.isfinite(pooled_min_dcf):
        return float("nan")
    return float(0.5 * pooled_min_dcf + 0.5 * max(attack_costs))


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
