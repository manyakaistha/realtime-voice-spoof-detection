"""Utterance-level detection measures with larger score meaning spoof."""
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_curve


def rates(labels, scores):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if labels.size == 0 or np.unique(labels).size != 2:
        raise ValueError("Metrics require both bona fide and spoof utterances")
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1,
                                      drop_intermediate=False)
    return fpr, 1 - tpr, thresholds


def eer(labels, scores):
    fpr, fnr, thresholds = rates(labels, scores)
    delta = fpr - fnr
    operating_threshold = float(thresholds[int(np.argmin(np.abs(delta)))])
    crossings = np.flatnonzero(delta[:-1] * delta[1:] <= 0)
    if not len(crossings):
        i = int(np.argmin(np.abs(delta)))
        return float((fpr[i] + fnr[i]) / 2), operating_threshold
    i = int(crossings[0])
    weight = 0.0 if delta[i] == delta[i + 1] else -delta[i] / (delta[i + 1] - delta[i])
    return float(fpr[i] + weight * (fpr[i + 1] - fpr[i])), operating_threshold


def min_dcf(labels, scores, p_spoof=0.05, c_miss=1.0, c_fa=10.0):
    """ASVspoof5 Track 1 normalized cost in the spoof-high score direction."""
    reject_real, accept_spoof, thresholds = rates(labels, scores)
    cost = c_miss * (1 - p_spoof) * reject_real + c_fa * p_spoof * accept_spoof
    norm = min(c_miss * (1 - p_spoof), c_fa * p_spoof)
    i = int(np.argmin(cost))
    return float(cost[i] / norm), float(thresholds[i])


def dcf_at(labels, scores, threshold, p_spoof=0.05, c_miss=1.0, c_fa=10.0):
    labels, scores = np.asarray(labels), np.asarray(scores)
    real, spoof = labels == 0, labels == 1
    if not real.any() or not spoof.any():
        raise ValueError("DCF requires both classes")
    reject_real = np.mean(scores[real] >= threshold)
    accept_spoof = np.mean(scores[spoof] < threshold)
    norm = min(c_miss * (1 - p_spoof), c_fa * p_spoof)
    return float((c_miss * (1 - p_spoof) * reject_real +
                  c_fa * p_spoof * accept_spoof) / norm)


def aggregate(utterance_ids, labels, *arrays):
    groups = defaultdict(list)
    for i, utt in enumerate(utterance_ids):
        groups[int(utt)].append(i)
    out_labels = []
    out_arrays = [[] for _ in arrays]
    for idxs in groups.values():
        out_labels.append(int(labels[idxs[0]]))
        for output, arr in zip(out_arrays, arrays):
            output.append(float(np.mean(np.asarray(arr)[idxs])))
    return out_labels, *out_arrays, list(groups)


def per_attack(labels, scores, attacks):
    labels, scores, attacks = np.asarray(labels), np.asarray(scores), np.asarray(attacks)
    out = {}
    for attack in sorted(set(attacks[labels == 1])):
        if not str(attack):
            continue
        keep = (labels == 0) | ((labels == 1) & (attacks == attack))
        attack_eer, _ = eer(labels[keep], scores[keep])
        attack_dcf, _ = min_dcf(labels[keep], scores[keep])
        out[str(attack)] = {"eer": attack_eer, "min_dcf": attack_dcf,
                            "n": int(((labels == 1) & (attacks == attack)).sum())}
    return out


def per_codec(labels, scores, codecs):
    labels, scores, codecs = np.asarray(labels), np.asarray(scores), np.asarray(codecs)
    out = {}
    for codec in sorted(set(codecs)):
        keep = codecs == codec
        n_real = int(((labels == 0) & keep).sum())
        n_spoof = int(((labels == 1) & keep).sum())
        if min(n_real, n_spoof) == 0:
            continue
        out[str(codec) or "uncompressed"] = {"eer": eer(labels[keep], scores[keep])[0],
                                               "min_dcf": min_dcf(labels[keep], scores[keep])[0],
                                               "n_real": n_real, "n_spoof": n_spoof}
    return out


def per_family(labels, scores, attacks, family_map):
    labels, scores, attacks = np.asarray(labels), np.asarray(scores), np.asarray(attacks)
    out = {}
    for family in sorted(set(family_map.values())):
        in_family = np.array([family_map.get(str(a)) == family for a in attacks])
        keep = (labels == 0) | ((labels == 1) & in_family)
        if not ((labels == 1) & in_family).any():
            continue
        out[family] = {"eer": eer(labels[keep], scores[keep])[0],
                       "min_dcf": min_dcf(labels[keep], scores[keep])[0],
                       "n": int(((labels == 1) & in_family).sum())}
    return out


def selection_score(pooled_eer, attacks):
    """Generalization score: pooled EER plus the three hardest unseen attacks."""
    hardest = sorted((v["eer"] for v in attacks.values()), reverse=True)[:3]
    return float(0.6 * pooled_eer + 0.4 * np.mean(hardest))
