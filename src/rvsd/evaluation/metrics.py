"""ASVspoof 5 Track 1 metrics in FP64. Convention: higher score means more likely spoof; label 1 is spoof.

The ROC and isotonic (PAV) routines are written against numpy alone so the package needs no scikit-learn;
they reproduce ``sklearn.metrics.roc_curve(drop_intermediate=False)`` and ``IsotonicRegression`` at the
training points, which is what the archived numbers were computed with.
"""
from __future__ import annotations

import math

import numpy as np

from ..constants import DCF_C_FA, DCF_C_MISS, DCF_LLR_THRESHOLD, DCF_P_SPOOF


def _check(labels, scores) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.shape != s.shape or y.ndim != 1:
        raise ValueError("labels and scores must be 1-D arrays of equal length")
    return y, s


def rates(labels, scores) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(false_accept_of_real_as_spoof, miss_of_spoof, thresholds)`` over every distinct threshold.

    The first point (threshold ``inf``) rejects nothing. Element ``i`` classifies ``score >= thresholds[i]``
    as spoof.
    """
    y, s = _check(labels, scores)
    if y.size == 0 or np.unique(y).size != 2:
        raise ValueError("Metrics require both bona fide (0) and spoof (1) labels")
    if not np.all(np.isfinite(s)):
        raise ValueError("Non-finite scores encountered")
    order = np.argsort(s, kind="mergesort")[::-1]
    s_sorted, y_sorted = s[order], y[order]
    distinct = np.where(np.diff(s_sorted))[0]
    idx = np.r_[distinct, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[idx].astype(np.float64)
    fps = (1 + idx - tps).astype(np.float64)
    tps, fps = np.r_[0.0, tps], np.r_[0.0, fps]
    thresholds = np.r_[np.inf, s_sorted[idx]]
    return fps / fps[-1], 1.0 - tps / tps[-1], thresholds


def eer(labels, scores) -> tuple[float, float]:
    fpr, fnr, thresholds = rates(labels, scores)
    delta = fpr - fnr
    idx_min = int(np.argmin(np.abs(delta)))
    thr = float(thresholds[idx_min])
    crossings = np.flatnonzero(delta[:-1] * delta[1:] <= 0)
    if len(crossings) == 0:
        return float(0.5 * (fpr[idx_min] + fnr[idx_min])), thr
    i = int(crossings[0])
    w = 0.0 if delta[i] == delta[i + 1] else float(-delta[i] / (delta[i + 1] - delta[i]))
    return float(fpr[i] + w * (fpr[i + 1] - fpr[i])), thr


def min_dcf(
    labels, scores, p_spoof: float = DCF_P_SPOOF, c_miss: float = DCF_C_MISS, c_fa: float = DCF_C_FA
) -> tuple[float, float]:
    reject_real, accept_spoof, thresholds = rates(labels, scores)
    cost = c_miss * (1.0 - p_spoof) * reject_real + c_fa * p_spoof * accept_spoof
    norm = min(c_miss * (1.0 - p_spoof), c_fa * p_spoof)
    i = int(np.argmin(cost))
    return float(cost[i] / norm), float(thresholds[i])


def act_dcf(
    labels,
    scores,
    thr: float | None = None,
    p_spoof: float = DCF_P_SPOOF,
    c_miss: float = DCF_C_MISS,
    c_fa: float = DCF_C_FA,
) -> float:
    """Normalised DCF at a fixed decision threshold (default: the Bayes LLR threshold of the cost model)."""
    y, s = _check(labels, scores)
    real, spoof = y == 0, y == 1
    if not real.any() or not spoof.any():
        raise ValueError("act_dcf requires both classes")
    cutoff = DCF_LLR_THRESHOLD if thr is None else float(thr)
    reject_real = float(np.mean(s[real] >= cutoff))
    accept_spoof = float(np.mean(s[spoof] < cutoff))
    norm = min(c_miss * (1.0 - p_spoof), c_fa * p_spoof)
    return float((c_miss * (1.0 - p_spoof) * reject_real + c_fa * p_spoof * accept_spoof) / norm)


def cllr(labels, scores) -> float:
    """Log-likelihood-ratio cost; scores are LLRs with higher meaning spoof."""
    y, s = _check(labels, scores)
    real, spoof = s[y == 0], s[y == 1]
    if real.size == 0 or spoof.size == 0:
        raise ValueError("cllr requires both classes")
    ln2 = math.log(2.0)
    return 0.5 * (float(np.mean(np.logaddexp(0.0, real) / ln2)) + float(np.mean(np.logaddexp(0.0, -spoof) / ln2)))


def _pav_fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Isotonic (non-decreasing) regression of ``y`` on ``x`` evaluated at every ``x``."""
    order = np.argsort(x, kind="mergesort")
    xs, ys = x[order], y[order]
    ux, inverse = np.unique(xs, return_inverse=True)
    counts = np.bincount(inverse).astype(np.float64)
    means = np.bincount(inverse, weights=ys) / counts
    # Pool adjacent violators over the unique abscissae with their multiplicities as weights.
    vals, wts, sizes = [], [], []
    for m, w in zip(means, counts):
        vals.append(m), wts.append(w), sizes.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w2 = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w2
            wts[-2], sizes[-2] = w2, sizes[-2] + sizes[-1]
            vals.pop(), wts.pop(), sizes.pop()
    fitted_unique = np.repeat(np.asarray(vals), sizes)
    out = np.empty_like(y, dtype=np.float64)
    out[order] = fitted_unique[inverse]
    return out


def cllr_min(labels, scores) -> float:
    """Cllr after optimal monotone recalibration (pool-adjacent-violators)."""
    y, s = _check(labels, scores)
    n_real, n_spoof = int((y == 0).sum()), int((y == 1).sum())
    if n_real == 0 or n_spoof == 0:
        raise ValueError("cllr_min requires both classes")
    p = np.clip(_pav_fit(s, y.astype(np.float64)), 1e-12, 1.0 - 1e-12)
    llr_opt = np.log(p / (1.0 - p)) - math.log(n_spoof / n_real)
    return cllr(y, llr_opt)


def summarize(labels, scores, thr: float | None = None) -> dict[str, float | int]:
    y, s = _check(labels, scores)
    cutoff = DCF_LLR_THRESHOLD if thr is None else float(thr)
    return {
        "n": int(y.size),
        "n_bona_fide": int((y == 0).sum()),
        "n_spoof": int((y == 1).sum()),
        "eer": eer(y, s)[0],
        "min_dcf": min_dcf(y, s)[0],
        "act_dcf": act_dcf(y, s, thr=cutoff),
        "cllr": cllr(y, s),
        "cllr_min": cllr_min(y, s),
        "threshold": cutoff,
    }
