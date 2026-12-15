"""Quality-routed mixture of ridge calibrators with a soft-min feature (``softmin_moe``).

Member scores are standardised, a soft-min over members is appended as a fourth feature, and the result is
mapped by one affine calibrator per channel group (clean, narrowband DSP, wideband DSP, neural codec,
compound). A multinomial logistic router over seven signal-quality features gives group probabilities; the
output LLR is the probability-weighted mix of the group outputs. Inputs the router cannot support (too short,
silent, non-finite features) fall back to the global affine map. Every map is monotone increasing in each
member score, so the fusion cannot invert a member's ranking.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from scipy.special import expit, logsumexp

from .quality_features import QUALITY_FEATURES


def softmax_probs(router: dict, feats: np.ndarray) -> np.ndarray:
    z = (feats - np.asarray(router["feature_means"])) / np.asarray(router["feature_stds"])
    classes = router["classes"]
    if len(classes) == 1:
        return np.ones((len(feats), 1))
    logits = z @ np.asarray(router["coef"]).T + np.asarray(router["intercept"])
    if len(classes) == 2:  # one logit row is stored for the second class
        p1 = expit(logits[:, 0])
        return np.column_stack([1.0 - p1, p1])
    return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))


def apply_softmin_moe(
    cal: dict,
    member_scores: Mapping[str, Sequence[float]],
    features: np.ndarray,
    supported: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """LLR (higher = spoof) plus routing diagnostics.

    ``features`` is ``[N, 7]`` in ``QUALITY_FEATURES`` order and ``supported`` marks rows the router may use.
    """
    names = cal["model_names"]
    router = cal["router"]
    if router.get("router_type") != "softmin_moe":
        raise ValueError(f"Not a softmin_moe calibrator: {router.get('router_type')!r}")
    if list(router["feature_names"]) != list(QUALITY_FEATURES):
        raise ValueError("Calibrator router features differ from this extractor")
    x = np.column_stack([np.asarray(member_scores[n], dtype=np.float64) for n in names])
    if not np.isfinite(x).all():
        raise ValueError("Calibration inputs must be finite")
    mu = np.asarray(cal["means"], dtype=np.float64)
    sd = np.asarray(cal["stds"], dtype=np.float64)
    if mu.shape != (len(names),) or sd.shape != (len(names),) or (sd <= 0).any():
        raise ValueError("Invalid softmin_moe calibrator normalization parameters")
    beta = float(router["softmin_beta"])
    if not math.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"Invalid softmin_beta {beta!r}")
    z = (x - mu) / sd
    phi = np.hstack([z, -logsumexp(-beta * z, axis=1, keepdims=True) / beta])
    global_llr = phi @ np.asarray(router["global_weights"], dtype=np.float64) + float(router["global_bias"])

    feats = np.asarray(features, dtype=np.float64).reshape(len(x), len(QUALITY_FEATURES))
    ok = np.asarray(supported, dtype=bool) & np.isfinite(feats).all(axis=1)
    classes = router["classes"]
    probs = np.zeros((len(x), len(classes)))
    if ok.any():
        probs[ok] = softmax_probs(router, feats[ok])
    conf = probs.max(axis=1)
    preds = np.column_stack([
        phi @ np.asarray(router["group_weights"][g], dtype=np.float64) + float(router["group_biases"][g])
        for g in classes
    ])
    use = ok & (conf >= float(router.get("confidence_threshold", 0.0)))
    llr = np.where(use, (probs * preds).sum(axis=1), global_llr)
    group = np.where(ok, np.asarray(classes, dtype=object)[probs.argmax(axis=1)], "")
    return llr, {"router_applied": use, "router_confidence": conf, "router_group": group, "global_llr": global_llr}
