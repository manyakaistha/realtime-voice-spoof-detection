"""BOSARIS-style linear score fusion with a ridge penalty and a 1-D recalibration.

Applying a frozen calibrator is a standardise-then-affine map of the per-member scores. ``fit_ridge_recalib``
reproduces how the V14 artifact was produced: a prior-weighted logistic regression with non-negative member
weights and an L2 penalty, followed by an unpenalised slope/bias recalibration that is folded back into the
weights so the deployed form stays a single affine map.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ..constants import DCF_P_SPOOF


def blend_model_scores(logit, mil_logit, mil_alpha: float) -> np.ndarray:
    """``(1 - a) * logit + a * mil_logit``; ``a = 0`` returns the plain logit."""
    a = float(mil_alpha)
    if not 0.0 <= a <= 1.0:
        raise ValueError(f"mil_alpha must be in [0, 1], got {a}")
    base = np.asarray(logit, dtype=np.float64)
    if a == 0.0:
        return base
    return (1.0 - a) * base + a * np.asarray(mil_logit, dtype=np.float64)


def validate_score_only(cal: dict) -> None:
    names = cal["model_names"]
    if cal.get("score_direction") != "higher_is_spoof":
        raise ValueError(f"Unsupported score_direction {cal.get('score_direction')!r}")
    if list(cal["feature_names"]) != list(names) or len(set(names)) != len(names):
        raise ValueError("Calibrator must be score-only with unique member names")
    for key in ("means", "stds", "weights"):
        if len(cal[key]) != len(names) or not np.isfinite(cal[key]).all():
            raise ValueError(f"Invalid calibrator {key}")
    if min(cal["stds"]) <= 0 or not math.isfinite(cal["bias"]):
        raise ValueError("Invalid calibrator scale or bias")


def apply_ridge_calibrator(cal: dict, member_scores: Mapping[str, Sequence[float]]) -> np.ndarray:
    """LLR (higher = spoof) from per-member blended scores, one array per member in ``cal['model_names']``."""
    validate_score_only(cal)
    x = np.column_stack([np.asarray(member_scores[n], dtype=np.float64) for n in cal["model_names"]])
    if not np.isfinite(x).all():
        raise ValueError("Calibration inputs must be finite")
    z = (x - np.asarray(cal["means"])) / np.asarray(cal["stds"])
    return z @ np.asarray(cal["weights"]) + cal["bias"]


def _fit(x: np.ndarray, y: np.ndarray, n_models: int, lam: float, qlam: float) -> dict:
    if len(np.unique(y)) != 2:
        raise ValueError("Calibration requires both classes")
    mean, std = x.mean(axis=0), x.std(axis=0)
    std = np.where(std < 1e-10, 1.0, std)
    z = (x - mean) / std
    prior = math.log(DCF_P_SPOOF / (1 - DCF_P_SPOOF))
    sample_weight = np.where(y == 1, DCF_P_SPOOF / (y == 1).sum(), (1 - DCF_P_SPOOF) / (y == 0).sum())
    penalty = np.array([lam] * n_models + [qlam] * (x.shape[1] - n_models))

    def objective(theta):
        posterior = z @ theta[1:] + theta[0] + prior
        loss = np.sum(sample_weight * (np.logaddexp(0.0, posterior) - y * posterior))
        residual = sample_weight * (expit(posterior) - y)
        return loss + 0.5 * np.sum(penalty * theta[1:] ** 2), np.r_[residual.sum(), z.T @ residual + penalty * theta[1:]]

    result = minimize(
        objective, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B",
        bounds=[(None, None)] + [(0.0, None)] * n_models + [(None, None)] * (x.shape[1] - n_models),
        options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-8},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Calibration optimizer failed: {result.message}")
    return {"means": mean.tolist(), "stds": std.tolist(), "weights": result.x[1:].tolist(), "bias": float(result.x[0])}


def predict(fit: dict, x: np.ndarray) -> np.ndarray:
    return ((x - np.array(fit["means"])) / np.array(fit["stds"])) @ np.array(fit["weights"]) + fit["bias"]


def fit_ridge_recalib(x: np.ndarray, y: np.ndarray, lam: float) -> dict:
    """Two-step fit over ``x[N, n_models]`` and labels ``y`` (1 = spoof); returns a score-only artifact core."""
    n_models = x.shape[1]
    fit1 = _fit(x, y, n_models, lam, 1.0)
    u = predict(fit1, x)[:, None]
    fit2 = _fit(u, y, 1, 1e-6, 1.0)
    scale = float(fit2["weights"][0]) / float(fit2["stds"][0])
    weights = [float(w) * scale for w in fit1["weights"]]
    bias = (float(fit1["bias"]) - float(fit2["means"][0])) * scale + float(fit2["bias"])
    out = {
        "means": fit1["means"], "stds": fit1["stds"], "weights": weights, "bias": bias,
        "regularization": {"lambda": float(lam), "recalib_lambda": 1e-6, "recalib_scale": float(scale)},
    }
    if not np.allclose(predict(out, x), predict(fit2, u), atol=1e-10, rtol=1e-10):
        raise RuntimeError("Algebraic collapse mismatch in fit_ridge_recalib")
    return out
