"""V15 Step 5: dev-only speaker-disjoint calibration, positive ridge fusion and an optional quality router.

Only the frozen ``cal_0..cal_4`` speaker folds of ``experiments/v15/dev_split.json`` are used. The
checkpoint-panel (``ckpt``) rows are dropped before any validation, fit, selection or threshold choice.

Hypotheses, all scored on the five frozen outer folds (each outer fit also excludes one held spoof attack):

* **H1** frozen V14 trio + positive ridge LLR fusion (V14 ``bosaris_ridge_recalib`` recipe).
* **H2** V14 trio with the V15 Nes2Net candidate replacing the V14 Nes2Net.
* **H3** H2 plus a shrunk, quality-aware affine router chosen on inner folds (optional).
* **H4** WavLM + V15 Nes2Net duo, reported against H2 and selected only for ``--deploy-variant duo_fp16``.

The winner is refit on all calibration speakers and frozen as ``stage5_v15_calibrator_frozen.json``
together with a hash-locked ``candidate_lock.json``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

os.environ["WANDB_MODE"] = "offline"

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from src.v14.audio_ops import IndexedAudioReader
from src.v14.calibrate_ensemble import CalibratedEnsembleArtifact, _fit_ridge_recalib, _predict, apply_calibrator
from src.v14.metrics import act_dcf, cllr, cllr_min, eer, fpr_at_fnr, min_dcf

from .config import (
    CLIP_SAMPLES, DCF_C_FA, DCF_C_MISS, DCF_LLR_THRESHOLD, DCF_P_SPOOF, EVAL_MAX_WINDOWS, OPERATIONAL_MIL_ALPHA, REPO_ROOT,
    SAMPLE_RATE, V14_FROZEN_SPECS,
)
from .train import (
    _canonical_identity, _complete, _resolve_input_file, finish_offline_run, init_offline_run, sha256_file,
    write_json,
)

SCHEMA_VERSION = "v15-stage5-calibrator/1"
LOCK_SCHEMA_VERSION = "v15-candidate-lock/1"
DEFAULT_DEV_SPLIT = REPO_ROOT / "experiments/v15/dev_split.json"
# experiments/v15/preregistration.json :: dev_split.sha256
DEV_SPLIT_SHA256 = "caedfa3b54bbe93ee520e918eb84c86a8bd053953462f7b81696b429d37933b6"
N_CAL_FOLDS = 5
CAL_PARTITIONS = tuple(f"cal_{k}" for k in range(N_CAL_FOLDS))
V14_TRIO = ("v14-w2-xlsr-aasist", "v14-w2-wavlmlarge-mhfa", "v14-w3-xlsr-nes2net-hard")
V14_AASIST, V14_WAVLM, V14_NES2NET = V14_TRIO
DEPLOY_VARIANTS = ("default_trio_fp16", "shared_xlsr_trio_fp16", "duo_fp16")
RIDGE_LAMBDAS = (1e-4, 5e-4, 1e-3, 3e-3, 1e-2)  # src/v14/calibrate_ensemble.RIDGE_RECALIB_LAMS
SUBGROUP_REL_MAX = 1.10
ROUTER_CONFIDENCE_GRID = (0.6, 0.8, 0.9)
ROUTER_SHRINKAGE_GRID = (0.01, 0.1, 1.0)
PRIOR_LOGIT = math.log(DCF_P_SPOOF / (1.0 - DCF_P_SPOOF))

# --------------------------------------------------------------------------------------------------
# Shared inexpensive signal-quality features (also used verbatim by eval_confirm at inference time)
# --------------------------------------------------------------------------------------------------
QUALITY_EXTRACTOR_VERSION = "v15-quality-1"
QUALITY_FEATURES = (
    "spectral_rolloff_85_hz", "low_band_ratio_0_1k", "mid_band_ratio_1_4k", "high_band_ratio_4_8k",
    "clipping_frac", "voicing_active_frac", "zero_crossing_rate",
)
QUALITY_MIN_SAMPLES = SAMPLE_RATE // 2  # shorter host PCM is "unsupported" and falls back to the global map
_FFT_SIZE, _FFT_HOP, _RMS_FRAME = 512, 256, 320


def extract_quality_features(pcm, sr: int = SAMPLE_RATE) -> dict[str, float]:
    """Seven label-free features of the first Stage 5 window (``pcm[:64000]``) of decoded 16 kHz PCM.

    No channel tag, codec ID or attack label is read. Two bookkeeping keys, ``n_samples`` and ``rms``,
    drive :func:`quality_supported`; they are not router inputs.
    """
    if int(sr) != SAMPLE_RATE:
        raise ValueError(f"Quality features expect {SAMPLE_RATE} Hz PCM, got {sr}")
    x = torch.as_tensor(pcm).detach().cpu().double().numpy() if isinstance(pcm, torch.Tensor) else np.asarray(pcm, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=0 if x.shape[0] < x.shape[1] else 1)
    x = x.reshape(-1)[:CLIP_SAMPLES]
    n = int(x.size)
    nan = {name: float("nan") for name in QUALITY_FEATURES}
    if n == 0 or not np.isfinite(x).all():
        return {**nan, "n_samples": float(n), "rms": float("nan")}
    rms = float(np.sqrt(np.mean(x * x)))
    frames_src = x if n >= _FFT_SIZE else np.pad(x, (0, _FFT_SIZE - n))
    frames = np.lib.stride_tricks.sliding_window_view(frames_src, _FFT_SIZE)[::_FFT_HOP]
    power = np.mean(np.abs(np.fft.rfft(frames * np.hanning(_FFT_SIZE)[None, :], axis=-1)) ** 2, axis=0)
    freqs = np.fft.rfftfreq(_FFT_SIZE, d=1.0 / SAMPLE_RATE)
    total = float(power.sum())
    if total > 1e-20:
        cumulative = np.cumsum(power) / total
        rolloff = float(freqs[min(int(np.searchsorted(cumulative, 0.85)), len(freqs) - 1)])
        low = float(power[freqs <= 1000.0].sum() / total)
        mid = float(power[(freqs > 1000.0) & (freqs <= 4000.0)].sum() / total)
        high = float(power[(freqs > 4000.0) & (freqs <= 8000.0)].sum() / total)
    else:
        rolloff = low = mid = high = 0.0
    n_frames = max(1, n // _RMS_FRAME)
    framed = np.pad(x, (0, max(0, n_frames * _RMS_FRAME - n)))[: n_frames * _RMS_FRAME].reshape(n_frames, _RMS_FRAME)
    frame_rms = np.sqrt(np.mean(framed * framed, axis=1))
    nonzero = frame_rms[frame_rms > 0]
    floor = max(1e-4, 0.1 * float(np.median(nonzero))) if nonzero.size else 1e-4
    zcr = float(np.mean(np.signbit(x[1:]) != np.signbit(x[:-1]))) if n > 1 else 0.0
    return {
        "spectral_rolloff_85_hz": rolloff, "low_band_ratio_0_1k": low, "mid_band_ratio_1_4k": mid,
        "high_band_ratio_4_8k": high, "clipping_frac": float(np.mean(np.abs(x) >= 0.99)),
        "voicing_active_frac": float(np.mean(frame_rms > floor)), "zero_crossing_rate": zcr,
        "n_samples": float(n), "rms": rms,
    }


def quality_supported(features: dict[str, float]) -> bool:
    values = [features.get(name) for name in QUALITY_FEATURES]
    return (all(v is not None and math.isfinite(v) for v in values)
            and float(features.get("n_samples", 0)) >= QUALITY_MIN_SAMPLES
            and math.isfinite(float(features.get("rms", float("nan")))) and float(features["rms"]) > 1e-6)


def load_host_pcm(*, path=None, shard_path=None, byte_offset=0, byte_length=0) -> np.ndarray:
    """Decoded 16 kHz mono PCM of Stage 5 window 0, i.e. samples ``[0, 64000)``, without padding.

    ``V14EvalDataset`` starts window 0 at sample 0 for both file and tar-shard rows, so this is exactly the
    host PCM of the first scored window.
    """
    has_shard = isinstance(shard_path, str) and bool(shard_path)
    has_path = isinstance(path, str) and bool(path)
    full = IndexedAudioReader.read_full(
        path=path if has_path and not has_shard else None, shard_path=shard_path if has_shard else None,
        byte_offset=int(byte_offset or 0), byte_length=int(byte_length or 0),
    )
    return full[:CLIP_SAMPLES].numpy().astype(np.float32, copy=False)


def quality_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """Extract quality features for every row of a frame with ``path`` and/or tar-shard columns."""
    def _int(value):
        return 0 if value is None or (isinstance(value, float) and not math.isfinite(value)) else int(value)

    records = []
    for row in rows.to_dict("records"):
        features = extract_quality_features(load_host_pcm(
            path=row.get("path"), shard_path=row.get("shard_path"),
            byte_offset=_int(row.get("byte_offset")), byte_length=_int(row.get("byte_length")),
        ))
        features["quality_supported"] = bool(quality_supported(features))
        records.append(features)
    return pd.DataFrame(records, index=rows.index)


# --------------------------------------------------------------------------------------------------
# Channel groups and the quality router
# --------------------------------------------------------------------------------------------------
CHANNEL_GROUPS = ("clean", "dsp_nb", "dsp_wb", "neural", "compound")
_GROUP_OF = {
    "clean": "clean", "C08": "dsp_nb", "C09": "dsp_nb", "C10": "dsp_nb",
    **{c: "dsp_wb" for c in ("C01", "C02", "C03", "C05", "C06")},
    **{c: "neural" for c in ("C04", "C07", "dac", "mimi")},
    **{c: "compound" for c in ("C11", "C11_proxy", "rir_musan_bt", "rir")},
}


def channel_group(condition: str) -> str:
    """Dev channel group used only as the router's training target. Unknown conditions fail closed."""
    key = str(condition)
    if key in _GROUP_OF:
        return _GROUP_OF[key]
    if key.startswith("rir"):
        return "compound"
    raise ValueError(f"Unknown dev condition {condition!r} for the quality router")


def _softmax_probs(router: dict, feats: np.ndarray) -> np.ndarray:
    z = (feats - np.asarray(router["feature_means"])) / np.asarray(router["feature_stds"])
    classes = router["classes"]
    if len(classes) == 1:
        return np.ones((len(feats), 1))
    logits = z @ np.asarray(router["coef"]).T + np.asarray(router["intercept"])
    if len(classes) == 2:  # sklearn stores one logit row for the second class
        p1 = expit(logits[:, 0])
        return np.column_stack([1.0 - p1, p1])
    return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))


def fit_router_classifier(feats: np.ndarray, groups: np.ndarray) -> dict:
    """Standardize inside the fit rows, then fit a multinomial logistic channel-group estimator."""
    from sklearn.linear_model import LogisticRegression

    if len(feats) == 0:
        raise ValueError("Router classifier requires supported fit rows")
    mean = feats.mean(axis=0)
    std = feats.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    classes = sorted(set(groups.tolist()))
    block = {"feature_names": list(QUALITY_FEATURES), "feature_means": mean.tolist(), "feature_stds": std.tolist(),
             "classes": classes, "coef": [], "intercept": []}
    if len(classes) > 1:
        clf = LogisticRegression(C=1.0, max_iter=5000, tol=1e-8)
        clf.fit((feats - mean) / std, groups)
        if list(clf.classes_) != classes:
            raise RuntimeError("Router class order disagrees with sorted groups")
        block["coef"] = clf.coef_.tolist()
        block["intercept"] = clf.intercept_.tolist()
    return block


def _fit_affine(s, y, lam, mu, sigma):
    """Prior-weighted logistic fit of ``s' = mu + a (s - mu) + sigma b`` with L2 pull to ``a=1, b=0``."""
    if not ((y == 0).any() and (y == 1).any()):
        return {"scale": 1.0, "intercept": 0.0, "fitted": False, "n": int(len(y))}
    w = np.where(y == 1, DCF_P_SPOOF / (y == 1).sum(), (1.0 - DCF_P_SPOOF) / (y == 0).sum())
    z = (s - mu) / sigma

    def objective(theta):
        a, b = theta
        post = mu + sigma * (a * z + b) + PRIOR_LOGIT
        loss = np.sum(w * (np.logaddexp(0.0, post) - y * post)) + lam * ((a - 1.0) ** 2 + b ** 2)
        r = w * (expit(post) - y) * sigma
        return loss, np.array([np.sum(r * z) + 2 * lam * (a - 1.0), np.sum(r) + 2 * lam * b])

    res = minimize(objective, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B",
                   bounds=[(1e-3, None), (None, None)], options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-9})
    if not np.isfinite(res.x).all():
        raise RuntimeError(f"Affine router map failed: {res.message}")
    return {"scale": float(res.x[0]), "intercept": float(res.x[1]), "fitted": True, "n": int(len(y))}


def fit_affine_maps(s, y, groups, lam) -> dict:
    mu = float(np.mean(s))
    sigma = float(np.std(s)) or 1.0
    maps = {g: _fit_affine(s[groups == g], y[groups == g], lam, mu, sigma) for g in CHANNEL_GROUPS}
    return {"score_mean": mu, "score_std": sigma, "shrinkage": float(lam), "maps": maps}


def apply_router(router: dict, s, feats, supported) -> tuple[np.ndarray, dict]:
    """Mix group-wise affine maps of the global LLR by router probabilities, else keep the global LLR."""
    s = np.asarray(s, dtype=np.float64)
    feats = np.asarray(feats, dtype=np.float64).reshape(len(s), len(QUALITY_FEATURES))
    supported = np.asarray(supported, dtype=bool) & np.isfinite(feats).all(axis=1)
    probs = np.zeros((len(s), len(router["classes"])))
    if supported.any():
        probs[supported] = _softmax_probs(router, feats[supported])
    conf = probs.max(axis=1)
    mu, sigma = router["score_mean"], router["score_std"]
    mapped = np.column_stack([
        mu + router["maps"][g]["scale"] * (s - mu) + sigma * router["maps"][g]["intercept"] for g in router["classes"]
    ])
    mixed = (probs * mapped).sum(axis=1)
    use = supported & (conf >= router["confidence_threshold"])
    out = np.where(use, mixed, s)
    group = np.where(supported, np.asarray(router["classes"], dtype=object)[probs.argmax(axis=1)], "")
    return out, {"router_applied": use, "router_confidence": conf, "router_group": group}


def _apply_softmin_moe_router(calibrator: dict, member_blended: dict, quality: pd.DataFrame | None = None) -> tuple[np.ndarray, dict]:
    """Strictly monotone soft-min augmented, quality-routed Mixture-of-Experts LLR calibrator."""
    names = calibrator["model_names"]
    router = calibrator["router"]
    x = np.column_stack([np.asarray(member_blended[n], dtype=np.float64) for n in names])
    if not np.isfinite(x).all():
        raise ValueError("Calibration inputs must be finite")
    mu = np.asarray(calibrator["means"], dtype=np.float64)
    sd = np.asarray(calibrator["stds"], dtype=np.float64)
    if mu.shape != (len(names),) or sd.shape != (len(names),) or (sd <= 0).any():
        raise ValueError("Invalid softmin_moe calibrator normalization parameters")
    z = (x - mu) / sd
    beta = float(router["softmin_beta"])
    if not math.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"Invalid softmin_beta {beta!r}")
    smin = -logsumexp(-beta * z, axis=1, keepdims=True) / beta
    phi = np.hstack([z, smin])
    w0 = np.asarray(router["global_weights"], dtype=np.float64)
    b0 = float(router["global_bias"])
    global_llr = phi @ w0 + b0
    if quality is None:
        raise ValueError("The locked calibrator enables the quality router, which requires quality features")
    feats = quality[list(QUALITY_FEATURES)].to_numpy(dtype=np.float64).reshape(len(x), len(QUALITY_FEATURES))
    supported = quality["quality_supported"].to_numpy(dtype=bool) & np.isfinite(feats).all(axis=1)
    probs = np.zeros((len(x), len(router["classes"])), dtype=np.float64)
    if supported.any():
        probs[supported] = _softmax_probs(router, feats[supported])
    conf = probs.max(axis=1)
    preds = np.column_stack([
        phi @ np.asarray(router["group_weights"][g], dtype=np.float64) + float(router["group_biases"][g])
        for g in router["classes"]
    ])
    mixed = (probs * preds).sum(axis=1)
    use = supported & (conf >= float(router.get("confidence_threshold", 0.0)))
    out = np.where(use, mixed, global_llr)
    group = np.where(supported, np.asarray(router["classes"], dtype=object)[probs.argmax(axis=1)], "")
    return out, {"router_applied": use, "router_confidence": conf, "router_group": group, "global_llr": global_llr}


def apply_v15_calibrator(calibrator: dict, member_blended: dict, quality: pd.DataFrame | None = None):
    """Frozen V15/V16 score path: positive ridge LLR (+ router) or quality-routed softmin_moe LLR.

    ``member_blended`` holds ``(1 - mil_alpha) * logit + mil_alpha * mil_logit`` per member (the V14 readout).
    Returns ``(llr, info)``; ``info`` is empty when no router is locked.
    """
    router = calibrator.get("router")
    if router and router.get("router_type") == "softmin_moe":
        return _apply_softmin_moe_router(calibrator, member_blended, quality)
    base = apply_calibrator(calibrator, {n: np.asarray(member_blended[n], dtype=np.float64) for n in calibrator["model_names"]})
    if not router:
        return base, {}
    if quality is None:
        raise ValueError("The locked calibrator enables the quality router, which requires quality features")
    feats = quality[list(QUALITY_FEATURES)].to_numpy(dtype=np.float64)
    supported = quality["quality_supported"].to_numpy(dtype=bool)
    out, info = apply_router(router, base, feats, supported)
    info["global_llr"] = base
    return out, info


# --------------------------------------------------------------------------------------------------
# Metrics, guards and the positive ridge recipe
# --------------------------------------------------------------------------------------------------
def _prior_ce(y, llr):
    post = llr + PRIOR_LOGIT
    return float(DCF_P_SPOOF * np.logaddexp(0, -post[y == 1]).mean()
                 + (1 - DCF_P_SPOOF) * np.logaddexp(0, post[y == 0]).mean())


def _both(y):
    return bool((y == 0).any() and (y == 1).any())


def score_block(y, s, thr=DCF_LLR_THRESHOLD) -> dict:
    return {
        "n": int(len(y)), "n_bona": int((y == 0).sum()), "n_spoof": int((y == 1).sum()),
        "eer": float(eer(y, s)[0]), "min_dcf": float(min_dcf(y, s)[0]), "act_dcf": float(act_dcf(y, s, thr=thr)),
        "cllr": float(cllr(y, s)), "cllr_min": float(cllr_min(y, s)), "fpr_at_1fnr": float(fpr_at_fnr(y, s, 0.01)),
    }


GUARD_METRICS = ("min_dcf_pooled", "min_dcf_within_fold", "act_dcf")
INNER_GUARD_METRICS = ("min_dcf_within_fold", "act_dcf")


def _metric_pair(y, base, cand, folds):
    """Pooled OOF minDCF and actDCF, plus the macro of within-fold minDCF.

    Each fold carries its own fitted map, so pooled OOF minDCF also measures fold-to-fold calibration offsets,
    while the within-fold value isolates what one frozen map does to ranking inside the group.
    """
    within = [f for f in sorted(set(folds.tolist())) if _both(y[folds == f])]
    if not within:
        raise ValueError("Subgroup has no fold with both classes")
    return {"base_min_dcf_pooled": float(min_dcf(y, base)[0]), "cand_min_dcf_pooled": float(min_dcf(y, cand)[0]),
            "base_min_dcf_within_fold": float(np.mean([min_dcf(y[folds == f], base[folds == f])[0] for f in within])),
            "cand_min_dcf_within_fold": float(np.mean([min_dcf(y[folds == f], cand[folds == f])[0] for f in within])),
            "base_act_dcf": float(act_dcf(y, base)), "cand_act_dcf": float(act_dcf(y, cand)),
            "n_folds": len(within)}


def subgroup_guards(y, base, cand, conditions, attacks, folds, *, metrics=GUARD_METRICS,
                    extra_masks=None, rel=SUBGROUP_REL_MAX) -> dict:
    """Point guards ``metric(cand, g) <= 1.10 * metric(base, g)`` per condition, per attack and extra masks."""
    masks = {f"condition:{c}": conditions == c for c in sorted(set(conditions))}
    masks.update({f"attack:{a}": (y == 0) | (attacks == a) for a in sorted(set(attacks[y == 1]))})
    masks.update(extra_masks or {})
    groups, breaches = {}, []
    for name, mask in masks.items():
        if not _both(y[mask]):
            continue
        cell = _metric_pair(y[mask], base[mask], cand[mask], folds[mask])
        for metric in metrics:
            ok = cell[f"cand_{metric}"] <= rel * cell[f"base_{metric}"] + 1e-12
            cell[f"{metric}_pass"] = bool(ok)
            if not ok:
                breaches.append(f"{name}:{metric}")
        groups[name] = cell
    return {"all_pass": not breaches, "breaches": breaches, "rel_margin": rel, "groups": groups}


def fit_ridge(x, y, inner_folds, lambdas=RIDGE_LAMBDAS) -> dict:
    """V14 ``bosaris_ridge_recalib`` (non-negative ridge mix + 1D recalibration), lambda by inner folds."""
    folds = sorted(set(inner_folds.tolist()))
    if len(folds) < 2:
        raise ValueError("Ridge lambda selection needs at least two inner speaker folds")
    losses = {}
    for lam in lambdas:
        fold_losses = []
        for f in folds:
            tr, va = inner_folds != f, inner_folds == f
            if not (_both(y[tr]) and _both(y[va])):
                raise ValueError(f"Inner fold {f} lacks a class")
            fit = _fit_ridge_recalib(x[tr], y[tr], x.shape[1], lam)
            fold_losses.append(_prior_ce(y[va], _predict(fit, x[va])))
        losses[f"{lam:g}"] = float(np.mean(fold_losses))
    best = min(lambdas, key=lambda lam: (losses[f"{lam:g}"], -lam))
    fit = _fit_ridge_recalib(x, y, x.shape[1], best)
    if min(fit["weights"]) < 0:
        raise RuntimeError("Positive ridge fusion produced a negative weight")
    fit["regularization"]["inner_prior_ce"] = losses
    fit["regularization"]["selected_lambda"] = float(best)
    return fit


def select_router_config(s, y, groups, feats, supported, inner_folds, conditions, attacks) -> dict:
    """Preregistered 3x3 grid by inner-fold actDCF after condition and attack guards against ``s``."""
    folds = sorted(set(inner_folds.tolist()))
    configs = [(tau, lam) for tau in ROUTER_CONFIDENCE_GRID for lam in ROUTER_SHRINKAGE_GRID]
    oof = {cfg: np.full(len(s), np.nan) for cfg in configs}
    for f in folds:
        tr, va = inner_folds != f, inner_folds == f
        fit_rows = tr & supported
        if not fit_rows.any():
            for cfg in configs:
                oof[cfg][va] = s[va]
            continue
        clf = fit_router_classifier(feats[fit_rows], groups[fit_rows])
        for lam in ROUTER_SHRINKAGE_GRID:
            maps = fit_affine_maps(s[tr], y[tr], groups[tr], lam)
            for tau in ROUTER_CONFIDENCE_GRID:
                router = {**clf, **maps, "confidence_threshold": tau}
                oof[(tau, lam)][va] = apply_router(router, s[va], feats[va], supported[va])[0]
    results = []
    for (tau, lam), scores in oof.items():
        guard = subgroup_guards(y, s, scores, conditions, attacks, inner_folds, metrics=INNER_GUARD_METRICS)
        results.append({"confidence_threshold": tau, "shrinkage": lam, "inner_act_dcf": float(act_dcf(y, scores)),
                        "inner_cllr": float(cllr(y, scores)), "guards_pass": guard["all_pass"],
                        "breaches": guard["breaches"]})
    eligible = [r for r in results if r["guards_pass"]]
    # Ties favour more shrinkage, then a higher confidence threshold (more global fallback).
    winner = min(eligible, key=lambda r: (r["inner_act_dcf"], -r["shrinkage"], -r["confidence_threshold"]),
                 default=None)
    return {"grid": results, "winner": winner, "inner_base_act_dcf": float(act_dcf(y, s)), "n_inner_folds": len(folds)}


def fit_router(s, y, groups, feats, supported, *, confidence_threshold, shrinkage) -> dict:
    clf = fit_router_classifier(feats[supported], groups[supported])
    return {**clf, **fit_affine_maps(s, y, groups, shrinkage), "confidence_threshold": float(confidence_threshold),
            "extractor_version": QUALITY_EXTRACTOR_VERSION, "min_samples": QUALITY_MIN_SAMPLES,
            "groups": list(CHANNEL_GROUPS), "fallback": "global_llr"}


# --------------------------------------------------------------------------------------------------
# Inputs: frozen split, score parquets, checkpoints
# --------------------------------------------------------------------------------------------------
def load_split(path, expected_sha256=None):
    """Return ``(panel, folds, sha, report)`` after hash and speaker-disjointness checks."""
    from .eval_dev import _load_split

    digest = sha256_file(path)
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise ValueError(f"dev_split.json SHA-256 {digest} != expected {expected_sha256}")
    panel, folds = _load_split(path)
    if set(folds) != set(range(N_CAL_FOLDS)):
        raise ValueError(f"Expected calibration folds {list(range(N_CAL_FOLDS))}, got {sorted(folds)}")
    raw = json.loads(Path(path).read_text())
    fold_speakers = {int(k): set(map(str, v.get("speaker_ids", []))) for k, v in raw["dev_cal_folds"].items()}
    ckpt_speakers = set(map(str, raw.get("dev_ckpt_panel_speakers", []))) | set(panel.values())
    for i in range(N_CAL_FOLDS):
        if fold_speakers[i] & ckpt_speakers:
            raise ValueError(f"Calibration fold {i} shares speakers with the checkpoint panel")
        for j in range(i + 1, N_CAL_FOLDS):
            if fold_speakers[i] & fold_speakers[j]:
                raise ValueError(f"Calibration folds {i} and {j} share speakers")
    return panel, folds, digest, fold_speakers


def _parse_named(values, flag):
    out = {}
    for value in values or []:
        name, sep, path = value.partition("=")
        if not sep or not name or not path or name in out:
            raise ValueError(f"{flag} expects unique NAME=PATH, got {value!r}")
        out[name] = path
    return out


def _scores_file(directory, name):
    base = Path(directory)
    for candidate in (base / "scores" / f"{name}_utt.parquet", base / f"{name}_utt.parquet"):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"No {name}_utt.parquet under {base}")


def _eval_dev_report(path):
    path = Path(path)
    for candidate in (path.parent.parent / "dev_eval_report.json", path.parent / "dev_eval_report.json"):
        if candidate.is_file():
            return json.loads(candidate.read_text())
    return None


def _infer_alpha(frame, name, alpha=None):
    logit, mil, blended = (frame[c].to_numpy(dtype=np.float64) for c in ("logit", "mil_logit", "blended"))
    candidates = [alpha] if alpha is not None else sorted(set(OPERATIONAL_MIL_ALPHA.values()))
    for a in candidates:
        if np.allclose(blended, (1 - a) * logit + a * mil, atol=1e-6, rtol=1e-6):
            return float(a)
    raise ValueError(f"{name}: blended scores do not reproduce from logit/mil_logit at alpha={candidates}")


def load_member_scores(path, name, panel, folds, fold_speakers):
    """Load one ``eval_dev`` utterance parquet, verify its partitions and keep only cal_0..cal_4 rows."""
    from .eval_dev import _annotate_partitions, _check_existing_partition_columns

    frame = pd.read_parquet(path)
    needed = {"utt_id", "speaker_id", "label", "attack_id", "condition", "logit", "mil_logit", "blended"}
    missing = needed - set(frame.columns)
    if missing:
        raise ValueError(f"{name}: score parquet lacks {sorted(missing)}")
    frame = _canonical_identity(frame, name)
    frame["utt_id"] = frame["utt_id"].astype(str)
    frame["speaker_id"] = frame["speaker_id"].astype(str)
    frame["condition"] = frame["condition"].astype(str)
    if "codec_id" not in frame:
        frame["codec_id"] = frame["condition"]
    if frame.duplicated(["utt_id", "condition"]).any():
        raise ValueError(f"{name}: duplicate (utt_id, condition) rows")
    annotated = _annotate_partitions(frame, panel, folds, name)
    _check_existing_partition_columns(frame, annotated, name)
    n_ckpt = int((annotated["dev_partition"] == "ckpt").sum())
    cal = annotated.loc[annotated["dev_partition"].isin(CAL_PARTITIONS)].copy()
    if cal.empty:
        raise ValueError(f"{name}: no cal_0..cal_4 rows")
    if not cal["cal_fold"].eq(cal["dev_partition"].str[4:].astype(int)).all():
        raise ValueError(f"{name}: cal_fold disagrees with dev_partition")
    for fold, rows in cal.groupby("cal_fold"):
        stray = set(rows["speaker_id"]) - fold_speakers.get(int(fold), set()) if fold_speakers.get(int(fold)) else set()
        if stray:
            raise ValueError(f"{name}: speakers {sorted(stray)[:5]} are not in calibration fold {fold}")
    if cal.groupby("speaker_id")["cal_fold"].nunique().gt(1).any():
        raise ValueError(f"{name}: a speaker spans several calibration folds")
    scores = cal[["logit", "mil_logit", "blended"]].to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all():
        raise FloatingPointError(f"{name}: non-finite calibration-fold scores")
    return cal.sort_values(["utt_id", "condition"]).reset_index(drop=True), n_ckpt


def assemble_table(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    names = list(frames)
    keys = ["utt_id", "condition"]
    meta = ["speaker_id", "label", "attack_id", "codec_id", "dev_partition", "cal_fold"]
    base = frames[names[0]][keys + meta].copy()
    for name in names:
        frame = frames[name]
        if not frame[keys].equals(base[keys]):
            raise ValueError(f"{name}: calibration rows differ from {names[0]}")
        for column in meta:
            if not frame[column].astype(str).equals(base[column].astype(str)):
                raise ValueError(f"{name}: metadata {column} disagrees with {names[0]}")
        base[name] = frame["blended"].to_numpy(dtype=np.float64)
    for condition, rows in base.groupby("condition"):
        if not _both(rows["label"].to_numpy()):
            raise ValueError(f"Calibration condition {condition!r} requires both classes")
    return base


def load_checkpoint_meta(name, path, expected=None):
    """SHA-256 first (frozen V14 digests are enforced), then read identity and readout metadata."""
    digest = sha256_file(path)
    frozen = V14_FROZEN_SPECS.get(name, {}).get("ckpt_sha256")
    if frozen is not None:
        if expected is not None and expected.lower() != frozen:
            raise ValueError(f"{name}: supplied SHA-256 disagrees with the frozen V14 digest")
        expected = frozen
    if expected is not None and digest != expected.lower():
        raise RuntimeError(f"{name}: checkpoint SHA-256 {digest} != expected {expected}")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(saved, dict) or saved.get("score_direction") != "higher_is_spoof":
        raise ValueError(f"{name}: checkpoint must be a higher_is_spoof dict")
    arch = saved.get("arch")
    if arch not in OPERATIONAL_MIL_ALPHA:
        raise ValueError(f"{name}: unsupported checkpoint arch {arch!r}")
    if name in V14_FROZEN_SPECS and saved.get("exp_id") not in (None, name):
        raise ValueError(f"{name}: frozen V14 checkpoint exp_id={saved.get('exp_id')!r}")
    alpha = saved.get("eval_mil_alpha")
    return {
        "path": str(Path(path).resolve()), "sha256": digest, "arch": arch,
        "backbone": saved.get("backbone") or "facebook/wav2vec2-xls-r-300m", "mode": saved.get("mode") or "lora",
        "lora_r": int(saved.get("lora_r") or 16), "version": saved.get("version"), "exp_id": saved.get("exp_id"),
        "short_policy": str(saved.get("short_policy") or "xfa"),
        "mil_alpha": float(OPERATIONAL_MIL_ALPHA[arch] if alpha is None else alpha),
    }


# --------------------------------------------------------------------------------------------------
# Cross-validation of the hypotheses
# --------------------------------------------------------------------------------------------------
def held_attacks(table) -> dict[int, str]:
    attacks = sorted(set(table.loc[table["label"] == 1, "attack_id"]))
    if not attacks:
        raise ValueError("Calibration rows contain no spoof attacks")
    return {k: attacks[k % len(attacks)] for k in range(N_CAL_FOLDS)}


def _fit_mask(table, fold, held):
    return (table["cal_fold"].to_numpy() != fold) & ~(
        (table["label"].to_numpy() == 1) & (table["attack_id"].to_numpy() == held))


def ridge_cv(table, members, held) -> dict:
    x = table[list(members)].to_numpy(dtype=np.float64)
    y = table["label"].to_numpy(dtype=np.int64)
    folds = table["cal_fold"].to_numpy()
    oof = np.full(len(table), np.nan)
    in_sample, fits = {}, []
    for k in range(N_CAL_FOLDS):
        fit_rows = _fit_mask(table, k, held[k])
        va = folds == k
        fit = fit_ridge(x[fit_rows], y[fit_rows], folds[fit_rows])
        oof[va] = _predict(fit, x[va])
        in_sample[k] = (fit_rows, _predict(fit, x[fit_rows]))
        fits.append({"fold": k, "held_attack": held[k], "weights": fit["weights"], "bias": fit["bias"],
                     "lambda": fit["regularization"]["selected_lambda"]})
    return {"members": list(members), "oof": oof, "in_sample": in_sample, "fold_fits": fits}


def router_cv(table, h2, feats, supported, groups, held) -> dict:
    y = table["label"].to_numpy(dtype=np.int64)
    folds = table["cal_fold"].to_numpy()
    conditions = table["condition"].to_numpy(dtype=object).astype(str)
    attacks = table["attack_id"].to_numpy(dtype=object).astype(str)
    oof = np.full(len(table), np.nan)
    per_fold = []
    for k in range(N_CAL_FOLDS):
        fit_rows, s_fit = h2["in_sample"][k]
        va = folds == k
        selection = select_router_config(
            s_fit, y[fit_rows], groups[fit_rows], feats[fit_rows], supported[fit_rows], folds[fit_rows],
            conditions[fit_rows], attacks[fit_rows],
        )
        winner = selection["winner"]
        if winner is None:
            oof[va] = h2["oof"][va]
        else:
            router = fit_router(s_fit, y[fit_rows], groups[fit_rows], feats[fit_rows], supported[fit_rows],
                                confidence_threshold=winner["confidence_threshold"], shrinkage=winner["shrinkage"])
            oof[va] = apply_router(router, h2["oof"][va], feats[va], supported[va])[0]
        per_fold.append({"fold": k, "held_attack": held[k], "selection": selection})
    return {"oof": oof, "per_fold": per_fold}


def _held_masks(table, held):
    y = table["label"].to_numpy()
    folds = table["cal_fold"].to_numpy()
    attacks = table["attack_id"].to_numpy(dtype=object).astype(str)
    return {f"held_attack:fold{k}:{a}": (folds == k) & ((y == 0) | (attacks == a)) for k, a in held.items()}


def hypothesis_report(table, scores, held) -> dict:
    y = table["label"].to_numpy(dtype=np.int64)
    conditions = table["condition"].to_numpy(dtype=object).astype(str)
    attacks = table["attack_id"].to_numpy(dtype=object).astype(str)
    out = {"pooled": score_block(y, scores), "per_condition": {}, "per_attack_min_dcf": {}, "held_attack": {}}
    for c in sorted(set(conditions)):
        mask = conditions == c
        out["per_condition"][c] = {"min_dcf": float(min_dcf(y[mask], scores[mask])[0]),
                                   "act_dcf": float(act_dcf(y[mask], scores[mask])), "cllr": float(cllr(y[mask], scores[mask]))}
    for a in sorted(set(attacks[y == 1])):
        mask = (y == 0) | (attacks == a)
        out["per_attack_min_dcf"][a] = float(min_dcf(y[mask], scores[mask])[0])
    for name, mask in _held_masks(table, held).items():
        out["held_attack"][name] = {"min_dcf": float(min_dcf(y[mask], scores[mask])[0]),
                                    "act_dcf": float(act_dcf(y[mask], scores[mask]))}
    return out


def compare_guards(table, base, cand, held, metrics=GUARD_METRICS):
    y = table["label"].to_numpy(dtype=np.int64)
    return subgroup_guards(
        y, base, cand, table["condition"].to_numpy(dtype=object).astype(str),
        table["attack_id"].to_numpy(dtype=object).astype(str), table["cal_fold"].to_numpy(), metrics=metrics,
        extra_masks=_held_masks(table, held),
    )


def select_threshold(table, scores) -> dict:
    """Pick the operating threshold rule on OOF scores by leave-one-fold-out actDCF."""
    y = table["label"].to_numpy(dtype=np.int64)
    folds = table["cal_fold"].to_numpy()
    decisions = {"bayes_llr": np.zeros(len(y), dtype=bool), "oof_min_dcf": np.zeros(len(y), dtype=bool)}
    for k in range(N_CAL_FOLDS):
        va = folds == k
        thr = min_dcf(y[~va], scores[~va])[1]
        decisions["bayes_llr"][va] = scores[va] >= DCF_LLR_THRESHOLD
        decisions["oof_min_dcf"][va] = scores[va] >= thr
    cv = {}
    for rule, spoof in decisions.items():
        miss = float(np.mean(spoof[y == 0]))
        fa = float(np.mean(~spoof[y == 1]))
        norm = min(DCF_C_MISS * (1 - DCF_P_SPOOF), DCF_C_FA * DCF_P_SPOOF)
        cv[rule] = float((DCF_C_MISS * (1 - DCF_P_SPOOF) * miss + DCF_C_FA * DCF_P_SPOOF * fa) / norm)
    rule = "oof_min_dcf" if cv["oof_min_dcf"] < cv["bayes_llr"] - 1e-12 else "bayes_llr"
    threshold = float(min_dcf(y, scores)[1]) if rule == "oof_min_dcf" else float(DCF_LLR_THRESHOLD)
    return {"rule": rule, "threshold": threshold, "cv_act_dcf": cv,
            "oof_act_dcf_at_threshold": float(act_dcf(y, scores, thr=threshold))}


# --------------------------------------------------------------------------------------------------
# Main calibration routine
# --------------------------------------------------------------------------------------------------
def _sanitize(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    if isinstance(value, np.generic):
        return _sanitize(value.item())
    if isinstance(value, np.ndarray):
        return _sanitize(value.tolist())
    return value


def _dev_quality(args, table):
    """Quality features for every calibration row from decoded dev audio or a precomputed table."""
    if args.quality_table:
        q = pd.read_parquet(_resolve_input_file(args.quality_table, args.input_root))
        q["utt_id"] = q["utt_id"].astype(str)
        q["condition"] = q["condition"].astype(str)
        source = "quality_table"
    else:
        from .eval_dev import load_dev_frame

        ns = SimpleNamespace(input_root=args.input_root, dev_table=args.dev_table,
                             dev_channels_table=args.dev_channels_table, dev_split_json=args.dev_split_json,
                             clean_only=False, partition="cal")
        dev, _ = load_dev_frame(ns)
        dev["utt_id"] = dev["utt_id"].astype(str)
        dev["condition"] = dev["condition"].astype(str)
        keyed = dev.set_index(["utt_id", "condition"], verify_integrity=True)
        idx = pd.MultiIndex.from_frame(table[["utt_id", "condition"]])
        missing = idx.difference(keyed.index)
        if len(missing):
            raise ValueError(f"Dev audio lacks {len(missing)} calibration rows, e.g. {list(missing[:3])}")
        rows = keyed.loc[idx].reset_index()
        for column in ("speaker_id", "label"):
            if not rows[column].astype(str).equals(table[column].astype(str)):
                raise ValueError(f"Dev audio {column} disagrees with the score parquets")
        q = pd.concat([rows[["utt_id", "condition"]], quality_frame(rows).reset_index(drop=True)], axis=1)
        source = "decoded_dev_audio"
    q = q.drop_duplicates(["utt_id", "condition"]).set_index(["utt_id", "condition"])
    idx = pd.MultiIndex.from_frame(table[["utt_id", "condition"]])
    if len(idx.difference(q.index)):
        raise ValueError("Quality features do not cover every calibration row")
    q = q.loc[idx].reset_index()
    if "quality_supported" not in q:
        q["quality_supported"] = [quality_supported(r) for r in q.to_dict("records")]
    return q, source


def _parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp-id", default="v15-step5-calibration")
    parser.add_argument("--dev-split-json", default=str(DEFAULT_DEV_SPLIT))
    parser.add_argument("--expected-dev-split-sha256", default=None,
                        help="Defaults to the preregistered digest when --dev-split-json is the repository split")
    parser.add_argument("--dev-table", help="Clean dev index (audio for the H3 quality features)")
    parser.add_argument("--dev-channels-table", help="Coded dev rows (audio for the H3 quality features)")
    parser.add_argument("--quality-table", help="Optional precomputed (utt_id, condition) quality features")
    parser.add_argument("--v14-scores-dir", help="eval_dev output (or its scores/) holding the V14 trio parquets")
    parser.add_argument("--v14-member", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--v15-candidate", required=True, metavar="NAME=PATH",
                        help="eval_dev utterance parquet of the V15 Nes2Net replacement")
    parser.add_argument("--deploy-variant", choices=DEPLOY_VARIANTS, default="default_trio_fp16")
    parser.add_argument("--checkpoint", action="append", default=[], metavar="NAME=PATH[:SHA256]")
    parser.add_argument("--shared-xlsr-base-sha256", default=None)
    parser.add_argument("--input-root", default="/kaggle/input")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--disable-router", action="store_true")
    return parser


def run_calibration(args) -> dict:
    started = time.perf_counter()
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Expected an empty output directory, got {out}")

    split_path = _resolve_input_file(args.dev_split_json, args.input_root)
    expected_split = args.expected_dev_split_sha256
    if expected_split is None and split_path == DEFAULT_DEV_SPLIT.resolve():
        expected_split = DEV_SPLIT_SHA256
    panel, folds, split_sha, fold_speakers = load_split(split_path, expected_split)

    candidates = _parse_named([args.v15_candidate], "--v15-candidate")
    (cand_name, cand_path), = candidates.items()
    if cand_name in V14_TRIO:
        raise ValueError("The V15 candidate needs a name distinct from the frozen V14 members")
    member_paths = {}
    if args.v14_scores_dir:
        base = Path(args.v14_scores_dir)
        if not base.is_dir():
            base = Path(args.input_root) / args.v14_scores_dir
        for name in V14_TRIO:
            member_paths[name] = _scores_file(base, name)
    for name, path in _parse_named(args.v14_member, "--v14-member").items():
        if name not in V14_TRIO:
            raise ValueError(f"--v14-member {name!r} is not a frozen V14 trio member")
        member_paths[name] = _resolve_input_file(path, args.input_root)
    missing = set(V14_TRIO) - set(member_paths)
    if missing:
        raise ValueError(f"Missing V14 member score parquets: {sorted(missing)}")
    member_paths[cand_name] = _resolve_input_file(cand_path, args.input_root)

    checkpoints = {}
    for spec in args.checkpoint:
        name, sep, rest = spec.partition("=")
        if not sep or not name or not rest or name in checkpoints:
            raise ValueError(f"--checkpoint expects unique NAME=PATH[:SHA256], got {spec!r}")
        path, _, tail = rest.rpartition(":")
        expected = tail if path and len(tail) == 64 and all(c in "0123456789abcdefABCDEF" for c in tail) else None
        path = path if expected else rest
        checkpoints[name] = load_checkpoint_meta(name, _resolve_input_file(path, args.input_root), expected)

    frames, ckpt_rows, inputs = {}, {}, {}
    for name, path in member_paths.items():
        frames[name], ckpt_rows[name] = load_member_scores(path, name, panel, folds, fold_speakers)
        report = _eval_dev_report(path)
        if report is not None:
            if report.get("dev_split_sha256") not in (None, split_sha):
                raise ValueError(f"{name}: scored with dev split {report.get('dev_split_sha256')}, expected {split_sha}")
            scored_sha = (report.get("checkpoints", {}).get(name) or {}).get("sha256")
            if scored_sha and name in checkpoints and scored_sha != checkpoints[name]["sha256"]:
                raise ValueError(f"{name}: dev scores came from checkpoint {scored_sha}, not the locked one")
        alpha = checkpoints[name]["mil_alpha"] if name in checkpoints else None
        inputs[name] = {"path": str(path), "sha256": sha256_file(path), "mil_alpha": _infer_alpha(frames[name], name, alpha),
                        "ckpt_rows_ignored": ckpt_rows[name], "cal_rows": int(len(frames[name]))}
    table = assemble_table(frames)
    partitions = sorted(set(table["dev_partition"]))
    if not set(partitions) <= set(CAL_PARTITIONS) or set(table["cal_fold"]) != set(range(N_CAL_FOLDS)):
        raise RuntimeError(f"Calibration table leaked partitions {partitions}")
    y = table["label"].to_numpy(dtype=np.int64)
    held = held_attacks(table)

    hypotheses = {
        "H1": tuple(sorted(V14_TRIO)),
        "H2": tuple(sorted((V14_AASIST, V14_WAVLM, cand_name))),
        "H4": tuple(sorted((V14_WAVLM, cand_name))),
    }
    cvs = {key: ridge_cv(table, members, held) for key, members in hypotheses.items()}
    oof = {key: cv["oof"] for key, cv in cvs.items()}
    report = {
        "version": 15, "stage": "v15-step5-calibration", "schema_version": SCHEMA_VERSION, "exp_id": args.exp_id,
        "dev_split": {"path": str(split_path), "sha256": split_sha, "expected_sha256": expected_split},
        "partitions_used": partitions, "n_cal_rows": int(len(table)), "n_cal_utterances": int(table["utt_id"].nunique()),
        "n_cal_speakers": int(table["speaker_id"].nunique()),
        "cal_rows_per_fold": {str(k): int(v) for k, v in table["cal_fold"].value_counts().sort_index().items()},
        "conditions": {str(k): int(v) for k, v in table["condition"].value_counts().sort_index().items()},
        "ckpt_rows_ignored": ckpt_rows, "score_inputs": inputs, "held_attack_per_fold": {str(k): v for k, v in held.items()},
        "hypotheses": {}, "deploy_variant": args.deploy_variant,
        "selection_metric": "pooled OOF actDCF at the Bayes LLR threshold log(1.9) plus Cllr",
    }
    for key, members in hypotheses.items():
        report["hypotheses"][key] = {"members": list(members), "fold_fits": cvs[key]["fold_fits"],
                                     **hypothesis_report(table, oof[key], held)}
    report["hypotheses"]["H1"]["vs_H2"] = compare_guards(table, oof["H1"], oof["H2"], held, metrics=("min_dcf_pooled",))

    # H3: quality router on top of H2.
    quality = None
    h3 = {"status": "disabled" if args.disable_router else "not_run"}
    if not args.disable_router and (args.dev_table or args.quality_table):
        quality, source = _dev_quality(args, table)
        feats = quality[list(QUALITY_FEATURES)].to_numpy(dtype=np.float64)
        supported = quality["quality_supported"].to_numpy(dtype=bool) & np.isfinite(feats).all(axis=1)
        groups = np.asarray([channel_group(c) for c in table["condition"]], dtype=object)
        rcv = router_cv(table, cvs["H2"], feats, supported, groups, held)
        oof["H3"] = rcv["oof"]
        guards = compare_guards(table, oof["H2"], oof["H3"], held)
        h2p, h3p = score_block(y, oof["H2"]), score_block(y, oof["H3"])
        accepted = bool(h3p["act_dcf"] < h2p["act_dcf"] and h3p["cllr"] < h2p["cllr"] and guards["all_pass"])
        h3 = {"status": "accepted" if accepted else "rejected", "feature_source": source,
              "supported_fraction": float(supported.mean()),
              "group_counts": {g: int((groups == g).sum()) for g in CHANNEL_GROUPS},
              "per_fold": rcv["per_fold"], "guards_vs_H2": guards,
              "act_dcf_gain": h2p["act_dcf"] - h3p["act_dcf"], "cllr_gain": h2p["cllr"] - h3p["cllr"],
              **hypothesis_report(table, oof["H3"], held)}
        save_quality = quality.copy()
        save_quality.to_parquet(out / "quality_features_cal.parquet", index=False)
    elif not args.disable_router:
        h3["status"] = "skipped_no_audio"
    report["hypotheses"]["H3"] = h3

    h4_guards = compare_guards(table, oof["H2"], oof["H4"], held, metrics=("min_dcf_pooled",))
    h4_pooled_ok = report["hypotheses"]["H4"]["pooled"]["min_dcf"] <= SUBGROUP_REL_MAX * report["hypotheses"]["H2"]["pooled"]["min_dcf"] + 1e-12
    report["hypotheses"]["H4"]["vs_H2"] = {"guards": h4_guards, "pooled_min_dcf_pass": bool(h4_pooled_ok),
                                           "passes": bool(h4_pooled_ok and h4_guards["all_pass"])}

    if args.deploy_variant == "duo_fp16":
        if not report["hypotheses"]["H4"]["vs_H2"]["passes"]:
            write_json(out / "calibration_report.json", _sanitize({**report, "status": "failed_duo_gate"}))
            raise RuntimeError("duo_fp16 was requested, but H4 breaches the pooled/subgroup gates against H2")
        winner = "H4"
    else:
        winner = "H3" if h3.get("status") == "accepted" else "H2"
    report["winner"] = winner
    members = list(hypotheses["H4" if winner == "H4" else "H2"])
    threshold = select_threshold(table, oof[winner])
    report["threshold"] = threshold

    # Final refit of ONLY the winning recipe on all calibration rows (checkpoint-panel speakers excluded).
    x_all = table[members].to_numpy(dtype=np.float64)
    folds_all = table["cal_fold"].to_numpy()
    final = fit_ridge(x_all, y, folds_all)
    router_block = None
    if winner == "H3":
        s_all = _predict(final, x_all)
        feats = quality[list(QUALITY_FEATURES)].to_numpy(dtype=np.float64)
        supported = quality["quality_supported"].to_numpy(dtype=bool) & np.isfinite(feats).all(axis=1)
        groups = np.asarray([channel_group(c) for c in table["condition"]], dtype=object)
        selection = select_router_config(s_all, y, groups, feats, supported, folds_all,
                                         table["condition"].to_numpy(dtype=object).astype(str),
                                         table["attack_id"].to_numpy(dtype=object).astype(str))
        if selection["winner"] is None:
            raise RuntimeError("H3 won on outer folds, but no router configuration passes the final inner guards")
        router_block = fit_router(s_all, y, groups, feats, supported,
                                  confidence_threshold=selection["winner"]["confidence_threshold"],
                                  shrinkage=selection["winner"]["shrinkage"])
        report["final_router_selection"] = selection
    clean = (table["condition"] == "clean").to_numpy()
    mil_alpha = {name: inputs[name]["mil_alpha"] for name in members}
    artifact = CalibratedEnsembleArtifact(
        model_names=members, feature_names=members, means=final["means"], stds=final["stds"],
        weights=final["weights"], bias=final["bias"],
        method=f"v15_{winner.lower()}_positive_ridge_recalib:lam={final['regularization']['selected_lambda']:g}",
        regularization={k: v for k, v in final["regularization"].items() if isinstance(v, (int, float))},
        optimal_threshold=threshold["threshold"], mil_alpha=mil_alpha,
        clean_dev_eer_threshold=float(eer(y[clean], oof[winner][clean])[1]) if _both(y[clean]) else 0.0,
        clean_dev_min_dcf_threshold=float(min_dcf(y[clean], oof[winner][clean])[1]) if _both(y[clean]) else 0.0,
    ).to_dict()
    artifact.update({
        "schema_version": SCHEMA_VERSION, "hypothesis": winner, "threshold_rule": threshold["rule"],
        "deploy_variant": args.deploy_variant, "dev_split_sha256": split_sha, "router": router_block,
        "readout": {"max_windows": EVAL_MAX_WINDOWS, "window_aggregation": "mean", "mil_alpha": mil_alpha},
        "inner_prior_ce": final["regularization"]["inner_prior_ce"],
    })
    final_scores = apply_v15_calibrator(artifact, {n: table[n].to_numpy() for n in members}, quality)[0]
    if not np.isfinite(final_scores).all():
        raise FloatingPointError("Final calibrator produced non-finite dev scores")
    report["final_fit_in_sample"] = score_block(y, final_scores, thr=threshold["threshold"])
    report["final_fit_note"] = "In-sample refit diagnostics only. Selection used the OOF numbers above."
    cal_path = out / "stage5_v15_calibrator_frozen.json"
    write_json(cal_path, _sanitize(artifact))
    cal_sha = sha256_file(cal_path)

    # Lock checkpoints, readout and calibrator.
    missing_ckpt = [name for name in members if name not in checkpoints]
    if missing_ckpt:
        raise ValueError(f"--checkpoint is required for every winning member: missing {missing_ckpt}")
    for name in members:
        if not math.isclose(checkpoints[name]["mil_alpha"], OPERATIONAL_MIL_ALPHA[checkpoints[name]["arch"]]):
            raise ValueError(f"{name}: eval_mil_alpha differs from the operational readout")
    policies = {checkpoints[name]["short_policy"] for name in members}
    if len(policies) != 1:
        raise ValueError(f"Winning members disagree on the short-audio policy: {sorted(policies)}")
    archs = {checkpoints[name]["arch"] for name in members}
    if args.deploy_variant == "shared_xlsr_trio_fp16" and not {"sls_aasist", "nes2net_x"} <= archs:
        raise ValueError("shared_xlsr_trio_fp16 requires an SLS-AASIST and a Nes2Net-X member")
    lock = {
        "schema_version": LOCK_SCHEMA_VERSION, "exp_id": args.exp_id,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": winner, "deploy_variant": args.deploy_variant, "short_policy": policies.pop(),
        "members": {name: checkpoints[name] for name in members},
        "checkpoints_seen": {name: {"path": m["path"], "sha256": m["sha256"]} for name, m in checkpoints.items()},
        "calibrator": {"path": cal_path.name, "sha256": cal_sha, "method": artifact["method"]},
        "readout": {"max_windows": EVAL_MAX_WINDOWS, "window_aggregation": "mean", "mil_alpha": mil_alpha,
                    "score_direction": "higher_is_spoof", "threshold": threshold["threshold"],
                    "threshold_rule": threshold["rule"], "bayes_llr_threshold": DCF_LLR_THRESHOLD},
        "router": None if router_block is None else {
            "enabled": True, "extractor_version": QUALITY_EXTRACTOR_VERSION, "features": list(QUALITY_FEATURES),
            "groups": list(CHANNEL_GROUPS), "confidence_threshold": router_block["confidence_threshold"],
            "shrinkage": router_block["shrinkage"], "min_samples": QUALITY_MIN_SAMPLES,
            "host_pcm": "first Stage 5 window, decoded 16 kHz mono samples [0, 64000)",
        },
        "dev_split_sha256": split_sha, "score_inputs": {k: {"path": v["path"], "sha256": v["sha256"]} for k, v in inputs.items()},
        "shared_xlsr_base_sha256": args.shared_xlsr_base_sha256,
    }
    write_json(out / "candidate_lock.json", _sanitize(lock))
    report["calibrator_sha256"] = cal_sha
    report["candidate_lock_sha256"] = sha256_file(out / "candidate_lock.json")
    report["wall_sec"] = time.perf_counter() - started
    for key in ("H1", "H2", "H4") + (("H3",) if "H3" in oof else ()):
        report["hypotheses"][key]["oof_scores_saved"] = True
    oof_frame = table[["utt_id", "speaker_id", "label", "attack_id", "condition", "codec_id", "dev_partition", "cal_fold"]].copy()
    for key, scores in oof.items():
        oof_frame[f"oof_{key}"] = scores
    oof_frame.to_parquet(out / "oof_scores.parquet", index=False)

    run = init_offline_run(
        exp_id=args.exp_id, run_name=f"{args.exp_id}-calibrate", group=args.exp_id, job_type="calibrate",
        config={"deploy_variant": args.deploy_variant, "disable_router": bool(args.disable_router),
                "dev_split_sha256": split_sha, "members": {k: list(v) for k, v in hypotheses.items()},
                "n_cal_rows": int(len(table)), "router_grid": {"confidence": list(ROUTER_CONFIDENCE_GRID),
                                                               "shrinkage": list(ROUTER_SHRINKAGE_GRID)}},
        tags=["v15", "step5", "calibration"], notes="Dev-only cal_0..cal_4 speaker-disjoint calibration", wandb_dir=out,
    )
    summary = {"run_status": "failed"}
    try:
        metrics = {}
        for key in ("H1", "H2", "H3", "H4"):
            pooled = report["hypotheses"][key].get("pooled")
            if pooled:
                metrics.update({f"oof/{key}/{m}": pooled[m] for m in ("eer", "min_dcf", "act_dcf", "cllr")})
        run.log(metrics)
        summary = {"run_status": "completed", "winner": winner, "threshold": threshold["threshold"],
                   "calibrator_sha256": cal_sha, "h3_status": h3["status"]}
        run.summary.update(summary)
    finally:
        finish_offline_run(run, summary)
    report["wandb_run_dir"] = str(Path(run.dir).parent)
    write_json(out / "calibration_report.json", _sanitize(report))
    _complete(out, Path(run.dir).parent)
    return report


def main(argv=None):
    args = _parser().parse_args(argv)
    report = run_calibration(args)
    print(json.dumps({
        "winner": report["winner"], "h3_status": report["hypotheses"]["H3"]["status"],
        "threshold": report["threshold"], "calibrator_sha256": report["calibrator_sha256"],
        **{f"{k}_oof_act_dcf": report["hypotheses"][k]["pooled"]["act_dcf"]
           for k in ("H1", "H2", "H3", "H4") if report["hypotheses"][k].get("pooled")},
    }, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
