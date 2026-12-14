"""V16 nested speaker-disjoint OOF calibration, multi-portfolio comparison, and statistical gates."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from src.v14.metrics import act_dcf, cllr, cllr_min, eer, min_dcf
from src.v14.train import choose_device
from src.v15.calibrate_v15 import (
    DCF_P_SPOOF,
    DEFAULT_DEV_SPLIT,
    PRIOR_LOGIT,
    QUALITY_FEATURES,
    RIDGE_LAMBDAS,
    SUBGROUP_REL_MAX,
    _complete,
    _fit_affine,
    _held_masks,
    _infer_alpha,
    _parse_named,
    _predict,
    _prior_ce,
    _sanitize,
    _softmax_probs,
    apply_v15_calibrator,
    assemble_table,
    channel_group,
    fit_ridge,
    fit_router,
    fit_router_classifier,
    held_attacks,
    load_member_scores,
    load_split,
    quality_frame,
    ridge_cv,
    score_block,
    select_router_config,
    subgroup_guards,
)
from src.v15.eval_dev import finish_offline_run, init_offline_run, sha256_file, write_json
from src.v15.metrics_v15 import paired_min_dcf_bootstrap

from .config import (
    BOOT_SEED,
    DCF_LLR_THRESHOLD,
    MIN_VALID_BOOT_DRAWS,
    N_BOOT_DRAWS,
    OPERATIONAL_MIL_ALPHA,
    V14_CALIBRATOR_PATH,
    V15_SCRATCH_ROOT,
)

V14_DEFAULT_CONTROLS = {
    "v14-w2-wavlmlarge-mhfa": V15_SCRATCH_ROOT / "kaggle_downloads/step2/v15-step2-dev-controls-r2/production/scores/v14-w2-wavlmlarge-mhfa_utt.parquet",
    "v14-w2-xlsr-aasist": V15_SCRATCH_ROOT / "kaggle_downloads/step2/v15-step2-dev-controls-r2/production/scores/v14-w2-xlsr-aasist_utt.parquet",
    "v14-w3-xlsr-nes2net-hard": V15_SCRATCH_ROOT / "kaggle_downloads/step2/v15-step2-dev-controls-r2/production/scores/v14-w3-xlsr-nes2net-hard_utt.parquet",
}
DEFAULT_QUALITY_CACHE = V15_SCRATCH_ROOT / "step5_calibration/quality_features_cal.parquet"
N_CAL_FOLDS = 5
CLEAN_DELTA_MAX = 0.005
ATTACK_MISS_DELTA_MAX = 0.02
MIN_CELL_SUPPORT = 50
MIN_CELL_SPEAKERS = 20

SOFTMIN_MOE_LAM_BASE = 1e-3
SOFTMIN_MOE_SHRINKAGE_GRID = (0.012, 0.02, 0.03)
SOFTMIN_MOE_BETA_GRID = (1.5, 2.0)


def _make_softmin_phi(x: np.ndarray, mu: np.ndarray, sd: np.ndarray, beta: float) -> np.ndarray:
    """Standardize member scores by train moments and append strictly monotone soft-min feature."""
    z = (x - mu) / sd
    smin = -logsumexp(-float(beta) * z, axis=1, keepdims=True) / float(beta)
    return np.hstack([z, smin])


def _fit_nonneg_prior_logreg(phi: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    """Fit non-negative prior-weighted (P_spoof=0.05) ridge logistic regression in LLR space."""
    w_row = np.where(y == 1, DCF_P_SPOOF / max(1, (y == 1).sum()), (1.0 - DCF_P_SPOOF) / max(1, (y == 0).sum()))
    d = phi.shape[1]

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = theta[:d], theta[d]
        post = phi @ w + b + PRIOR_LOGIT
        loss = np.sum(w_row * (np.logaddexp(0.0, post) - y * post)) + lam * np.sum(w ** 2)
        r = w_row * (expit(post) - y)
        return float(loss), np.append(phi.T @ r + 2.0 * lam * w, np.sum(r))

    res = minimize(
        objective,
        np.append(np.ones(d, dtype=np.float64) / d, 0.0),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * d + [(None, None)],
        options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-9},
    )
    if not res.success and not np.isfinite(res.x).all():
        raise RuntimeError(f"Non-negative prior logistic fit failed: {res.message}")
    return np.asarray(res.x[:d], dtype=np.float64), float(res.x[d])


def fit_softmin_moe_calibrator(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    feats_tr: np.ndarray,
    supp_tr: np.ndarray,
    groups_tr: np.ndarray,
    *,
    members: list[str],
    mil_alpha_map: dict[str, float],
    dev_split_sha: str,
    deploy_variant: str,
    lam_base: float = SOFTMIN_MOE_LAM_BASE,
    moe_lam: float = 0.012,
    beta: float = 1.5,
    inner_selection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit quality-routed soft-min Mixture-of-Experts calibrator strictly on train arrays."""
    mu = np.asarray(x_tr, dtype=np.float64).mean(axis=0)
    sd = np.maximum(np.asarray(x_tr, dtype=np.float64).std(axis=0), 1e-6)
    phi_tr = _make_softmin_phi(x_tr, mu, sd, beta)
    w0, b0 = _fit_nonneg_prior_logreg(phi_tr, y_tr, lam_base)
    clf_block = fit_router_classifier(feats_tr[supp_tr], groups_tr[supp_tr])
    classes = list(clf_block["classes"])
    d = phi_tr.shape[1]

    wg: dict[str, np.ndarray] = {}
    bg: dict[str, float] = {}
    for g in classes:
        gm = groups_tr == g
        yg = y_tr[gm]
        if not ((yg == 0).any() and (yg == 1).any()):
            wg[g], bg[g] = w0.copy(), float(b0)
            continue
        pg = phi_tr[gm]
        w_row = np.where(yg == 1, DCF_P_SPOOF / (yg == 1).sum(), (1.0 - DCF_P_SPOOF) / (yg == 0).sum())

        def obj_g(th: np.ndarray, _pg=pg, _yg=yg, _w_row=w_row) -> tuple[float, np.ndarray]:
            ww, bb = th[:d], th[d]
            post = _pg @ ww + bb + PRIOR_LOGIT
            loss = np.sum(_w_row * (np.logaddexp(0.0, post) - _yg * post)) + moe_lam * (
                np.sum((ww - w0) ** 2) + (bb - b0) ** 2
            )
            r = _w_row * (expit(post) - _yg)
            return float(loss), np.append(_pg.T @ r + 2.0 * moe_lam * (ww - w0), np.sum(r) + 2.0 * moe_lam * (bb - b0))

        res = minimize(
            obj_g,
            np.append(w0, b0),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.0, None)] * d + [(None, None)],
            options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-9},
        )
        if not np.isfinite(res.x).all():
            raise RuntimeError(f"softmin_moe group {g!r} fit failed: {res.message}")
        wg[g], bg[g] = np.asarray(res.x[:d], dtype=np.float64), float(res.x[d])

    router_obj = {
        "extractor_version": "v15-quality-1",
        **clf_block,
        "router_type": "softmin_moe",
        "softmin_beta": float(beta),
        "global_weights": w0.tolist(),
        "global_bias": float(b0),
        "group_weights": {g: wg[g].tolist() for g in classes},
        "group_biases": {g: float(bg[g]) for g in classes},
        "lam_base": float(lam_base),
        "moe_shrinkage": float(moe_lam),
        "confidence_threshold": 0.0,
    }
    artifact = {
        "schema_version": 16,
        "version": 16,
        "hypothesis": "SOFTMIN_MOE",
        "method": f"v16_softmin_moe:lam={lam_base:g}:moe={moe_lam:g}:beta={beta:g}",
        "deploy_variant": deploy_variant,
        "dev_split_sha256": dev_split_sha,
        "score_direction": "higher_is_spoof",
        "readout": "blended_operational",
        "model_names": list(members),
        "feature_names": list(members),
        "means": mu.tolist(),
        "stds": sd.tolist(),
        "weights": w0[: len(members)].tolist(),
        "bias": float(b0),
        "mil_alpha": {m: float(mil_alpha_map.get(m, 0.0)) for m in members},
        "llr_prior": float(math.exp(DCF_LLR_THRESHOLD) / (1.0 + math.exp(DCF_LLR_THRESHOLD))),
        "optimal_threshold": float(DCF_LLR_THRESHOLD),
        "threshold_rule": "bayes_llr_log_1_9",
        "inner_selection": inner_selection,
        "router": router_obj,
    }
    q_tr = pd.DataFrame(feats_tr, columns=list(QUALITY_FEATURES))
    q_tr["quality_supported"] = supp_tr
    tr_scores, _ = apply_v15_calibrator(artifact, {m: x_tr[:, i] for i, m in enumerate(members)}, q_tr)
    _, min_thr = min_dcf(y_tr, tr_scores)
    _, eer_thr = eer(y_tr, tr_scores)
    artifact["clean_dev_min_dcf_threshold"] = float(min_thr)
    artifact["clean_dev_eer_threshold"] = float(eer_thr)
    return artifact


def select_softmin_moe_config(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    feats_tr: np.ndarray,
    supp_tr: np.ndarray,
    groups_tr: np.ndarray,
    inner_folds: np.ndarray,
    *,
    members: list[str],
    mil_alpha_map: dict[str, float],
    dev_split_sha: str,
    deploy_variant: str,
    lam_base: float = SOFTMIN_MOE_LAM_BASE,
) -> tuple[float, float, dict[str, Any]]:
    """Select ``(moe_lam, beta)`` strictly via inner speaker-disjoint folds."""
    in_folds = sorted(set(inner_folds.tolist()))
    if len(in_folds) < 2:
        raise ValueError("softmin_moe inner selection needs at least two speaker folds")
    q_tr_all = pd.DataFrame(feats_tr, columns=list(QUALITY_FEATURES))
    q_tr_all["quality_supported"] = supp_tr
    grid_results = []
    best_score = float("inf")
    best_cfg = (SOFTMIN_MOE_SHRINKAGE_GRID[0], SOFTMIN_MOE_BETA_GRID[0])
    for ml in SOFTMIN_MOE_SHRINKAGE_GRID:
        for beta in SOFTMIN_MOE_BETA_GRID:
            in_oof = np.full(len(y_tr), np.nan, dtype=np.float64)
            for inf in in_folds:
                tr_i, va_i = inner_folds != inf, inner_folds == inf
                art_i = fit_softmin_moe_calibrator(
                    x_tr[tr_i],
                    y_tr[tr_i],
                    feats_tr[tr_i],
                    supp_tr[tr_i],
                    groups_tr[tr_i],
                    members=members,
                    mil_alpha_map=mil_alpha_map,
                    dev_split_sha=dev_split_sha,
                    deploy_variant=deploy_variant,
                    lam_base=lam_base,
                    moe_lam=ml,
                    beta=beta,
                )
                s_i, _ = apply_v15_calibrator(
                    art_i,
                    {m: x_tr[va_i, idx] for idx, m in enumerate(members)},
                    q_tr_all.loc[va_i].reset_index(drop=True),
                )
                in_oof[va_i] = s_i
            c_min = float(min_dcf(y_tr, in_oof)[0])
            c_act = float(act_dcf(y_tr, in_oof, thr=DCF_LLR_THRESHOLD))
            obj = c_min + 0.5 * c_act
            grid_results.append({"moe_lam": float(ml), "beta": float(beta), "inner_min_dcf": c_min, "inner_act_dcf": c_act, "objective": float(obj)})
            if obj < best_score:
                best_score = obj
                best_cfg = (float(ml), float(beta))
    return best_cfg[0], best_cfg[1], {"selected": {"moe_lam": best_cfg[0], "beta": best_cfg[1]}, "grid": grid_results}


def _fit_temp_prior_1d(scores: np.ndarray, y: np.ndarray, lam: float = 1e-4) -> tuple[float, float]:
    """Fit prior-weighted 1D affine LLR temperature/prior recalibration ``s' = scale * s + bias``."""
    mu = float(np.mean(scores))
    sigma = max(1e-6, float(np.std(scores)))
    aff = _fit_affine(scores, y, lam=lam, mu=mu, sigma=sigma)
    scale = float(aff["scale"])
    bias = (1.0 - scale) * mu + sigma * float(aff["intercept"])
    return scale, bias


def _fit_temp_prior_cv(table: pd.DataFrame, members: list[str], held: dict[int, str]) -> dict[str, Any]:
    """Nested outer-fold BOSARIS ridge + 1D cross-fitted temperature & prior recalibration."""
    x = table[members].to_numpy(dtype=np.float64)
    y = table["label"].to_numpy(dtype=np.int64)
    folds = table["cal_fold"].to_numpy()
    atks = table["attack_id"].astype(str).to_numpy()
    oof = np.full(len(table), np.nan, dtype=np.float64)
    oof_nested_thr = np.full(len(table), np.nan, dtype=np.float64)
    fold_fits = []

    for k in range(N_CAL_FOLDS):
        fit_mask = (folds != k) & ~((y == 1) & (atks == held[k]))
        va_mask = folds == k
        # 1. Produce inner-OOF linear scores within fit_mask so affine temp/prior does not overfit
        inner_folds = sorted(set(folds[fit_mask].tolist()))
        inner_scores = np.full(fit_mask.sum(), np.nan, dtype=np.float64)
        sub_x, sub_y, sub_f = x[fit_mask], y[fit_mask], folds[fit_mask]
        for inf in inner_folds:
            tr_in = sub_f != inf
            va_in = sub_f == inf
            fit_in = fit_ridge(sub_x[tr_in], sub_y[tr_in], sub_f[tr_in])
            inner_scores[va_in] = _predict(fit_in, sub_x[va_in])
        scale, bias = _fit_temp_prior_1d(inner_scores, sub_y)

        # 2. Fit full outer-train base mix and compose scale/bias analytically
        outer_base = fit_ridge(sub_x, sub_y, sub_f)
        composed = {
            **outer_base,
            "weights": [float(w * scale) for w in outer_base["weights"]],
            "bias": float(outer_base["bias"] * scale + bias),
            "temp_prior_scale": float(scale),
            "temp_prior_bias": float(bias),
        }
        oof[va_mask] = _predict(composed, x[va_mask])

        # Nested leave-one-fold-out Bayes/operating threshold (fit strictly inside fit_mask)
        cal_in = scale * inner_scores + bias
        _, opt_thr_k = min_dcf(sub_y, cal_in)
        oof_nested_thr[va_mask] = float(opt_thr_k)

        fold_fits.append({
            "fold": k,
            "held_attack": held[k],
            "weights": composed["weights"],
            "bias": composed["bias"],
            "temp_prior_scale": float(scale),
            "temp_prior_bias": float(bias),
            "lambda": outer_base["regularization"]["selected_lambda"],
            "inner_min_dcf_thr": float(opt_thr_k),
        })

    return {
        "members": list(members),
        "oof": oof,
        "oof_nested_thr": oof_nested_thr,
        "fold_fits": fold_fits,
    }


def _build_global_artifact(
    table: pd.DataFrame,
    members: list[str],
    method: str,
    *,
    mil_alpha_map: dict[str, float],
    dev_split_sha: str,
    deploy_variant: str,
    router_obj: dict[str, Any] | None = None,
) -> dict[str, Any]:
    x = table[members].to_numpy(dtype=np.float64)
    y = table["label"].to_numpy(dtype=np.int64)
    folds = table["cal_fold"].to_numpy()
    fit = fit_ridge(x, y, folds)
    if method == "temp_prior_cal":
        oof_tmp = np.full(len(table), np.nan, dtype=np.float64)
        for k in range(N_CAL_FOLDS):
            tr, va = folds != k, folds == k
            fk = fit_ridge(x[tr], y[tr], folds[tr])
            oof_tmp[va] = _predict(fk, x[va])
        scale, bias = _fit_temp_prior_1d(oof_tmp, y)
        fit["weights"] = [float(w * scale) for w in fit["weights"]]
        fit["bias"] = float(fit["bias"] * scale + bias)
        fit["regularization"]["temp_prior_scale"] = float(scale)
        fit["regularization"]["temp_prior_bias"] = float(bias)
        method_tag = f"v16_temp_prior_cal:lam={fit['regularization']['selected_lambda']:g}"
    else:
        method_tag = f"v16_bosaris_ridge_recalib:lam={fit['regularization']['selected_lambda']:g}"

    _, min_thr = min_dcf(y, _predict(fit, x))
    _, eer_thr = eer(y, _predict(fit, x))
    return {
        "schema_version": 16,
        "hypothesis": method.upper(),
        "method": method_tag,
        "deploy_variant": deploy_variant,
        "dev_split_sha256": dev_split_sha,
        "score_direction": "higher_is_spoof",
        "readout": "blended_operational",
        "model_names": list(members),
        "feature_names": list(members),
        "means": [float(v) for v in fit["means"]],
        "stds": [float(v) for v in fit["stds"]],
        "weights": [float(v) for v in fit["weights"]],
        "bias": float(fit["bias"]),
        "mil_alpha": {m: float(mil_alpha_map.get(m, 0.0)) for m in members},
        "llr_prior": float(math.exp(DCF_LLR_THRESHOLD) / (1.0 + math.exp(DCF_LLR_THRESHOLD))),
        "optimal_threshold": float(DCF_LLR_THRESHOLD),
        "threshold_rule": "bayes_llr_log_1_9",
        "clean_dev_min_dcf_threshold": float(min_thr),
        "clean_dev_eer_threshold": float(eer_thr),
        "inner_prior_ce": fit["regularization"].get("inner_prior_ce"),
        "regularization": fit["regularization"],
        "router": router_obj,
    }


def _attribution(table: pd.DataFrame, scores: np.ndarray, *, thr: float = DCF_LLR_THRESHOLD) -> dict[str, Any]:
    y = table["label"].to_numpy(dtype=np.int64)
    cond = table["condition"].astype(str).to_numpy()
    atk = table["attack_id"].astype(str).to_numpy()
    pred = (scores >= thr).astype(np.int64)
    err = pred != y

    spoof_miss_mask = (y == 1) & err
    bf_fa_mask = (y == 0) & err
    by_attack = {
        a: int(((atk == a) & spoof_miss_mask).sum())
        for a in sorted(set(atk[y == 1]))
    }
    by_attack_rate = {
        a: float(((atk == a) & spoof_miss_mask).sum() / max(1, (atk == a).sum()))
        for a in sorted(set(atk[y == 1]))
    }
    by_cond_err = {
        c: int(((cond == c) & err).sum())
        for c in sorted(set(cond))
    }
    by_cond_bf_fa = {
        c: float(((cond == c) & (y == 0) & err).sum() / max(1, ((cond == c) & (y == 0)).sum()))
        for c in sorted(set(cond))
        if ((cond == c) & (y == 0)).any()
    }
    coded_bf = (y == 0) & (cond != "clean")

    # Clean-vs-coded matched crossings on shared utt_id roots
    clean_rows = table.loc[cond == "clean", ["utt_id", "label"]].copy()
    clean_rows["clean_err"] = err[cond == "clean"]
    clean_map = clean_rows.set_index("utt_id")["clean_err"].to_dict()
    crossings = {"bf_harmful": 0, "bf_reversal": 0, "spoof_harmful": 0, "spoof_reversal": 0}
    for uid, lbl, c_val, e_val in zip(table["utt_id"], y, cond, err):
        if c_val == "clean" or uid not in clean_map:
            continue
        ce = bool(clean_map[uid])
        if not ce and e_val:
            crossings["bf_harmful" if lbl == 0 else "spoof_harmful"] += 1
        elif ce and not e_val:
            crossings["bf_reversal" if lbl == 0 else "spoof_reversal"] += 1

    return {
        "threshold": float(thr),
        "total_errors": int(err.sum()),
        "accepted_spoofs": int(spoof_miss_mask.sum()),
        "rejected_bonafide": int(bf_fa_mask.sum()),
        "coded_bf_fa_rate": float(err[coded_bf].mean()) if coded_bf.any() else 0.0,
        "spoof_misses_by_attack": by_attack,
        "spoof_miss_rate_by_attack": by_attack_rate,
        "errors_by_condition": by_cond_err,
        "bf_fa_rate_by_condition": by_cond_bf_fa,
        "clean_vs_coded_crossings": crossings,
    }


def _evaluate_candidate(
    name: str,
    method: str,
    table: pd.DataFrame,
    base_scores: np.ndarray,
    cand_scores: np.ndarray,
    base_attr: dict[str, Any],
    held: dict[int, str],
    *,
    extra_act_dcf: float | None = None,
    n_boot: int = N_BOOT_DRAWS,
) -> dict[str, Any]:
    y = table["label"].to_numpy(dtype=np.int64)
    conds = table["condition"].astype(str).to_numpy()
    atks = table["attack_id"].astype(str).to_numpy()
    folds = table["cal_fold"].to_numpy()

    base_blk = score_block(y, base_scores)
    cand_blk = score_block(y, cand_scores)
    cand_attr = _attribution(table, cand_scores)

    # Disjoint utterance_id per condition so paired_min_dcf_bootstrap validates uniqueness across coded copies
    pair_meta = table[["speaker_id", "label", "attack_id", "codec_id"]].copy()
    pair_meta["utterance_id"] = table["utt_id"].astype(str) + "__" + table["condition"].astype(str)
    df_b = pair_meta.assign(score=base_scores)
    df_c = pair_meta.assign(score=cand_scores)

    min_valid = min(int(math.ceil(0.95 * n_boot)), MIN_VALID_BOOT_DRAWS)
    boot_min = paired_min_dcf_bootstrap(df_b, df_c, "score", "score", n_boot=n_boot, seed=BOOT_SEED, min_valid_draws=min_valid)
    boot_act = paired_min_dcf_bootstrap(
        df_b, df_c, "score", "score",
        metric_fn=lambda yy, ss: act_dcf(yy, ss, thr=DCF_LLR_THRESHOLD),
        n_boot=n_boot, seed=BOOT_SEED, min_valid_draws=min_valid,
    )
    boot_cllr = paired_min_dcf_bootstrap(
        df_b, df_c, "score", "score",
        metric_fn=lambda yy, ss: cllr(yy, ss),
        n_boot=n_boot, seed=BOOT_SEED, min_valid_draws=min_valid,
    )

    extra_masks = _held_masks(table, held)
    guards = subgroup_guards(
        y, base_scores, cand_scores, conds, atks, folds,
        extra_masks=extra_masks,
        rel=SUBGROUP_REL_MAX,
    )
    # Mark low-support cells INCONCLUSIVE rather than passing silently
    inconclusive = []
    for gname, cell in guards["groups"].items():
        if gname in extra_masks:
            m = extra_masks[gname]
        elif gname.startswith("condition:"):
            m = conds == gname.split(":", 1)[1]
        elif gname.startswith("attack:"):
            a = gname.split(":", 1)[1]
            m = (y == 0) | (atks == a)
        else:
            continue
        n_b = int((m & (y == 0)).sum())
        n_s = int((m & (y == 1)).sum())
        n_sp = int(table.loc[m, "speaker_id"].nunique())
        cell["support"] = {"n_bona": n_b, "n_spoof": n_s, "n_speakers": n_sp}
        if min(n_b, n_s) < MIN_CELL_SUPPORT or n_sp < MIN_CELL_SPEAKERS:
            cell["status"] = "INCONCLUSIVE_LOW_SUPPORT"
            inconclusive.append(gname)
        else:
            cell["status"] = "PASS" if all(cell.get(f"{k}_pass", True) for k in ("min_dcf_pooled", "min_dcf_within_fold", "act_dcf")) else "FAIL"

    clean_m = conds == "clean"
    clean_base = float(min_dcf(y[clean_m], base_scores[clean_m])[0])
    clean_cand = float(min_dcf(y[clean_m], cand_scores[clean_m])[0])
    clean_delta = clean_cand - clean_base

    a13_delta = cand_attr["spoof_miss_rate_by_attack"].get("A13", 0.0) - base_attr["spoof_miss_rate_by_attack"].get("A13", 0.0)
    a15_delta = cand_attr["spoof_miss_rate_by_attack"].get("A15", 0.0) - base_attr["spoof_miss_rate_by_attack"].get("A15", 0.0)

    gates = {
        "boot_min_dcf_ci95_ub_below_0": bool(boot_min["delta_ci95_high"] < 0.0),
        "bayes_act_dcf_improved": bool(cand_blk["act_dcf"] < base_blk["act_dcf"]),
        "cllr_improved": bool(cand_blk["cllr"] < base_blk["cllr"]),
        "clean_min_dcf_nonreg": bool(clean_delta <= CLEAN_DELTA_MAX),
        "a13_miss_nonreg": bool(a13_delta <= ATTACK_MISS_DELTA_MAX),
        "a15_miss_nonreg": bool(a15_delta <= ATTACK_MISS_DELTA_MAX),
        "subgroup_110x_all_pass": bool(guards["all_pass"]),
    }
    gates["ALL_DEV_GATES_PASS"] = bool(all(gates.values()))

    return {
        "portfolio": name,
        "method": method,
        "base": base_blk,
        "pooled": cand_blk,
        "nested_thr_act_dcf": float(extra_act_dcf) if extra_act_dcf is not None else None,
        "bootstrap_min_dcf": boot_min,
        "bootstrap_act_dcf": boot_act,
        "bootstrap_cllr": boot_cllr,
        "clean_min_dcf": {"base": clean_base, "cand": clean_cand, "delta": clean_delta},
        "attack_miss_delta_pp": {"A13": float(100.0 * a13_delta), "A15": float(100.0 * a15_delta)},
        "guards": guards,
        "inconclusive_cells": inconclusive,
        "attribution": cand_attr,
        "gates": gates,
    }


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="V16 Nested Speaker-Disjoint Calibration & Dev Gates")
    p.add_argument("--exp-id", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--member", action="append", default=[], help="name=/path/to/scores_utt.parquet")
    p.add_argument("--control", action="append", default=[], help="Override V14 control name=path")
    p.add_argument("--portfolio", action="append", default=[], help="label=member1,member2,...")
    p.add_argument("--dev-split-json", default=str(DEFAULT_DEV_SPLIT))
    p.add_argument("--panel", default="cal")
    p.add_argument("--quality-cache", default=str(DEFAULT_QUALITY_CACHE))
    p.add_argument("--run-router", action="store_true")
    p.add_argument("--run-softmin-moe", action="store_true")
    p.add_argument("--deploy-variant", default="distinct_3bb_trio_fp16")
    p.add_argument("--n-boot", type=int, default=N_BOOT_DRAWS)
    p.add_argument("--disable-wandb", action="store_true")
    return p


def main(argv=None) -> dict[str, Any]:
    started = time.perf_counter()
    args = _parser().parse_args(argv)
    if args.panel != "cal":
        raise ValueError("V16 calibration must strictly run on the cal panel (ckpt is ignored)")

    split_path = Path(args.dev_split_json).resolve()
    panel, folds_by_idx, dev_split_sha, fold_speakers = load_split(split_path)

    control_specs = _parse_named(args.control, "--control") if args.control else {k: str(v) for k, v in V14_DEFAULT_CONTROLS.items()}
    member_specs = _parse_named(args.member, "--member") if args.member else {}
    all_specs = {**control_specs, **member_specs}
    if not all_specs:
        raise ValueError("No control or candidate score files supplied")

    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    run = None
    summary = None
    try:
        loaded_frames: dict[str, pd.DataFrame] = {}
        score_inputs: dict[str, Any] = {}
        mil_alpha_map: dict[str, float] = {}
        for mname, mpath_str in all_specs.items():
            mp = Path(mpath_str).resolve()
            if not mp.is_file():
                raise FileNotFoundError(f"Missing score parquet for {mname}: {mp}")
            df_m, n_ckpt = load_member_scores(mp, mname, panel, folds_by_idx, fold_speakers)
            alpha = float(_infer_alpha(df_m, mname))
            loaded_frames[mname] = df_m
            score_inputs[mname] = {
                "path": str(mp),
                "sha256": sha256_file(mp),
                "mil_alpha": alpha,
                "ckpt_rows_ignored": int(n_ckpt),
                "cal_rows": int(len(df_m)),
            }
            mil_alpha_map[mname] = alpha

        table = assemble_table(loaded_frames)
        held = held_attacks(table)
        y = table["label"].to_numpy(dtype=np.int64)
        folds = table["cal_fold"].to_numpy()
        conds = table["condition"].astype(str).to_numpy()
        atks = table["attack_id"].astype(str).to_numpy()

        # V14 Control (5-fold OOF BOSARIS ridge on V14 trio + frozen Stage 4 reference)
        ctrl_names = list(control_specs)
        v14_cv = ridge_cv(table, ctrl_names, held)
        base_oof = v14_cv["oof"]
        base_attr = _attribution(table, base_oof)

        v14_frozen_ref = None
        if Path(V14_CALIBRATOR_PATH).is_file():
            cal_v14 = json.loads(Path(V14_CALIBRATOR_PATH).read_text())
            if all(m in table.columns for m in cal_v14["model_names"]):
                s_v14, _ = apply_v15_calibrator(cal_v14, {m: table[m].to_numpy() for m in cal_v14["model_names"]}, None)
                v14_frozen_ref = score_block(y, s_v14)

        portfolios: dict[str, list[str]] = {}
        if args.portfolio:
            for item in args.portfolio:
                pname, pmembers = item.split("=", 1)
                portfolios[pname.strip()] = [x.strip() for x in pmembers.split(",") if x.strip()]
        elif member_specs:
            portfolios["v16_candidate"] = list(member_specs)
        else:
            portfolios["v14_control"] = ctrl_names

        qdf = None
        if (args.run_router or args.run_softmin_moe):
            if not Path(args.quality_cache).is_file():
                raise FileNotFoundError(f"Quality cache required for router/softmin_moe: {args.quality_cache}")
            qdf = pd.read_parquet(args.quality_cache)
            # Align to table order on (utt_id, condition)
            q_idx = qdf.set_index(["utt_id", "condition"])
            table_keys = list(zip(table["utt_id"].astype(str), table["condition"].astype(str)))
            qdf = q_idx.loc[table_keys].reset_index()

        if not args.disable_wandb:
            run = init_offline_run(
                exp_id=args.exp_id,
                run_name=args.exp_id,
                group="v16-calibration",
                job_type="calibrate",
                config={
                    "portfolios": portfolios,
                    "n_cal_rows": len(table),
                    "n_speakers": int(table["speaker_id"].nunique()),
                    "n_boot": args.n_boot,
                    "dev_split_sha256": dev_split_sha,
                },
                tags=["v16", "calibration", "cal"],
                notes="V16 nested speaker-disjoint multi-portfolio calibration",
                wandb_dir=out,
            )

        oof_out = table[["utt_id", "speaker_id", "label", "attack_id", "condition", "codec_id", "dev_partition", "cal_fold"]].copy()
        oof_out["oof_v14_control"] = base_oof

        evaluations: dict[str, Any] = {}
        winner_key = None
        winner_rank = (False, float("inf"), float("inf"))

        for pname, pmembers in portfolios.items():
            # 1. BOSARIS_RIDGE
            bos = ridge_cv(table, pmembers, held)
            ev_bos = _evaluate_candidate(pname, "bosaris_ridge", table, base_oof, bos["oof"], base_attr, held, n_boot=args.n_boot)
            ev_bos["fold_fits"] = bos["fold_fits"]
            evaluations[f"{pname}::bosaris_ridge"] = ev_bos
            oof_out[f"oof_{pname}__bosaris_ridge"] = bos["oof"]

            # 2. TEMP_PRIOR_CAL (nested cross-fitting)
            tpc = _fit_temp_prior_cv(table, pmembers, held)
            nested_thr_act = float(np.nanmean([act_dcf(y[folds == k], tpc["oof"][folds == k], thr=float(tpc["oof_nested_thr"][folds == k][0])) for k in range(N_CAL_FOLDS)]))
            ev_tpc = _evaluate_candidate(pname, "temp_prior_cal", table, base_oof, tpc["oof"], base_attr, held, extra_act_dcf=nested_thr_act, n_boot=args.n_boot)
            ev_tpc["fold_fits"] = tpc["fold_fits"]
            evaluations[f"{pname}::temp_prior_cal"] = ev_tpc
            oof_out[f"oof_{pname}__temp_prior_cal"] = tpc["oof"]

            # 3. SAFE_ROUTER (optional quality-feature router)
            if args.run_router and qdf is not None:
                feats = qdf[list(QUALITY_FEATURES)].to_numpy(dtype=np.float64)
                supp = qdf["quality_supported"].to_numpy(dtype=bool)
                groups_all = np.array([channel_group(c) for c in conds], dtype=object)
                r_oof = np.full(len(table), np.nan, dtype=np.float64)
                r_folds = []
                for k in range(N_CAL_FOLDS):
                    fit_mask = (folds != k) & ~((y == 1) & (atks == held[k]))
                    va_mask = folds == k
                    cfg = select_router_config(tpc["oof"][fit_mask], y[fit_mask], groups_all[fit_mask], feats[fit_mask], supp[fit_mask], folds[fit_mask], conds[fit_mask], atks[fit_mask])
                    win_cfg = cfg.get("winner")
                    if win_cfg is None:
                        r_oof[va_mask] = tpc["oof"][va_mask]
                        r_folds.append({"fold": k, "fallback": True, "winner": None})
                    else:
                        router = fit_router(tpc["oof"][fit_mask], y[fit_mask], groups_all[fit_mask], feats[fit_mask], supp[fit_mask], confidence_threshold=win_cfg["confidence_threshold"], shrinkage=win_cfg["shrinkage"])
                        art_k = _build_global_artifact(table.loc[fit_mask], pmembers, "temp_prior_cal", mil_alpha_map=mil_alpha_map, dev_split_sha=dev_split_sha, deploy_variant=args.deploy_variant, router_obj=router)
                        s_r, _ = apply_v15_calibrator(art_k, {m: table.loc[va_mask, m].to_numpy() for m in pmembers}, qdf.loc[va_mask].reset_index(drop=True))
                        r_oof[va_mask] = s_r
                        r_folds.append({"fold": k, "fallback": False, **win_cfg})
                ev_r = _evaluate_candidate(pname, "safe_router", table, base_oof, r_oof, base_attr, held, n_boot=args.n_boot)
                ev_r["fold_router_configs"] = r_folds
                evaluations[f"{pname}::safe_router"] = ev_r
                oof_out[f"oof_{pname}__safe_router"] = r_oof

            # 4. SOFTMIN_MOE (strictly nested inner-CV quality-routed Mixture-of-Experts on softmin-augmented z-scores)
            if args.run_softmin_moe and qdf is not None:
                feats = qdf[list(QUALITY_FEATURES)].to_numpy(dtype=np.float64)
                supp = qdf["quality_supported"].to_numpy(dtype=bool)
                groups_all = np.array([channel_group(c) for c in conds], dtype=object)
                x_all = table[pmembers].to_numpy(dtype=np.float64)
                m_oof = np.full(len(table), np.nan, dtype=np.float64)
                m_folds = []
                for k in range(N_CAL_FOLDS):
                    fit_mask = (folds != k) & ~((y == 1) & (atks == held[k]))
                    va_mask = folds == k
                    ml_k, beta_k, sel_info_k = select_softmin_moe_config(
                        x_all[fit_mask],
                        y[fit_mask],
                        feats[fit_mask],
                        supp[fit_mask],
                        groups_all[fit_mask],
                        folds[fit_mask],
                        members=pmembers,
                        mil_alpha_map=mil_alpha_map,
                        dev_split_sha=dev_split_sha,
                        deploy_variant=args.deploy_variant,
                    )
                    art_k = fit_softmin_moe_calibrator(
                        x_all[fit_mask],
                        y[fit_mask],
                        feats[fit_mask],
                        supp[fit_mask],
                        groups_all[fit_mask],
                        members=pmembers,
                        mil_alpha_map=mil_alpha_map,
                        dev_split_sha=dev_split_sha,
                        deploy_variant=args.deploy_variant,
                        moe_lam=ml_k,
                        beta=beta_k,
                        inner_selection=sel_info_k,
                    )
                    s_m, _ = apply_v15_calibrator(
                        art_k,
                        {m: table.loc[va_mask, m].to_numpy() for m in pmembers},
                        qdf.loc[va_mask].reset_index(drop=True),
                    )
                    m_oof[va_mask] = s_m
                    m_folds.append({"fold": k, "moe_lam": float(ml_k), "beta": float(beta_k), "inner_selection": sel_info_k})
                ev_m = _evaluate_candidate(pname, "softmin_moe", table, base_oof, m_oof, base_attr, held, n_boot=args.n_boot)
                ev_m["fold_softmin_moe_configs"] = m_folds
                evaluations[f"{pname}::softmin_moe"] = ev_m
                oof_out[f"oof_{pname}__softmin_moe"] = m_oof

            cand_entries = [(f"{pname}::bosaris_ridge", ev_bos), (f"{pname}::temp_prior_cal", ev_tpc)]
            if args.run_router and qdf is not None:
                cand_entries.append((f"{pname}::safe_router", ev_r))
            if args.run_softmin_moe and qdf is not None:
                cand_entries.append((f"{pname}::softmin_moe", ev_m))
            for key_c, ev_c in cand_entries:
                score_tuple = (
                    not ev_c["gates"]["ALL_DEV_GATES_PASS"],
                    ev_c["pooled"]["min_dcf"],
                    ev_c["pooled"]["act_dcf"],
                )
                if winner_key is None or score_tuple < winner_rank:
                    winner_rank = score_tuple
                    winner_key = key_c

        win_pname, win_method = winner_key.split("::", 1)
        win_members = portfolios[win_pname]
        if win_method == "softmin_moe":
            if qdf is None:
                raise RuntimeError("softmin_moe selected as winner without quality features")
            feats = qdf[list(QUALITY_FEATURES)].to_numpy(dtype=np.float64)
            supp = qdf["quality_supported"].to_numpy(dtype=bool)
            groups_all = np.array([channel_group(c) for c in conds], dtype=object)
            x_win = table[win_members].to_numpy(dtype=np.float64)
            ml_full, beta_full, sel_full = select_softmin_moe_config(
                x_win, y, feats, supp, groups_all, folds,
                members=win_members,
                mil_alpha_map=mil_alpha_map,
                dev_split_sha=dev_split_sha,
                deploy_variant=args.deploy_variant,
            )
            frozen_cal = fit_softmin_moe_calibrator(
                x_win, y, feats, supp, groups_all,
                members=win_members,
                mil_alpha_map=mil_alpha_map,
                dev_split_sha=dev_split_sha,
                deploy_variant=args.deploy_variant,
                moe_lam=ml_full,
                beta=beta_full,
                inner_selection=sel_full,
            )
            rt_llr, _ = apply_v15_calibrator(frozen_cal, {m: table[m].to_numpy() for m in win_members}, qdf)
            if not np.isfinite(rt_llr).all():
                raise FloatingPointError("Frozen softmin_moe calibrator round-trip produced non-finite scores")
        else:
            win_router_obj = None
            if win_method == "safe_router" and qdf is not None:
                tpc_global = _fit_temp_prior_cv(table, win_members, held)
                feats = qdf[list(QUALITY_FEATURES)].to_numpy(dtype=np.float64)
                supp = qdf["quality_supported"].to_numpy(dtype=bool)
                groups_all = np.array([channel_group(c) for c in conds], dtype=object)
                cfg = select_router_config(tpc_global["oof"], y, groups_all, feats, supp, folds, conds, atks)
                if cfg.get("winner") is not None:
                    win_router_obj = fit_router(
                        tpc_global["oof"], y, groups_all, feats, supp,
                        confidence_threshold=cfg["winner"]["confidence_threshold"],
                        shrinkage=cfg["winner"]["shrinkage"],
                    )
            frozen_cal = _build_global_artifact(
                table, win_members, "temp_prior_cal" if win_method == "safe_router" else win_method,
                mil_alpha_map=mil_alpha_map,
                dev_split_sha=dev_split_sha,
                deploy_variant=args.deploy_variant,
                router_obj=win_router_obj,
            )
        cal_json_path = out / "stage6_v16_calibrator_frozen.json"
        write_json(cal_json_path, _sanitize(frozen_cal))
        oof_path = out / "oof_scores.parquet"
        oof_out.to_parquet(oof_path, index=False)

        report = {
            "version": 16,
            "stage": "v16-calibration",
            "exp_id": args.exp_id,
            "panel": "cal",
            "n_cal_rows": int(len(table)),
            "n_cal_speakers": int(table["speaker_id"].nunique()),
            "n_cal_utterances": int(table["utt_id"].nunique()),
            "dev_split": str(split_path),
            "dev_split_sha256": dev_split_sha,
            "held_attack_per_fold": {str(k): v for k, v in held.items()},
            "score_inputs": score_inputs,
            "v14_control": {"members": ctrl_names, "pooled": score_block(y, base_oof), "attribution": base_attr},
            "v14_frozen_json_ref": v14_frozen_ref,
            "candidates": evaluations,
            "winner": winner_key,
            "winner_gates": evaluations[winner_key]["gates"],
            "calibrator_path": str(cal_json_path),
            "calibrator_sha256": sha256_file(cal_json_path),
            "wall_sec": time.perf_counter() - started,
        }
        report_path = out / "calibration_report.json"
        write_json(report_path, _sanitize(report))

        summary = {
            "run_status": "completed",
            "exp_id": args.exp_id,
            "winner": winner_key,
            "all_dev_gates_pass": bool(evaluations[winner_key]["gates"]["ALL_DEV_GATES_PASS"]),
            "winner_min_dcf": float(evaluations[winner_key]["pooled"]["min_dcf"]),
            "winner_act_dcf": float(evaluations[winner_key]["pooled"]["act_dcf"]),
            "v14_control_min_dcf": float(report["v14_control"]["pooled"]["min_dcf"]),
            "v14_control_act_dcf": float(report["v14_control"]["pooled"]["act_dcf"]),
        }
        if run is not None:
            run.log({f"cal/{k}": v for k, v in summary.items() if isinstance(v, (int, float))})
            run.summary.update(summary)
    finally:
        if run is not None:
            finish_offline_run(run, summary or {"run_status": "failed"})

    if run is not None:
        _complete(out, Path(run.dir).parent)
    else:
        hashes = {
            fn: sha256_file(out / fn)
            for fn in ("calibration_report.json", "oof_scores.parquet", "stage6_v16_calibrator_frozen.json")
            if (out / fn).is_file()
        }
        write_json(out / "complete.json", {"status": "completed", "exp_id": args.exp_id, "hashes": hashes})
    return report


if __name__ == "__main__":
    main()
