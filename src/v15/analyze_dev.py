"""CPU-only Step 2 paired codec/tandem dev controls and Step 3 matched-pilot gate verification.

``--mode controls`` reads scored dev utterance parquets written by ``src.v15.eval_dev`` and reports
(per score source) fixed-threshold paired clean-vs-coded attribution, a clean-first location-only
transport check, the four-condition C07 tandem interaction and the optional operating-point-weighted
rank-reversal probe.  ``--mode pilot_gate`` joins the two Step 3 arms and emits a fail-closed
``GO`` / ``NO_GO`` decision built on ``metrics_v15.evaluate_pilot_gates``.

Decision rule everywhere: a higher score is spoof and ``score >= threshold`` rejects the recording, so a
bona fide recording is wrong when ``score >= thr`` and a spoof recording is wrong when ``score < thr``.
Costs use the Track 1 normalisation of ``src.v14.metrics.act_dcf``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.v14.metrics import min_dcf

from .config import (
    BOOT_SEED, DCF_C_FA, DCF_C_MISS, DCF_LLR_THRESHOLD, DCF_P_SPOOF, MIN_VALID_BOOT_DRAWS,
    N_BOOT_DRAWS, PILOT_CLEAN_DELTA_MAX, PILOT_GATE_CODECS, PILOT_RIR_REL_MAX, REPO_ROOT,
)
from .metrics_v15 import evaluate_pilot_gates, paired_min_dcf_bootstrap

SCORE_COL = "blended"
REQUIRED_COLUMNS = (
    "utt_id", "speaker_id", "label", "attack_id", "condition", "codec_id", "dev_partition", "cal_fold",
    SCORE_COL,
)
OPTIONAL_COLUMNS = ("codec_q", "mp3_q", "encodec_q", "duration_sec", "num_frames")
CAL_PARTITIONS = tuple(f"cal_{k}" for k in range(5))
DEV_PARTITIONS = ("ckpt", *CAL_PARTITIONS)
MIN_SPEAKERS = 30
CLASS_NAMES = ("bona_fide", "spoof")
HELD_OUT_NEURAL = ("dac", "mimi")
FIR_START_EPOCH = 4
EXPOSURE_RATE_TOL = 0.05
TANDEM_VIEWS = ("clean", "C05", "C04", "C07")  # clean, MP3-only, EnCodec-only, MP3->EnCodec tandem

# Normalised Track 1 weights; identical to the scaling inside ``src.v14.metrics.act_dcf``.
_DCF_NORM = min(DCF_C_MISS * (1.0 - DCF_P_SPOOF), DCF_C_FA * DCF_P_SPOOF)
W_BONA_FIDE = DCF_C_MISS * (1.0 - DCF_P_SPOOF) / _DCF_NORM  # 1.9: rejecting bona fide
W_SPOOF = DCF_C_FA * DCF_P_SPOOF / _DCF_NORM  # 1.0: accepting spoof

LOW_SUPPORT = "INCONCLUSIVE_LOW_SUPPORT"
INSUFFICIENT_CELLS = "INCONCLUSIVE_INSUFFICIENT_CELLS"


# ----------------------------------------------------------------------------- generic helpers
def to_jsonable(obj):
    """Recursively convert numpy/pandas values; non-finite floats become ``None``."""
    if isinstance(obj, dict):
        return {str(key): to_jsonable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(value) for value in obj]
    if isinstance(obj, np.ndarray):
        return [to_jsonable(value) for value in obj.tolist()]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(payload), indent=2, allow_nan=False) + "\n")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve(path):
    path = Path(path)
    if path.is_absolute() or path.exists():
        return path
    return REPO_ROOT / path


def _stable_int(*parts):
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "big")


def error_indicators(labels, scores, thr):
    """1 where the frozen-threshold decision is wrong (``score >= thr`` means spoof); ``thr`` may be per row."""
    y = np.asarray(labels).astype(np.int64)
    return ((np.asarray(scores, dtype=np.float64) >= thr) != (y == 1)).astype(np.int64)


def dcf_from_errors(labels, errors):
    """Normalised Track 1 DCF: 1.9 * P(reject bona fide) + 1.0 * P(accept spoof); equals ``act_dcf`` to rounding."""
    y = np.asarray(labels).astype(np.int64)
    e = np.asarray(errors, dtype=np.float64)
    if not (y == 0).any() or not (y == 1).any():
        raise ValueError("DCF requires both classes")
    return float(W_BONA_FIDE * e[y == 0].mean() + W_SPOOF * e[y == 1].mean())


def fit_threshold(labels, scores):
    """Track 1 minDCF-optimal cutoff in the ``score >= thr`` convention (finite or an error)."""
    thr = min_dcf(labels, scores)[1]
    if not math.isfinite(thr):
        raise ValueError("Degenerate (non-finite) minDCF threshold")
    return float(thr)


def speaker_cost_bootstrap(labels, speakers, contrast, *, n_boot=N_BOOT_DRAWS, seed=BOOT_SEED,
                           min_valid=MIN_VALID_BOOT_DRAWS):
    """Speaker-cluster bootstrap of ``1.9 * mean_bona_fide(contrast) + 1.0 * mean_spoof(contrast)``.

    Same resampling rule as the V15 repo: sorted unique speakers, ``default_rng(seed).integers(0, n, n)``
    per draw, 2.5/97.5 percentiles, draws lacking a class are discarded and counted.
    """
    y = np.asarray(labels).astype(np.int64)
    c = np.asarray(contrast, dtype=np.float64)
    bf, sp = y == 0, y == 1
    if not bf.any() or not sp.any():
        raise ValueError("Bootstrap requires both classes")
    names, inverse = np.unique(np.asarray(speakers).astype(str), return_inverse=True)
    ns = len(names)
    sum_bf = np.bincount(inverse, weights=np.where(bf, c, 0.0), minlength=ns)
    sum_sp = np.bincount(inverse, weights=np.where(sp, c, 0.0), minlength=ns)
    cnt_bf = np.bincount(inverse, weights=bf.astype(float), minlength=ns)
    cnt_sp = np.bincount(inverse, weights=sp.astype(float), minlength=ns)
    point = float(W_BONA_FIDE * c[bf].mean() + W_SPOOF * c[sp].mean())
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, ns, size=ns), minlength=ns)
        nb, nsp = counts @ cnt_bf, counts @ cnt_sp
        if nb == 0 or nsp == 0:
            continue
        draws.append(W_BONA_FIDE * (counts @ sum_bf) / nb + W_SPOOF * (counts @ sum_sp) / nsp)
    low = high = None
    if draws:
        low, high = map(float, np.percentile(draws, [2.5, 97.5]))
    return {
        "point": point, "ci95_low": low, "ci95_high": high, "n_boot": int(n_boot),
        "n_valid_boot": len(draws), "n_discarded": int(n_boot) - len(draws),
        "valid_draws_ok": len(draws) >= min_valid, "n_speakers": ns,
    }


def _support(n_spk_bf, n_spk_sp, boot, min_speakers):
    ok = n_spk_bf >= min_speakers and n_spk_sp >= min_speakers and boot["valid_draws_ok"]
    return "OK" if ok else LOW_SUPPORT


def _auc(labels, scores):
    y = np.asarray(labels)
    return float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else None


def _min_dcf_value(labels, scores):
    return float(min_dcf(labels, scores)[0])


# ----------------------------------------------------------------------------- loading
def load_dev_split(path):
    """Minimal re-implementation of ``eval_dev._load_split`` (avoids importing torch/wandb)."""
    path = _resolve(path)
    split = json.loads(path.read_text())
    panel = {str(uid): str(spk) for uid, spk in split["dev_2400_panel"].items()}
    owner = {uid: "ckpt" for uid in panel}
    fold_speakers = {}
    for key, fold in split["dev_cal_folds"].items():
        name = f"cal_{int(key)}"
        fold_speakers[name] = set(map(str, fold.get("speaker_ids", [])))
        for uid in map(str, fold["utterance_ids"]):
            if uid in owner:
                raise ValueError(f"Dev split partitions overlap at {uid}")
            owner[uid] = name
    if not panel or not fold_speakers:
        raise ValueError("Dev split lacks a checkpoint panel or calibration folds")
    return {"path": str(path), "sha256": sha256_file(path), "owner": owner, "panel_speaker": panel,
            "fold_speakers": fold_speakers}


def load_scored_frame(path, split=None, *, name="scores", score_col=SCORE_COL):
    """Read and strictly validate a scored dev utterance parquet (optionally joined to the frozen split)."""
    frame = pd.read_parquet(_resolve(path))
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing or not frame.columns.is_unique:
        raise ValueError(f"{name}: missing columns {missing} or duplicate columns")
    frame = frame.reset_index(drop=True).copy()
    non_attack = [c for c in REQUIRED_COLUMNS if c != "attack_id"]
    if frame[non_attack].isna().any().any():
        raise ValueError(f"{name}: null values in required metadata/score columns")
    for col in ("utt_id", "speaker_id", "condition", "codec_id", "dev_partition"):
        frame[col] = frame[col].astype(str)
    frame["attack_id"] = frame["attack_id"].fillna("").astype(str)
    labels = pd.to_numeric(frame["label"], errors="raise")
    if not labels.isin([0, 1]).all():
        raise ValueError(f"{name}: labels must be 0 (bona fide) or 1 (spoof)")
    frame["label"] = labels.astype(np.int64)
    frame[score_col] = pd.to_numeric(frame[score_col], errors="raise").astype(np.float64)
    if not np.isfinite(frame[score_col].to_numpy()).all():
        raise ValueError(f"{name}: scores must be finite")
    frame["cal_fold"] = pd.to_numeric(frame["cal_fold"], errors="raise").astype(np.int64)
    if (frame["speaker_id"].str.strip().str.casefold().isin(["", "unknown"])).any():
        raise ValueError(f"{name}: unknown speaker IDs")
    if (frame["utt_id"] == "").any() or (frame["condition"] == "").any():
        raise ValueError(f"{name}: empty utt_id or condition")
    if frame.duplicated(["utt_id", "condition"]).any():
        raise ValueError(f"{name}: duplicate (utt_id, condition) rows")
    if "clean" not in set(frame["condition"]):
        raise ValueError(f"{name}: no clean rows")
    if (frame.loc[frame["label"] == 1, "attack_id"] == "").any():
        raise ValueError(f"{name}: spoof rows need attack_id")
    bad = sorted(set(frame["dev_partition"]) - set(DEV_PARTITIONS))
    if bad:
        raise ValueError(f"{name}: unknown dev_partition values {bad}")
    expected_fold = frame["dev_partition"].map({p: (-1 if p == "ckpt" else int(p[4:])) for p in DEV_PARTITIONS})
    if (expected_fold != frame["cal_fold"]).any():
        raise ValueError(f"{name}: cal_fold disagrees with dev_partition")
    roots = frame.groupby("utt_id")[["speaker_id", "label", "attack_id", "dev_partition"]].nunique()
    if (roots > 1).any().any():
        raise ValueError(f"{name}: root metadata differs across conditions")
    if (frame.groupby("speaker_id")["dev_partition"].nunique() > 1).any():
        raise ValueError(f"{name}: a speaker spans several dev partitions")
    if split is not None:
        owner = frame["utt_id"].map(split["owner"])
        if owner.isna().any():
            raise ValueError(f"{name}: {int(owner.isna().sum())} rows lie outside the frozen dev split")
        if (owner != frame["dev_partition"]).any():
            raise ValueError(f"{name}: dev_partition disagrees with the frozen dev split")
        panel = frame["dev_partition"] == "ckpt"
        if (frame.loc[panel, "utt_id"].map(split["panel_speaker"]) != frame.loc[panel, "speaker_id"]).any():
            raise ValueError(f"{name}: speaker_id disagrees with dev_2400_panel")
        for part, speakers in split["fold_speakers"].items():
            rows = frame.loc[frame["dev_partition"] == part, "speaker_id"]
            if speakers and not rows.isin(speakers).all():
                raise ValueError(f"{name}: speakers outside {part} of the frozen split")
    for col in OPTIONAL_COLUMNS:
        if col in frame:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame


# ----------------------------------------------------------------------------- operating points
def _operating_point(fit, score_col):
    labels, scores = fit["label"].to_numpy(), fit[score_col].to_numpy()
    if len(np.unique(labels)) != 2:
        raise ValueError("Threshold fit rows need both classes")
    return {
        "threshold": fit_threshold(labels, scores),
        "clean_iqr": float(np.percentile(scores, 75) - np.percentile(scores, 25)),
        "n_fit_roots": int(len(fit)), "n_fit_speakers": int(fit["speaker_id"].nunique()),
        "fit_partitions": sorted(set(fit["dev_partition"])),
    }


def fit_operating_points(frame, score_col=SCORE_COL):
    """Cross-fitted clean-first thresholds.

    ``cal_k`` is scored with a minDCF threshold fitted on clean roots of the *other* calibration folds, and
    ``ckpt`` with one fitted on every calibration fold.  No threshold ever sees its own partition's labels.
    """
    clean = frame[(frame["condition"] == "clean") & frame["dev_partition"].str.startswith("cal_")]
    folds = sorted(set(clean["dev_partition"]))
    if len(folds) < 2:
        raise ValueError("Cross-fitting needs at least two calibration folds with clean rows")
    points = {fold: _operating_point(clean[clean["dev_partition"] != fold], score_col) for fold in folds}
    points["ckpt"] = _operating_point(clean, score_col)
    return points


def _by_partition(partitions, op_points, key):
    values = pd.Series(partitions).map({part: point[key] for part, point in op_points.items()})
    if values.isna().any():
        raise ValueError(f"No operating point for partitions {sorted(set(pd.Series(partitions)[values.isna()]))}")
    return values.to_numpy(dtype=np.float64)


# ----------------------------------------------------------------------------- paired attribution
def build_pairs(frame, condition, score_col=SCORE_COL):
    """Roots that own both a clean and a ``condition`` view (one row per root)."""
    meta = ["utt_id", "speaker_id", "label", "attack_id", "dev_partition", "cal_fold"]
    clean = frame.loc[frame["condition"] == "clean", [*meta, score_col]].rename(columns={score_col: "s_clean"})
    keep = ["utt_id", score_col, *[c for c in OPTIONAL_COLUMNS if c in frame]]
    coded = frame.loc[frame["condition"] == condition, keep].rename(columns={score_col: "s_coded"})
    return clean.merge(coded, on="utt_id", how="inner", validate="one_to_one").reset_index(drop=True)


def _cell_filters(pairs, condition):
    yield condition, np.ones(len(pairs), dtype=bool)
    if condition == "C07" and {"mp3_q", "encodec_q"} <= set(pairs.columns):
        cells = pairs[["mp3_q", "encodec_q"]].dropna()
        for (m, e), idx in cells[(cells > 0).all(axis=1)].groupby(["mp3_q", "encodec_q"]).groups.items():
            mask = np.zeros(len(pairs), dtype=bool)
            mask[list(idx)] = True
            yield f"C07:mp3_q{int(m)}:encodec_q{int(e)}", mask
    elif condition != "C07" and "codec_q" in pairs and pairs["codec_q"].notna().any():
        for q, idx in pairs.loc[pairs["codec_q"] > 0].groupby("codec_q").groups.items():
            mask = np.zeros(len(pairs), dtype=bool)
            mask[list(idx)] = True
            yield f"{condition}:q{int(q)}", mask


def _class_block(mask, ec, ek, sc, sd, spk):
    n = int(mask.sum())
    if n == 0:
        return {"n_roots": 0}
    harm, rev = (ek[mask] == 1) & (ec[mask] == 0), (ek[mask] == 0) & (ec[mask] == 1)
    return {
        "n_roots": n, "n_speakers": int(pd.unique(spk[mask]).size),
        "err_clean": float(ec[mask].mean()), "err_coded": float(ek[mask].mean()),
        "harmful_0to1_count": int(harm.sum()), "harmful_0to1_rate": float(harm.mean()),
        "reversal_1to0_count": int(rev.sum()), "reversal_1to0_rate": float(rev.mean()),
        "net_error_shift": float((ek[mask] - ec[mask]).mean()),
        "mean_score_displacement": float((sd[mask] - sc[mask]).mean()),
        "median_score_displacement": float(np.median(sd[mask] - sc[mask])),
        "sd_clean": float(sc[mask].std()), "sd_coded": float(sd[mask].std()),
    }


def attribution_cell(pairs, thr, *, name, min_speakers=MIN_SPEAKERS, n_boot=N_BOOT_DRAWS, seed=BOOT_SEED):
    """Frozen-threshold paired attribution of clean -> coded on identical roots."""
    y = pairs["label"].to_numpy()
    spk = pairs["speaker_id"].to_numpy()
    sc, sd = pairs["s_clean"].to_numpy(), pairs["s_coded"].to_numpy()
    n_bf_spk = int(pd.unique(spk[y == 0]).size)
    n_sp_spk = int(pd.unique(spk[y == 1]).size)
    base = {"cell": name, "n_roots": int(len(pairs)), "n_speakers_bona_fide": n_bf_spk,
            "n_speakers_spoof": n_sp_spk, "min_speakers": int(min_speakers)}
    if n_bf_spk == 0 or n_sp_spk == 0:
        return {**base, "support_status": LOW_SUPPORT, "reason": "a class is empty"}
    ec, ek = error_indicators(y, sc, thr), error_indicators(y, sd, thr)
    delta = ek - ec
    harm, rev = ((ek == 1) & (ec == 0)).astype(float), ((ek == 0) & (ec == 1)).astype(float)
    boot = speaker_cost_bootstrap(y, spk, delta, n_boot=n_boot, seed=seed)
    result = {
        **base,
        "bona_fide": _class_block(y == 0, ec, ek, sc, sd, spk),
        "spoof": _class_block(y == 1, ec, ek, sc, sd, spk),
        "normalized_cost": {
            "weights": {"bona_fide": W_BONA_FIDE, "spoof": W_SPOOF},
            "clean_act_dcf": dcf_from_errors(y, ec), "coded_act_dcf": dcf_from_errors(y, ek),
            "delta_act_dcf": dcf_from_errors(y, ek) - dcf_from_errors(y, ec),
            "harmful_0to1_cost": float(W_BONA_FIDE * harm[y == 0].mean() + W_SPOOF * harm[y == 1].mean()),
            "reversal_1to0_cost": float(W_BONA_FIDE * rev[y == 0].mean() + W_SPOOF * rev[y == 1].mean()),
            "bootstrap": boot,
        },
    }
    reopt = {"clean_min_dcf": _min_dcf_value(y, sc), "coded_min_dcf": _min_dcf_value(y, sd),
             "clean_roc_auc": _auc(y, sc), "coded_roc_auc": _auc(y, sd)}
    reopt["delta_min_dcf"] = reopt["coded_min_dcf"] - reopt["clean_min_dcf"]
    reopt["delta_roc_auc"] = reopt["coded_roc_auc"] - reopt["clean_roc_auc"]
    try:
        frames = [pd.DataFrame({
            "utt_id": pairs["utt_id"], "speaker_id": spk, "label": y, "attack_id": pairs["attack_id"],
            "codec_id": "cell", "score": col}) for col in (sc, sd)]
        reopt["delta_min_dcf_bootstrap"] = paired_min_dcf_bootstrap(
            frames[0], frames[1], "score", "score", n_boot=n_boot, seed=seed)
    except ValueError as exc:
        reopt["delta_min_dcf_bootstrap"] = {"status": "unavailable", "error": str(exc)}
    result["within_cell_reoptimized"] = reopt
    result["support_status"] = _support(n_bf_spk, n_sp_spk, boot, min_speakers)
    return result


# ----------------------------------------------------------------------------- location-only transport
def transport_check(frame, pairs, op_points, condition, *, min_speakers=MIN_SPEAKERS, n_boot=N_BOOT_DRAWS,
                    seed=BOOT_SEED, score_col=SCORE_COL):
    """Clean-first intercept, then the incremental coded intercept fitted on the *same* fit speakers.

    Four operating points are scored on the coded views: raw LLR cutoff, the frozen clean-first threshold,
    a clean refit on the coded fit speakers (the shared clean correction), and the coded refit.  The
    incremental term is ``coded refit - clean refit`` on identical fit speakers.
    """
    cal = frame[frame["dev_partition"].str.startswith("cal_")]
    pieces, skipped = [], []
    for part, group in pairs.groupby("dev_partition"):
        fit = cal[cal["dev_partition"] != part]
        coded_fit = fit[fit["condition"] == condition]
        clean_fit = fit[(fit["condition"] == "clean") & fit["speaker_id"].isin(coded_fit["speaker_id"])]
        if coded_fit["label"].nunique() < 2 or clean_fit["label"].nunique() < 2:
            skipped.append(part)
            continue
        pieces.append(group.assign(
            thr_raw=DCF_LLR_THRESHOLD, thr_clean_first=op_points[part]["threshold"],
            thr_clean_same=fit_threshold(clean_fit["label"], clean_fit[score_col]),
            thr_coded=fit_threshold(coded_fit["label"], coded_fit[score_col]),
        ))
    if not pieces:
        return {"support_status": LOW_SUPPORT, "reason": "no partition has a two-class coded fit set",
                "skipped_partitions": skipped}
    ev = pd.concat(pieces, ignore_index=True)
    y, spk, sd, sc = ev["label"].to_numpy(), ev["speaker_id"].to_numpy(), ev["s_coded"].to_numpy(), ev["s_clean"].to_numpy()
    n_bf_spk, n_sp_spk = (int(pd.unique(spk[y == k]).size) for k in (0, 1))
    if n_bf_spk == 0 or n_sp_spk == 0:
        return {"support_status": LOW_SUPPORT, "reason": "a class is empty", "skipped_partitions": skipped}
    errs = {op: error_indicators(y, sd, ev[f"thr_{op}"].to_numpy())
            for op in ("raw", "clean_first", "clean_same", "coded")}
    coded_cost = {op: dcf_from_errors(y, e) for op, e in errs.items()}
    clean_cost = {op: dcf_from_errors(y, error_indicators(y, sc, ev[f"thr_{op}"].to_numpy()))
                  for op in ("raw", "clean_first")}
    incremental = speaker_cost_bootstrap(y, spk, errs["coded"] - errs["clean_same"], n_boot=n_boot, seed=seed)
    vs_frozen = speaker_cost_bootstrap(y, spk, errs["coded"] - errs["clean_first"], n_boot=n_boot, seed=seed)
    return {
        "n_roots": int(len(ev)), "n_speakers_bona_fide": n_bf_spk, "n_speakers_spoof": n_sp_spk,
        "skipped_partitions": skipped,
        "coded_act_dcf_by_operating_point": {
            "raw_llr": coded_cost["raw"], "clean_first_frozen": coded_cost["clean_first"],
            "clean_refit_same_fit_speakers": coded_cost["clean_same"], "coded_refit": coded_cost["coded"]},
        "clean_act_dcf_by_operating_point": {"raw_llr": clean_cost["raw"], "clean_first_frozen": clean_cost["clean_first"]},
        "mean_threshold_shift_coded_minus_clean_same": float((ev["thr_coded"] - ev["thr_clean_same"]).mean()),
        "incremental_coded_over_shared_clean_correction": incremental,
        "coded_refit_vs_frozen_clean_first": vs_frozen,
        "incremental_ci_excludes_zero": bool(
            incremental["ci95_low"] is not None and (incremental["ci95_low"] > 0 or incremental["ci95_high"] < 0)),
        "interpretation_note": (
            "A negative incremental term means a coded-specific intercept helps beyond the shared clean correction. "
            "Inspect within-cell ROC/minDCF and classwise score shifts before attributing a change to location transport; "
            "a clean calibration gain alone can make a benign shift look correctable. Bootstrap is conditional on the "
            "frozen cross-fitted thresholds."),
        "support_status": _support(n_bf_spk, n_sp_spk, incremental, min_speakers),
    }


# ----------------------------------------------------------------------------- tandem interaction
def interaction_exact(quads, thr, *, min_speakers=MIN_SPEAKERS, n_boot=N_BOOT_DRAWS, seed=BOOT_SEED, name="pooled"):
    """``e(tandem) - e(MP3) - e(EnCodec) + e(clean)`` on identical roots, classwise and cost-weighted."""
    y, spk = quads["label"].to_numpy(), quads["speaker_id"].to_numpy()
    n_bf_spk, n_sp_spk = (int(pd.unique(spk[y == k]).size) for k in (0, 1))
    base = {"cell": name, "n_roots": int(len(quads)), "n_speakers_bona_fide": n_bf_spk,
            "n_speakers_spoof": n_sp_spk}
    if n_bf_spk == 0 or n_sp_spk == 0:
        return {**base, "support_status": LOW_SUPPORT, "reason": "a class is empty"}
    err = {view: error_indicators(y, quads[f"s_{view}"].to_numpy(), thr) for view in ("clean", "mp3", "enc", "tan")}
    inter = err["tan"] - err["mp3"] - err["enc"] + err["clean"]
    boot = speaker_cost_bootstrap(y, spk, inter, n_boot=n_boot, seed=seed)
    attacks = quads["attack_id"].to_numpy()
    per_attack = {}
    for attack in sorted(set(attacks[y == 1])):
        sel = (y == 0) | ((y == 1) & (attacks == attack))
        per_attack[attack] = {
            "n_spoof_roots": int(((y == 1) & (attacks == attack)).sum()),
            "point": float(W_BONA_FIDE * inter[y == 0].mean() + W_SPOOF * inter[(y == 1) & (attacks == attack)].mean()),
        } if sel.any() else {}
    signs = {np.sign(v["point"]) for v in per_attack.values() if v and v["point"] != 0}
    result = {
        **base, "mode": "exact_root_quads",
        "bona_fide_interaction": float(inter[y == 0].mean()), "spoof_interaction": float(inter[y == 1].mean()),
        "normalized_cost_contrast": boot["point"], "bootstrap": boot,
        "act_dcf_by_view": {view: dcf_from_errors(y, e) for view, e in err.items()},
        "within_cell_min_dcf": {view: _min_dcf_value(y, quads[f"s_{view}"].to_numpy()) for view in err},
        "within_cell_roc_auc": {view: _auc(y, quads[f"s_{view}"].to_numpy()) for view in err},
        "per_attack_point": per_attack, "sign_consistent_across_attacks": len(signs) <= 1,
        "ci_excludes_zero": bool(boot["ci95_low"] is not None and (boot["ci95_low"] > 0 or boot["ci95_high"] < 0)),
        "support_status": _support(n_bf_spk, n_sp_spk, boot, min_speakers),
    }
    result["claim_status"] = (
        "KILL_CI_INCLUDES_ZERO" if not result["ci_excludes_zero"] else
        "KILL_SIGN_REVERSES_ACROSS_ATTACKS" if not result["sign_consistent_across_attacks"] else
        "DIRECTION_ONLY_NEEDS_HELD_ATTACK_REPLICATION")
    return result


def _quad_table(frame, score_col=SCORE_COL):
    """Roots owning clean + C05 + C04 + C07 views, joined on quality when the quality columns exist."""
    views = {name: frame[frame["condition"] == name] for name in TANDEM_VIEWS}
    meta = ["utt_id", "speaker_id", "label", "attack_id", "dev_partition"]
    quads = views["clean"][[*meta, score_col]].rename(columns={score_col: "s_clean"})
    has_q = (
        {"codec_q"} <= set(frame.columns) and {"mp3_q", "encodec_q"} <= set(frame.columns)
        and views["C07"][["mp3_q", "encodec_q"]].notna().all().all()
        and (views["C07"][["mp3_q", "encodec_q"]] > 0).all().all()
        and views["C05"]["codec_q"].gt(0).all() and views["C04"]["codec_q"].gt(0).all()
    ) if all(len(v) for v in views.values()) else False
    c07 = views["C07"][["utt_id", score_col, *(["mp3_q", "encodec_q"] if has_q else [])]].rename(columns={score_col: "s_tan"})
    c05 = views["C05"][["utt_id", score_col, *(["codec_q"] if has_q else [])]].rename(columns={score_col: "s_mp3"})
    c04 = views["C04"][["utt_id", score_col, *(["codec_q"] if has_q else [])]].rename(columns={score_col: "s_enc"})
    if has_q:
        c05 = c05.rename(columns={"codec_q": "mp3_q"})
        c04 = c04.rename(columns={"codec_q": "encodec_q"})
        merged = quads.merge(c07, on="utt_id").merge(c05, on=["utt_id", "mp3_q"]).merge(c04, on=["utt_id", "encodec_q"])
    else:
        merged = quads.merge(c07, on="utt_id").merge(c05, on="utt_id").merge(c04, on="utt_id")
    return merged.reset_index(drop=True), has_q


def interaction_family(frame, op_points, *, min_speakers=MIN_SPEAKERS, n_boot=N_BOOT_DRAWS, seed=BOOT_SEED,
                       score_col=SCORE_COL):
    """Speaker-paired family contrast when roots differ across views.

    Per speaker and class, mean wrong-decision rate in each of the four views; speakers present in all four views are
    resampled and class-conditional pooled means are recomputed per draw (draws with an empty class x view cell are
    discarded).  This is not an identical-root contrast; it only pairs views through shared speakers.
    """
    rows = frame[frame["condition"].isin(TANDEM_VIEWS)]
    thr = _by_partition(rows["dev_partition"], op_points, "threshold")
    err = error_indicators(rows["label"].to_numpy(), rows[score_col].to_numpy(), thr)
    view_idx = rows["condition"].map({v: i for i, v in enumerate(TANDEM_VIEWS)}).to_numpy()
    shared = set.intersection(*[set(rows.loc[rows["condition"] == v, "speaker_id"]) for v in TANDEM_VIEWS])
    names = np.array(sorted(shared))
    out = {"mode": "speaker_paired_family", "n_shared_speakers": int(len(names)), "min_speakers": int(min_speakers),
           "views": list(TANDEM_VIEWS), "identical_roots": False}
    if len(names) == 0:
        return {**out, "support_status": INSUFFICIENT_CELLS}
    keep = rows["speaker_id"].isin(shared).to_numpy()
    spk_idx = pd.Index(names).get_indexer(rows.loc[keep, "speaker_id"])
    y = rows.loc[keep, "label"].to_numpy()
    flat = (spk_idx * 4 + view_idx[keep]) * 2 + y
    size = len(names) * 8
    sums = np.bincount(flat, weights=err[keep].astype(float), minlength=size).reshape(len(names), 4, 2)
    cnts = np.bincount(flat, minlength=size).reshape(len(names), 4, 2).astype(float)
    shared_by_class = [int((cnts[:, :, k] > 0).all(axis=1).sum()) for k in (0, 1)]
    out["n_shared_speakers_bona_fide_all_views"], out["n_shared_speakers_spoof_all_views"] = shared_by_class

    def contrast(total_sum, total_cnt):
        means = total_sum / total_cnt  # (views, classes)
        per_class = means[3] - means[1] - means[2] + means[0]
        return per_class, W_BONA_FIDE * per_class[0] + W_SPOOF * per_class[1]

    tot_sum, tot_cnt = sums.sum(axis=0), cnts.sum(axis=0)
    if (tot_cnt == 0).any():
        return {**out, "support_status": INSUFFICIENT_CELLS, "reason": "an empty class x view cell"}
    per_class, point = contrast(tot_sum, tot_cnt)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, len(names), size=len(names)), minlength=len(names)).astype(float)
        draw_cnt = np.einsum("s,svk->vk", counts, cnts)
        if (draw_cnt == 0).any():
            continue
        draws.append(contrast(np.einsum("s,svk->vk", counts, sums), draw_cnt)[1])
    low = high = None
    if draws:
        low, high = map(float, np.percentile(draws, [2.5, 97.5]))
    out.update({
        "bona_fide_interaction": float(per_class[0]), "spoof_interaction": float(per_class[1]),
        "normalized_cost_contrast": float(point), "ci95_low": low, "ci95_high": high, "n_boot": int(n_boot),
        "n_valid_boot": len(draws), "n_discarded": int(n_boot) - len(draws),
        "ci_excludes_zero": bool(low is not None and (low > 0 or high < 0)),
        "mean_error_rate_by_view_class": {
            v: {CLASS_NAMES[k]: float(tot_sum[i, k] / tot_cnt[i, k]) for k in (0, 1)} for i, v in enumerate(TANDEM_VIEWS)},
    })
    ok = len(names) >= min_speakers and min(shared_by_class) >= min_speakers and len(draws) >= MIN_VALID_BOOT_DRAWS
    out["support_status"] = "OK" if ok else LOW_SUPPORT
    return out


def tandem_analysis(frame, op_points, *, min_speakers=MIN_SPEAKERS, n_boot=N_BOOT_DRAWS, seed=BOOT_SEED,
                    score_col=SCORE_COL):
    """Four-condition C07 interaction: exact same-root quads when available, else speaker-paired family level."""
    present = set(frame["condition"])
    missing = [v for v in TANDEM_VIEWS if v not in present]
    if missing:
        return {"mode": INSUFFICIENT_CELLS, "reason": f"missing views {missing}",
                "exact_root_quads": {"n_quad_roots": 0}, "speaker_paired_family": {"n_shared_speakers": 0}}
    quads, has_q = _quad_table(frame, score_col)
    exact = {"n_quad_roots": int(len(quads)), "quality_cells_used": bool(has_q)}
    if len(quads):
        thr = _by_partition(quads["dev_partition"], op_points, "threshold")
        exact["pooled"] = interaction_exact(quads, thr, min_speakers=min_speakers, n_boot=n_boot, seed=seed)
        if has_q:
            exact["cells"] = {}
            for (m, e), idx in quads.groupby(["mp3_q", "encodec_q"]).groups.items():
                sub = quads.loc[idx].reset_index(drop=True)
                exact["cells"][f"mp3_q{int(m)}:encodec_q{int(e)}"] = interaction_exact(
                    sub, _by_partition(sub["dev_partition"], op_points, "threshold"), min_speakers=min_speakers,
                    n_boot=n_boot, seed=seed, name=f"mp3_q{int(m)}:encodec_q{int(e)}")
    family = interaction_family(frame, op_points, min_speakers=min_speakers, n_boot=n_boot, seed=seed,
                                score_col=score_col)
    if len(quads):
        mode = "exact_root_quads"
    elif family["n_shared_speakers"] >= min_speakers:
        mode = "speaker_paired_family"
    else:
        mode = INSUFFICIENT_CELLS
    return {
        "mode": mode, "exact_root_quads": exact, "speaker_paired_family": family,
        "limiters": ["Interaction measures non-additivity on the chosen error scale, not a codec artifact mechanism.",
                     "Silence/length-matched checks need decoded duration and silence metadata not present in the score parquet."],
    }


# ----------------------------------------------------------------------------- rank-reversal probe
def _duration_quintiles(durations):
    values = durations.to_numpy(dtype=np.float64)
    if np.isnan(values).any() or np.unique(values).size < 2:
        return np.zeros(len(values), dtype=np.int64), False
    return np.digitize(values, np.quantile(values, [0.2, 0.4, 0.6, 0.8])), True


def match_pairs(pairs, *, seed=BOOT_SEED):
    """Greedy 1:1 bona fide/spoof matching without replacement within speaker (duration quintile, hashed tie-break)."""
    quintile, duration_ok = _duration_quintiles(pairs["duration_sec"]) if "duration_sec" in pairs else (
        np.zeros(len(pairs), dtype=np.int64), False)
    quint = pd.Series(quintile, index=pairs.index)
    matches = []
    for _, group in pairs.groupby("speaker_id", sort=True):
        bf = list(group.index[group["label"] == 0])
        sp = sorted(group.index[group["label"] == 1], key=lambda i: _stable_int(seed, pairs.at[i, "utt_id"]))
        for s_idx in sp:
            if not bf:
                break
            best = min(bf, key=lambda b: (abs(int(quint[b]) - int(quint[s_idx])),
                                          _stable_int(seed, pairs.at[s_idx, "utt_id"], pairs.at[b, "utt_id"])))
            bf.remove(best)
            matches.append((best, s_idx))
    return matches, duration_ok


def rank_reversal_probe(pairs, thr, iqr, *, min_speakers=MIN_SPEAKERS, n_boot=N_BOOT_DRAWS, seed=BOOT_SEED):
    """Reversal fraction among clean-correct bona fide/spoof pairs, uniform vs exp(-d) weighted."""
    matches, duration_ok = match_pairs(pairs, seed=seed)
    base = {"n_matched_pairs": len(matches), "duration_matching": "quintiles" if duration_ok else "unavailable_or_constant",
            "min_speakers": int(min_speakers)}
    if not matches:
        return {**base, "n_matched_speakers": 0, "support_status": LOW_SUPPORT, "evidence_level": "descriptive_only"}
    b_idx, s_idx = (np.array(v) for v in zip(*matches))
    cb, cs = pairs["s_clean"].to_numpy()[b_idx], pairs["s_clean"].to_numpy()[s_idx]
    kb, ks = pairs["s_coded"].to_numpy()[b_idx], pairs["s_coded"].to_numpy()[s_idx]
    thr_p, iqr_p = thr[b_idx], np.maximum(iqr[b_idx], 1e-12)
    spk = pairs["speaker_id"].to_numpy()[b_idx]
    correct = cs > cb
    reversed_ = correct & (ks <= kb)
    d = 0.5 * (np.abs(cb - thr_p) + np.abs(cs - thr_p)) / iqr_p
    w = np.exp(-d)
    n_spk = int(pd.unique(spk).size)
    names, inverse = np.unique(spk.astype(str), return_inverse=True)
    stats = [np.bincount(inverse, weights=v.astype(float), minlength=len(names))
             for v in (correct, reversed_, w * correct, w * reversed_)]

    def fractions(counts):
        den_u, den_w = counts @ stats[0], counts @ stats[2]
        if den_u == 0 or den_w == 0:
            return None
        return counts @ stats[1] / den_u, counts @ stats[3] / den_w

    point = fractions(np.ones(len(names)))
    result = {**base, "n_matched_speakers": n_spk, "n_clean_correct_pairs": int(correct.sum()),
              "n_reversed_pairs": int(reversed_.sum())}
    if point is None:
        return {**result, "support_status": LOW_SUPPORT, "evidence_level": "descriptive_only",
                "reason": "no clean-correct pair"}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        got = fractions(np.bincount(rng.integers(0, len(names), size=len(names)), minlength=len(names)).astype(float))
        if got is not None:
            draws.append(got)
    draws = np.asarray(draws)
    ci = (np.percentile(draws, [2.5, 97.5], axis=0) if len(draws) else np.full((2, 2), np.nan))
    result.update({
        "unweighted_reversal_fraction": float(point[0]), "weighted_reversal_fraction": float(point[1]),
        "weighted_minus_unweighted": float(point[1] - point[0]),
        "unweighted_ci95": [float(ci[0, 0]), float(ci[1, 0])], "weighted_ci95": [float(ci[0, 1]), float(ci[1, 1])],
        "n_boot": int(n_boot), "n_valid_boot": int(len(draws)), "mean_pair_weight": float(w.mean()),
    })
    supported = n_spk >= min_speakers and len(draws) >= MIN_VALID_BOOT_DRAWS
    result["support_status"] = "OK" if supported else LOW_SUPPORT
    result["evidence_level"] = "pre_registered" if supported and duration_ok else "descriptive_only"
    result["notes"] = ["Pairs are matched per coded cell; they are identical across codecs only when roots carry several views.",
                       "Out-of-fold predictive value for minDCF change is not evaluated here."]
    return result


# ----------------------------------------------------------------------------- controls driver
def _guarded(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ValueError as exc:
        return {"support_status": "INCONCLUSIVE_ERROR", "error": str(exc)}


def analyze_slice(frame, slice_frame, op_points, *, min_speakers, n_boot, seed, score_col=SCORE_COL):
    coded = sorted(set(slice_frame["condition"]) - {"clean"})
    result = {"n_rows": int(len(slice_frame)), "n_roots": int(slice_frame["utt_id"].nunique()),
              "n_speakers": int(slice_frame["speaker_id"].nunique()),
              "partitions": slice_frame["dev_partition"].value_counts().sort_index().to_dict(),
              "conditions": slice_frame["condition"].value_counts().sort_index().to_dict()}
    attribution, transport, probe = {}, {}, {}
    for cond in coded:
        pairs = build_pairs(slice_frame, cond, score_col)
        if pairs.empty:
            attribution[cond] = {"support_status": INSUFFICIENT_CELLS, "reason": "no root owns both clean and coded views"}
            continue
        thr = _by_partition(pairs["dev_partition"], op_points, "threshold")
        iqr = _by_partition(pairs["dev_partition"], op_points, "clean_iqr")
        for name, mask in _cell_filters(pairs, cond):
            attribution[name] = _guarded(attribution_cell, pairs[mask].reset_index(drop=True), thr[mask], name=name,
                                         min_speakers=min_speakers, n_boot=n_boot, seed=seed)
        transport[cond] = _guarded(transport_check, frame, pairs, op_points, cond, min_speakers=min_speakers,
                                   n_boot=n_boot, seed=seed, score_col=score_col)
        probe[cond] = _guarded(rank_reversal_probe, pairs, thr, iqr, min_speakers=min_speakers, n_boot=n_boot, seed=seed)
    result.update({
        "paired_attribution": attribution, "location_transport_check": transport,
        "tandem_interaction": _guarded(tandem_analysis, slice_frame, op_points, min_speakers=min_speakers,
                                       n_boot=n_boot, seed=seed, score_col=score_col),
        "rank_reversal_probe": probe,
    })
    return result


def run_controls(sources, *, dev_split_json="experiments/v15/dev_split.json", cal_folds_only=True,
                 min_speakers=MIN_SPEAKERS, n_boot=N_BOOT_DRAWS, seed=BOOT_SEED):
    """``sources``: mapping name -> scored utterance parquet path."""
    if not sources:
        raise ValueError("At least one scored parquet is required")
    split = load_dev_split(dev_split_json)
    output = {
        "mode": "controls", "n_boot": int(n_boot), "seed": int(seed), "min_speakers": int(min_speakers),
        "cal_folds_only": bool(cal_folds_only), "dev_split": {"path": split["path"], "sha256": split["sha256"]},
        "cost_weights": {"bona_fide_reject": W_BONA_FIDE, "spoof_accept": W_SPOOF, "p_spoof": DCF_P_SPOOF,
                         "c_miss": DCF_C_MISS, "c_fa": DCF_C_FA, "normalizer": _DCF_NORM},
        "threshold_rule": "score >= thr rejects the recording (higher is spoof); thresholds minimise Track 1 minDCF on "
                          "clean roots only and are cross-fitted: cal_k uses the other calibration folds, ckpt uses all of "
                          "them. No threshold is fitted on its own partition or on ckpt.",
        "headline_slice": "cal_0..cal_4 (cross-fitted)" if cal_folds_only else "all dev partitions",
        "sources": {},
    }
    for name, path in sources.items():
        frame = load_scored_frame(path, split, name=name)
        op_points = fit_operating_points(frame)
        cal_mask = frame["dev_partition"].str.startswith("cal_")
        headline = frame if not cal_folds_only else frame[cal_mask]
        entry = {
            "path": str(path), "sha256": sha256_file(_resolve(path)),
            "operating_points": op_points, "raw_llr_threshold": DCF_LLR_THRESHOLD,
            "headline": analyze_slice(frame, headline.reset_index(drop=True), op_points, min_speakers=min_speakers,
                                      n_boot=n_boot, seed=seed),
        }
        ckpt = frame[frame["dev_partition"] == "ckpt"]
        if cal_folds_only and len(ckpt):
            entry["ckpt"] = analyze_slice(frame, ckpt.reset_index(drop=True), op_points, min_speakers=min_speakers,
                                          n_boot=n_boot, seed=seed)
        output["sources"][name] = entry
    return output


# ----------------------------------------------------------------------------- pilot gate
def _load_json(path):
    return json.loads(_resolve(path).read_text())


def _field(record, key, where):
    if not isinstance(record, dict) or key not in record:
        raise ValueError(f"{where}: missing field {key!r}")
    return record[key]


def _by_epoch(history, label):
    if not isinstance(history, list) or not history:
        raise ValueError(f"{label}: exposure history must be a non-empty list")
    records = {}
    for record in history:
        epoch = int(_field(record, "epoch", label))
        if epoch in records:
            raise ValueError(f"{label}: duplicate epoch {epoch}")
        records[epoch] = record
    return records


def check_exposure_parity(control, treatment, *, tol=EXPOSURE_RATE_TOL, fir_start_epoch=FIR_START_EPOCH):
    """Matched-exposure checks on the two ``exposure_history.json`` lists (epochs are 1-indexed)."""
    arms = {"control": _by_epoch(control, "control exposure"), "treatment": _by_epoch(treatment, "treatment exposure")}
    io_errors = {}
    for arm, records in arms.items():
        total = 0
        for epoch, record in records.items():
            total += int(_field(record, "io_error_count", f"{arm} epoch {epoch}"))
            for cls in CLASS_NAMES:
                total += int(_field(_field(_field(record, "by_class", f"{arm} epoch {epoch}"), cls, f"{arm} epoch {epoch}"),
                                    "io_error_count", f"{arm} epoch {epoch} {cls}"))
        io_errors[arm] = total
    shared = sorted(set(arms["control"]) & set(arms["treatment"]))
    epochs_match = set(arms["control"]) == set(arms["treatment"])
    max_diff, parity_ok = {}, True
    for epoch in shared:
        for cls in CLASS_NAMES:
            for field in ("planned_cached_rate", "realized_gpu_aug_rate"):
                a = float(arms["control"][epoch]["by_class"][cls][field])
                b = float(arms["treatment"][epoch]["by_class"][cls][field])
                diff = abs(a - b)
                max_diff[f"{cls}.{field}"] = max(max_diff.get(f"{cls}.{field}", 0.0), diff)
                parity_ok &= bool(math.isfinite(diff) and diff <= tol)
    fir = {arm: {e: int(_field(r, "fir_triggered_steps", f"{arm} epoch {e}")) for e, r in records.items()}
           for arm, records in arms.items()}
    fir_parity = all(fir["control"][e] == fir["treatment"][e] for e in shared)
    post = [e for e in shared if e >= fir_start_epoch]
    fir_active = bool(post) and all(fir[arm][e] > 0 for arm in fir for e in post)
    return {
        "checks": {
            "io_error_free": all(v == 0 for v in io_errors.values()),
            "epochs_match_and_nonempty": bool(epochs_match and shared),
            "planned_and_gpu_aug_rate_parity": bool(parity_ok and shared),
            "fir_schedule_parity": bool(fir_parity and shared),
            "fir_epoch_reached_and_active": fir_active,
        },
        "io_error_count": io_errors, "rate_tolerance": tol, "max_abs_rate_diff": max_diff,
        "fir_start_epoch": fir_start_epoch,
        "fir_triggered_steps_by_epoch": fir,
        "fir_epoch3_vs_epoch4": {arm: {"epoch3": fir[arm].get(fir_start_epoch - 1), "epoch4": fir[arm].get(fir_start_epoch)}
                                 for arm in fir},
        "epochs": {arm: sorted(records) for arm, records in arms.items()},
    }


def check_training_history(history, label, expected_epochs):
    if not isinstance(history, list) or not history:
        raise ValueError(f"{label}: training history must be a non-empty list")
    losses = [float(_field(r, "loss", label)) for r in history]
    epochs = [int(_field(r, "epoch", label)) for r in history]
    wall = [bool(r.get("wall_limit_hit", False)) for r in history]
    return {
        "ok": bool(all(math.isfinite(v) for v in losses) and not any(wall) and sorted(epochs) == sorted(expected_epochs)),
        "epochs": epochs, "losses": losses, "wall_limit_hit": wall,
        "optimizer_steps": [r.get("optimizer_steps") for r in history],
    }


def _canonical_conditions(frame):
    lowered = frame["condition"].str.lower()
    held = lowered.isin(HELD_OUT_NEURAL)
    frame = frame.copy()
    frame.loc[held, "condition"] = lowered[held]
    frame["codec_id"] = np.where(frame["codec_id"].str.lower().isin(HELD_OUT_NEURAL),
                                 frame["codec_id"].str.lower(), frame["codec_id"])
    return frame


def align_arms(control, treatment, score_col=SCORE_COL):
    key = ["utt_id", "condition"]
    meta = ["speaker_id", "label", "attack_id", "dev_partition"]
    merged = control[[*key, *meta, score_col]].merge(
        treatment[[*key, *meta, score_col]], on=key, how="outer", suffixes=("_c", "_t"), indicator=True, validate="1:1")
    if (merged["_merge"] != "both").any():
        raise ValueError(f"Arms differ in (utt_id, condition) keys: {int((merged['_merge'] != 'both').sum())} unmatched rows")
    for col in meta:
        if not merged[f"{col}_c"].eq(merged[f"{col}_t"]).all():
            raise ValueError(f"Arms disagree on {col}")
    return len(merged)


def _condition_frames(frame):
    return {cond: rows.reset_index(drop=True) for cond, rows in frame.groupby("condition", sort=True)}


def _gate_on(control, treatment, *, n_boot, seed):
    return evaluate_pilot_gates(_condition_frames(control), _condition_frames(treatment), score_col=SCORE_COL,
                                n_boot=n_boot, seed=seed)


def _paired_cell(control, treatment, name, *, n_boot, seed):
    base = control[control["condition"] == name].reset_index(drop=True)
    cand = treatment[treatment["condition"] == name].reset_index(drop=True)
    return paired_min_dcf_bootstrap(base, cand, SCORE_COL, SCORE_COL, n_boot=n_boot, seed=seed)


def run_pilot_gate(*, control_utt_parquet, treatment_utt_parquet, control_exposure_json, treatment_exposure_json,
                   control_history_json=None, treatment_history_json=None,
                   dev_split_json="experiments/v15/dev_split.json", n_boot=N_BOOT_DRAWS, seed=BOOT_SEED):
    """Fail-closed pilot decision: any error, missing cell or failed guard yields ``NO_GO``."""
    errors, checks = [], {}
    report = {"mode": "pilot_gate", "n_boot": int(n_boot), "seed": int(seed),
              "pilot_codecs": list(PILOT_GATE_CODECS), "thresholds": {
                  "clean_delta_max": PILOT_CLEAN_DELTA_MAX, "rir_rel_max": PILOT_RIR_REL_MAX,
                  "min_valid_draws": MIN_VALID_BOOT_DRAWS, "exposure_rate_tol": EXPOSURE_RATE_TOL},
              "decision_scope": "overall dev panel drives the decision; ckpt/cal breakdowns are informational",
              "macro_rule": "macro over C04/C07/C08/C10 with shared paired speaker draws drives ci_high < 0; "
                            "per-codec results are reported separately and are informational"}

    def guard(label, fn):
        try:
            return fn()
        except Exception as exc:  # fail closed on every I/O, schema or numerical failure
            errors.append(f"{label}: {type(exc).__name__}: {exc}")
            return None

    # -- exposure / history -------------------------------------------------------------------------------
    exposures = {arm: guard(f"{arm} exposure_history", lambda p=path: _load_json(p))
                 for arm, path in (("control", control_exposure_json), ("treatment", treatment_exposure_json))}
    parity = None
    if all(v is not None for v in exposures.values()):
        parity = guard("exposure parity", lambda: check_exposure_parity(exposures["control"], exposures["treatment"]))
    if parity is not None:
        report["exposure_parity"] = parity
        checks.update({f"exposure.{k}": v for k, v in parity["checks"].items()})
    else:
        checks["exposure.io_error_free"] = False
    history = {}
    for arm, path in (("control", control_history_json), ("treatment", treatment_history_json)):
        if path is None:
            continue
        expected = parity["epochs"][arm] if parity is not None else []
        loaded = guard(f"{arm} training_history", lambda p=path: _load_json(p))
        history[arm] = None if loaded is None else guard(
            f"{arm} training_history", lambda h=loaded, a=arm, e=expected: check_training_history(h, a, e))
        checks[f"history.{arm}_ok"] = bool(history[arm] and history[arm]["ok"])
    report["training_history"] = history or "not_provided"

    # -- scores -------------------------------------------------------------------------------------------
    def load_arms():
        split = load_dev_split(dev_split_json)
        frames = [_canonical_conditions(load_scored_frame(p, split, name=n)) for n, p in
                  (("control", control_utt_parquet), ("treatment", treatment_utt_parquet))]
        report["n_aligned_rows"] = align_arms(*frames)
        report["dev_split"] = {"path": split["path"], "sha256": split["sha256"]}
        return frames

    arms = guard("score alignment", load_arms)
    gate = None
    if arms is not None:
        control, treatment = arms
        report["conditions"] = sorted(set(control["condition"]))
        gate = guard("evaluate_pilot_gates", lambda: _gate_on(control, treatment, n_boot=n_boot, seed=seed))
        report["partition_breakdown"] = {}
        for part, mask in (("ckpt", lambda f: f["dev_partition"] == "ckpt"),
                           ("cal", lambda f: f["dev_partition"].str.startswith("cal_"))):
            try:
                sub = _gate_on(control[mask(control)], treatment[mask(treatment)], n_boot=n_boot, seed=seed)
                report["partition_breakdown"][part] = sub
            except Exception as exc:
                report["partition_breakdown"][part] = {"status": "INCONCLUSIVE", "error": f"{type(exc).__name__}: {exc}"}
    if gate is not None:
        report["gate"] = gate
        held = [c for c in HELD_OUT_NEURAL if c in set(control["condition"])]
        rir = [c for c in ("C11_proxy", *sorted(c for c in set(control["condition"]) if "rir" in c.lower()))
               if c in set(control["condition"])]
        rir = list(dict.fromkeys(rir))
        per_cond = {}
        for name in dict.fromkeys((*PILOT_GATE_CODECS, "clean", *rir, *held)):
            per_cond[name] = guard(f"paired CI {name}", lambda n=name: _paired_cell(control, treatment, n, n_boot=n_boot, seed=seed))
        report["per_condition_paired"] = per_cond
        rir_detail = {}
        for name in rir:
            a = control[control["condition"] == name]
            b = treatment[treatment["condition"] == name]
            c_dcf, t_dcf = _min_dcf_value(a["label"], a[SCORE_COL]), _min_dcf_value(b["label"], b[SCORE_COL])
            rir_detail[name] = {"control_min_dcf": c_dcf, "treat_min_dcf": t_dcf,
                                "pass": bool(t_dcf <= PILOT_RIR_REL_MAX * c_dcf)}
        report["rir_checks"] = rir_detail
        report["held_out_per_codec_delta"] = {
            name: gate["conditions"][name]["treat_min_dcf"] - gate["conditions"][name]["control_min_dcf"] for name in held}
        checks.update({
            "required_held_out_cells_present": set(held) == set(HELD_OUT_NEURAL),
            "macro_ci_high_below_zero": bool(gate["macro_ci95_high"] < 0),
            "valid_draws_ok": bool(gate["n_valid_draws"] >= MIN_VALID_BOOT_DRAWS),
            "clean_guard": bool(gate["clean_delta"] <= PILOT_CLEAN_DELTA_MAX and gate["clean_pass"]),
            "rir_guard": bool("C11_proxy" in rir_detail and all(v["pass"] for v in rir_detail.values()) and gate["rir_pass"]),
            "held_out_macro_non_regression": bool(gate["held_out_pass"] is True),
        })
    else:
        checks["gate_computed"] = False
    report["checks"] = checks
    report["errors"] = errors
    report["decision"] = "GO" if not errors and checks and all(v is True for v in checks.values()) else "NO_GO"
    report["failed_checks"] = sorted(k for k, v in checks.items() if v is not True)
    return report


# ----------------------------------------------------------------------------- CLI
def _parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("controls", "pilot_gate"), required=True)
    parser.add_argument("--dev-split-json", default="experiments/v15/dev_split.json")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--n-boot", type=int, default=N_BOOT_DRAWS)
    parser.add_argument("--seed", type=int, default=BOOT_SEED)
    controls = parser.add_argument_group("controls mode")
    controls.add_argument("--scores-parquet", help="Fused scored utterance parquet (e.g. fused_utt.parquet)")
    controls.add_argument("--member-parquet", action="append", default=[], metavar="NAME=PATH",
                          help="Additional per-member scored parquet (repeatable)")
    controls.add_argument("--cal-folds-only", action=argparse.BooleanOptionalAction, default=True,
                          help="Headline slice is cal_0..cal_4 with cross-fitted thresholds and ckpt is reported separately "
                               "(default); --no-cal-folds-only pools ckpt into the headline. Thresholds are never fitted on ckpt.")
    controls.add_argument("--min-speakers", type=int, default=MIN_SPEAKERS)
    pilot = parser.add_argument_group("pilot_gate mode")
    pilot.add_argument("--control-utt-parquet")
    pilot.add_argument("--treatment-utt-parquet")
    pilot.add_argument("--control-exposure-json")
    pilot.add_argument("--treatment-exposure-json")
    pilot.add_argument("--control-history-json")
    pilot.add_argument("--treatment-history-json")
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.n_boot < 1 or args.min_speakers < 1:
        parser.error("--n-boot and --min-speakers must be positive")
    if args.mode == "controls":
        sources = {}
        if args.scores_parquet:
            sources["fused"] = args.scores_parquet
        for spec in args.member_parquet:
            name, sep, path = spec.partition("=")
            if not sep or not name or not path or name in sources:
                parser.error(f"--member-parquet expects a unique NAME=PATH, got {spec!r}")
            sources[name] = path
        if not sources:
            parser.error("controls mode needs --scores-parquet and/or --member-parquet NAME=PATH")
        payload = run_controls(sources, dev_split_json=args.dev_split_json, cal_folds_only=args.cal_folds_only,
                               min_speakers=args.min_speakers, n_boot=args.n_boot, seed=args.seed)
        write_json(args.out_json, payload)
        return 0
    required = ("control_utt_parquet", "treatment_utt_parquet", "control_exposure_json", "treatment_exposure_json")
    absent = [f"--{name.replace('_', '-')}" for name in required if not getattr(args, name)]
    if absent:
        parser.error(f"pilot_gate mode requires {', '.join(absent)}")
    payload = run_pilot_gate(
        control_utt_parquet=args.control_utt_parquet, treatment_utt_parquet=args.treatment_utt_parquet,
        control_exposure_json=args.control_exposure_json, treatment_exposure_json=args.treatment_exposure_json,
        control_history_json=args.control_history_json, treatment_history_json=args.treatment_history_json,
        dev_split_json=args.dev_split_json, n_boot=args.n_boot, seed=args.seed)
    write_json(args.out_json, payload)
    print(f"decision={payload['decision']} failed_checks={payload['failed_checks']} errors={len(payload['errors'])}")
    return 2 if payload["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
