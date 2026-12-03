"""Strict paired score comparisons and the preregistered V15 gates."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.v14.calibrate_ensemble import blend_model_scores
from src.v14.metrics import eer, min_dcf, paired_speaker_bootstrap

from .config import (
    BOOT_SEED, DCF_C_FA, DCF_C_MISS, DCF_LLR_THRESHOLD, DCF_P_SPOOF, EVAL_FAMILIES,
    EVAL_SUBGROUP_REL_MAX, MIN_VALID_BOOT_DRAWS, N_BOOT_DRAWS, OPERATIONAL_MIL_ALPHA,
    PILOT_CLEAN_DELTA_MAX, PILOT_GATE_CODECS, PILOT_RIR_REL_MAX, REQUIRED_EVAL_CODECS,
    REQUIRED_EVAL_FAMILIES,
)


def compute_blended_score(logit, mil_logit, arch_or_alpha):
    alpha = OPERATIONAL_MIL_ALPHA[arch_or_alpha] if isinstance(arch_or_alpha, str) else arch_or_alpha
    return blend_model_scores(logit, mil_logit, alpha)


def _utterance_ids(frame):
    if "utt_id" not in frame:
        return frame
    if "utterance_id" in frame:
        if not frame["utt_id"].eq(frame["utterance_id"]).fillna(False).all():
            raise ValueError("utt_id and utterance_id disagree")
        return frame.drop(columns="utt_id")
    return frame.rename(columns={"utt_id": "utterance_id"})


def _strict_frame(frame, score_col, keys):
    missing = set((*keys, score_col)) - set(frame.columns)
    if frame.empty or missing or not frame.columns.is_unique:
        raise ValueError(f"Expected non-empty scores with unique columns, missing={sorted(missing)}")
    if score_col in keys:
        raise ValueError("Score column cannot also be a pairing key")
    result = frame.copy()
    if result[list(keys)].isna().any().any():
        raise ValueError("Pairing keys must be non-null")
    if result["utterance_id"].eq("").any() or not result["utterance_id"].is_unique:
        raise ValueError("Expected non-empty unique utterance IDs")
    if "speaker_id" in keys:
        invalid = result["speaker_id"].astype(str).str.strip().str.casefold().isin(["", "unknown"])
        if invalid.any():
            raise ValueError("Expected known speaker IDs")
    labels = pd.to_numeric(result["label"], errors="raise")
    if not labels.isin([0, 1]).all():
        raise ValueError("Labels must be binary: 0 (bona fide) or 1 (spoof)")
    result["label"] = labels.astype(np.int64)
    scores = pd.to_numeric(result[score_col], errors="raise")
    if np.iscomplexobj(scores.to_numpy()) or not np.isfinite(scores.to_numpy(dtype=np.float64)).all():
        raise ValueError("Scores must be finite real numbers")
    result[score_col] = scores.astype(np.float64)
    return result


def prepare_paired_frames(df_a, df_b, score_col_a, score_col_b, *, require_codec=True):
    """Return validated copies, with the candidate ordered by baseline utterance ID."""
    keys = ["utterance_id", "speaker_id", "label", "attack_id"]
    if require_codec:
        keys.append("codec_id")
    a = _strict_frame(_utterance_ids(df_a), score_col_a, keys).set_index("utterance_id", drop=False)
    b = _strict_frame(_utterance_ids(df_b), score_col_b, keys).set_index("utterance_id", drop=False)
    if len(a) != len(b) or not a.index.isin(b.index).all():
        raise ValueError("Expected exact 1:1 utterance ID sets")
    b = b.loc[a.index]
    if require_codec:
        for frame in (a, b):
            frame["codec_id"] = frame["codec_id"].replace({"": "uncompressed", "-": "uncompressed"})
    for key in keys:
        if not a[key].eq(b[key]).all():
            raise ValueError(f"Paired metadata mismatch on {key}")
    return a.reset_index(drop=True), b.reset_index(drop=True)


def _validate_bootstrap(n_boot, min_valid_draws):
    if not 1 <= min_valid_draws <= n_boot:
        raise ValueError("Require 1 <= min_valid_draws <= n_boot")


def _require_both(y, condition):
    if not ((y == 0).any() and (y == 1).any()):
        raise ValueError(f"{condition} must contain both bona fide and spoof")


def _min_cost(y, scores):
    return min_dcf(y, scores)[0]


def paired_min_dcf_bootstrap(
    df_base, df_cand, score_col_base, score_col_cand, *, metric_fn=None,
    n_boot=N_BOOT_DRAWS, seed=BOOT_SEED, min_valid_draws=MIN_VALID_BOOT_DRAWS,
):
    _validate_bootstrap(n_boot, min_valid_draws)
    a, b = prepare_paired_frames(df_base, df_cand, score_col_base, score_col_cand)
    _require_both(a["label"].to_numpy(), "Paired panel")
    # V14 merges by score column name. Use an isolated column name on both sides.
    base = a[["utterance_id", "speaker_id", "label"]].assign(score=a[score_col_base])
    cand = b[["utterance_id"]].assign(score=b[score_col_cand])
    try:
        result = paired_speaker_bootstrap(
            base, cand, "score", "score", metric_fn or _min_cost, n_boot=n_boot, seed=seed,
        )
    except IndexError as exc:
        # V14's percentile calculation raises when all draws were discarded.
        raise ValueError("Paired bootstrap had no valid draws") from exc
    valid = result["n_valid_boot"]
    if valid < min_valid_draws:
        raise ValueError(f"Only {valid}/{n_boot} valid paired draws, require {min_valid_draws}")
    return {
        "point_base": result["point_a"],
        "point_cand": result["point_b"],
        "point_delta_cand_minus_base": result["point_delta_b_minus_a"],
        "delta_ci95_low": result["delta_ci95_low"],
        "delta_ci95_high": result["delta_ci95_high"],
        "p_cand_better": result["p_b_better"],
        "n_boot": n_boot, "n_valid_boot": valid, "n_discarded": n_boot - valid,
        "n_utterances": len(a), "n_speakers": a["speaker_id"].nunique(),
    }


def _cell(a, b, score_col_a, score_col_b):
    return (
        a["label"].to_numpy(), a[score_col_a].to_numpy(), b[score_col_b].to_numpy(),
        a["speaker_id"].to_numpy(),
    )


def _speaker_rows(first, speakers):
    codes = pd.Index(speakers).get_indexer(first)
    order = np.argsort(codes, kind="stable")
    boundaries = np.cumsum(np.bincount(codes, minlength=len(speakers)))[:-1]
    return np.split(order, boundaries)


def _joint_cost_draws(cells, speakers, n_boot, seed, min_valid_draws):
    """Reoptimize each arm in every cell on each common cluster resample."""
    _validate_bootstrap(n_boot, min_valid_draws)
    pools = []
    for name, (y, a, b, spk) in cells.items():
        _require_both(y, name)
        pools.append((y, a, b, _speaker_rows(spk, speakers)))
    valid = []
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        draw = rng.integers(0, len(speakers), size=len(speakers))
        indices = [np.concatenate([rows[i] for i in draw]) for _, _, _, rows in pools]
        draw_labels = [y[idx] for (y, _, _, _), idx in zip(pools, indices)]
        if any(not y.any() or y.all() for y in draw_labels):
            continue
        valid.append([
            (_min_cost(y, a[idx]), _min_cost(y, b[idx]))
            for y, idx, (_, a, b, _) in zip(draw_labels, indices, pools)
        ])
    if len(valid) < min_valid_draws:
        raise ValueError(f"Only {len(valid)}/{n_boot} joint-valid draws, require {min_valid_draws}")
    return np.asarray(valid)


def simultaneous_subgroup_bounds(
    df_base, df_cand, score_col_base, score_col_cand, *, family_map=EVAL_FAMILIES,
    required_families=REQUIRED_EVAL_FAMILIES, required_codecs=REQUIRED_EVAL_CODECS,
    rel_margin=EVAL_SUBGROUP_REL_MAX, n_boot=N_BOOT_DRAWS, seed=BOOT_SEED,
    min_valid_draws=MIN_VALID_BOOT_DRAWS,
):
    if not np.isfinite(rel_margin) or rel_margin <= 0:
        raise ValueError("Relative margin must be positive and finite")
    a, b = prepare_paired_frames(df_base, df_cand, score_col_base, score_col_cand)
    y = a["label"].to_numpy()
    families = a["attack_id"].map(family_map)
    masks = {
        **{f"family:{f}": (y == 0) | ((y == 1) & families.eq(f).to_numpy()) for f in required_families},
        **{f"codec:{c}": a["codec_id"].eq(c).to_numpy() for c in required_codecs},
    }
    if not masks:
        raise ValueError("At least one subgroup is required")
    cells, groups = {}, {}
    for name, keep in masks.items():
        cell = _cell(a.loc[keep], b.loc[keep], score_col_base, score_col_cand)
        labels, sa, sb, spk = cell
        _require_both(labels, name)
        cells[name] = cell
        base, cand = _min_cost(labels, sa), _min_cost(labels, sb)
        groups[name] = {
            "base_min_dcf": base, "cand_min_dcf": cand,
            "rel_ratio": cand / base if base else (1.0 if cand == 0 else float("inf")),
            "point_pass": cand <= rel_margin * base, "D_obs": cand - rel_margin * base,
            "n_real": int((labels == 0).sum()), "n_spoof": int((labels == 1).sum()),
            "n_speakers": len(pd.unique(spk)),
        }
    costs = _joint_cost_draws(cells, np.unique(a["speaker_id"]), n_boot, seed, min_valid_draws)
    contrasts = costs[:, :, 1] - rel_margin * costs[:, :, 0]
    observed = np.array([g["D_obs"] for g in groups.values()])
    q95 = float(np.percentile(np.max(observed - contrasts, axis=1), 95))
    for group in groups.values():
        group["sim_ub95"] = group["D_obs"] + q95
    return {
        "all_point_pass": all(g["point_pass"] for g in groups.values()),
        "all_sim_ub_below_zero": all(g["sim_ub95"] < 0 for g in groups.values()),
        "n_joint_valid": len(costs), "n_discarded": n_boot - len(costs), "n_boot": n_boot,
        "q95_sup_offset": q95, "rel_margin": rel_margin, "groups": groups,
    }


def fixed_first_window_min_dcf(win_df, *, score_col="logit", mil_alpha=0.0):
    windows = _utterance_ids(win_df)
    frame = _strict_frame(
        windows.loc[windows["win"].eq(0)], score_col, ["utterance_id", "label"],
    )
    if not windows["utterance_id"].isin(frame["utterance_id"]).all():
        raise ValueError("Every utterance must have a first window")
    scores = frame[score_col]
    if mil_alpha:
        scores = compute_blended_score(scores, frame["mil_logit"], mil_alpha)
    dcf, dcf_thr = min_dcf(frame["label"], scores)
    error, eer_thr = eer(frame["label"], scores)
    return {
        "min_dcf": dcf, "min_dcf_threshold": dcf_thr, "eer": error, "eer_threshold": eer_thr,
        "n_utterances": len(frame),
    }


def dev_checkpoint_rank_score(
    clean_per_attack: dict[str, dict], condition_min_dcfs: dict[str, float],
) -> dict[str, float]:
    attacks = [v["min_dcf"] for v in clean_per_attack.values()]
    conditions = list(condition_min_dcfs.values())
    if not attacks or not conditions or not np.isfinite(attacks + conditions).all():
        raise ValueError("Checkpoint ranking requires non-empty finite attack and condition metrics")
    attack_macro, condition_macro = float(np.mean(attacks)), float(np.mean(conditions))
    return {
        "equal_attack_macro": attack_macro, "equal_condition_macro": condition_macro,
        "rank_score": 0.5 * attack_macro + 0.5 * condition_macro,
    }


def evaluate_pilot_gates(
    control_by_cond, treat_by_cond, *, score_col="blended", pilot_codecs=PILOT_GATE_CODECS,
    min_spk_per_class=30, n_boot=N_BOOT_DRAWS, seed=BOOT_SEED, min_valid_draws=MIN_VALID_BOOT_DRAWS,
):
    if not pilot_codecs or len(set(pilot_codecs)) != len(pilot_codecs) or min_spk_per_class < 1:
        raise ValueError("Require unique pilot codecs and positive speaker support")
    available = control_by_cond.keys() | treat_by_cond.keys()
    rir = "rir_musan_bt" if "rir_musan_bt" in available else "C11_proxy"
    held = [name for name in ("dac", "mimi") if name in available]
    cells, results = {}, {}
    for name in dict.fromkeys((*pilot_codecs, "clean", rir, *held)):
        if name not in control_by_cond or name not in treat_by_cond:
            raise ValueError(f"Missing paired pilot condition {name}")
        a, b = prepare_paired_frames(control_by_cond[name], treat_by_cond[name], score_col, score_col)
        y, sa, sb, spk = cells[name] = _cell(a, b, score_col, score_col)
        _require_both(y, name)
        n_real, n_spoof = (len(pd.unique(spk[y == k])) for k in (0, 1))
        if name in pilot_codecs and min(n_real, n_spoof) < min_spk_per_class:
            raise ValueError(f"{name} requires {min_spk_per_class} speakers per class: got {n_real}/{n_spoof}")
        results[name] = {
            "control_min_dcf": _min_cost(y, sa), "treat_min_dcf": _min_cost(y, sb),
            "n_real_speakers": n_real, "n_spoof_speakers": n_spoof,
        }

    pilot = {name: cells[name] for name in pilot_codecs}
    speakers = np.unique(np.concatenate([cell[3] for cell in pilot.values()]))
    draws = _joint_cost_draws(pilot, speakers, n_boot, seed, min_valid_draws)
    deltas = (draws[:, :, 1] - draws[:, :, 0]).mean(axis=1)
    ci_low, ci_high = map(float, np.percentile(deltas, [2.5, 97.5]))
    clean_delta = results["clean"]["treat_min_dcf"] - results["clean"]["control_min_dcf"]
    clean_pass = clean_delta <= PILOT_CLEAN_DELTA_MAX
    rir_pass = results[rir]["treat_min_dcf"] <= PILOT_RIR_REL_MAX * results[rir]["control_min_dcf"]

    def macro(names, key):
        return float(np.mean([results[name][key] for name in names]))

    held_control = macro(held, "control_min_dcf") if held else None
    held_treat = macro(held, "treat_min_dcf") if held else None
    held_pass = held_treat <= held_control if held else None
    macro_control = macro(pilot_codecs, "control_min_dcf")
    macro_treat = macro(pilot_codecs, "treat_min_dcf")
    return {
        "gate_pass": clean_pass and rir_pass and held_pass is not False and ci_high < 0,
        "macro_pass": ci_high < 0, "macro_ci95_low": ci_low, "macro_ci95_high": ci_high,
        "macro_control_min_dcf": macro_control, "macro_treat_min_dcf": macro_treat,
        "macro_delta_treat_minus_control": macro_treat - macro_control,
        "clean_delta": clean_delta, "clean_pass": clean_pass, "rir_condition": rir, "rir_pass": rir_pass,
        "held_out_conditions": held, "held_out_pass": held_pass,
        "held_out_control_macro_min_dcf": held_control, "held_out_treat_macro_min_dcf": held_treat,
        "n_boot": n_boot, "n_valid_draws": len(draws), "n_discarded": n_boot - len(draws),
        "conditions": results,
    }


def tandem_interaction_analysis(
    clean_df, mp3_df, encodec_df, tandem_df, *, fit_speakers=None, score_col="score",
    thr=None, n_boot=N_BOOT_DRAWS, seed=BOOT_SEED,
):
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    frames = (clean_df, mp3_df, encodec_df, tandem_df)
    keys = ["utterance_id", "speaker_id", "label"]
    if all("attack_id" in frame for frame in frames):
        keys.append("attack_id")
    aligned = []
    for frame in frames:
        root_col = next((c for c in ("root_id", "root_utt_id", "root") if c in frame), None)
        if root_col is not None:
            frame = frame.drop(columns=["utt_id", "utterance_id"], errors="ignore").rename(
                columns={root_col: "utterance_id"},
            )
        cur = _strict_frame(_utterance_ids(frame), score_col, keys).set_index("utterance_id", drop=False)
        if aligned:
            clean = aligned[0]
            if len(cur) != len(clean) or not clean.index.isin(cur.index).all():
                raise ValueError("Tandem conditions must have exactly the same root IDs")
            cur = cur.loc[clean.index]
            for key in keys:
                if not clean[key].eq(cur[key]).all():
                    raise ValueError(f"Tandem metadata mismatch on {key}")
        aligned.append(cur)

    clean = aligned[0]
    fit = None
    if fit_speakers is not None:
        fit = clean["speaker_id"].isin(fit_speakers)
        _require_both(clean.loc[fit, "label"].to_numpy(), "Clean threshold fit")
        cutoff = min_dcf(clean.loc[fit, "label"], clean.loc[fit, score_col])[1]
        aligned = [frame.loc[~fit] for frame in aligned]
    else:
        cutoff = DCF_LLR_THRESHOLD if thr is None else float(thr)
    if np.isnan(cutoff):
        raise ValueError("Threshold cannot be NaN")

    y = aligned[0]["label"].to_numpy()
    _require_both(y, "Tandem evaluation")
    spk = aligned[0]["speaker_id"].to_numpy()
    scores = [frame[score_col].to_numpy() for frame in aligned]
    clean_err, mp3_err, encodec_err, tandem_err = [
        ((s >= cutoff) != y).astype(np.int8) for s in scores
    ]
    interaction = tandem_err - mp3_err - encodec_err + clean_err
    weights = np.array([DCF_C_MISS * (1 - DCF_P_SPOOF), DCF_C_FA * DCF_P_SPOOF])
    weights /= weights.min()

    def effects(idx):
        labels = y[idx]
        values = interaction[idx]
        return np.asarray([values[labels == k].mean() for k in (0, 1)])

    observed = effects(np.arange(len(y)))
    speakers = np.unique(spk)
    rows = _speaker_rows(spk, speakers)
    rng = np.random.default_rng(seed)
    replicates = []
    for _ in range(n_boot):
        draw = rng.integers(0, len(rows), size=len(rows))
        idx = np.concatenate([rows[i] for i in draw])
        if y[idx].any() and not y[idx].all():
            replicates.append(effects(idx))
    if not replicates:
        raise ValueError("Tandem bootstrap had no valid draws")
    by_class = np.asarray(replicates)
    ci_lo, ci_hi = map(float, np.percentile(by_class @ weights, [2.5, 97.5]))
    return {
        "threshold": cutoff, "n_fit_speakers": 0 if fit is None else clean.loc[fit, "speaker_id"].nunique(),
        "n_utterances": len(y), "n_speakers": len(speakers), "n_boot": n_boot,
        "n_valid_boot": len(replicates), "n_discarded": n_boot - len(replicates),
        "bonafide_interaction": float(observed[0]), "spoof_interaction": float(observed[1]),
        "normalized_cost_contrast": float(observed @ weights),
        "cost_ci95_low": ci_lo, "cost_ci95_high": ci_hi,
        "class_ci95": {
            k: np.percentile(by_class[:, i], [2.5, 97.5]).tolist()
            for i, k in enumerate(("bonafide", "spoof"))
        },
        "conditions": {
            name: {"min_dcf": _min_cost(y, s), "eer": eer(y, s)[0], "roc_auc": float(roc_auc_score(y, s))}
            for name, s in zip(("clean", "mp3", "encodec", "tandem"), scores)
        },
    }
