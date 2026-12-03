"""V15 Step 6: statistical release comparator (Section 8 acceptance) for one frozen confirmation panel.

Inputs are two utterance parquets in the Stage 5 schema (``utt_id, speaker_id, label, attack_id, codec_id`` and
``ensemble_llr``): the V14 baseline (the archived Stage 5 file on the 18k) and the V15 candidate from
``eval_confirm``. The verdict is PASS only when

* the paired speaker bootstrap of ``minDCF(V15) - minDCF(V14)`` has its two-sided 95% upper end below zero with
  at least 950 valid draws of 1,000 (seed 1337),
* pooled ``EER(V15) <= EER(V14)``,
* on ``eval_18k`` and ``f1`` every required family and codec group passes ``minDCF(V15,g) <= 1.10 minDCF(V14,g)``
  at the point estimate (a missing or one-class group blocks acceptance), and
* on ``eval_18k`` the baseline parquet replays the archived Stage 5 report exactly.

Simultaneous upper bounds, the optional external non-inferiority margin, per-attack results, actDCF, Cllr,
FPR at 1% FNR, classwise costs and first-window metrics are reported but never flip the verdict.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.v14.metrics import act_dcf, cllr, cllr_min, eer, fpr_at_fnr, min_dcf, per_attack

from .calibrate_v15 import _sanitize
from .config import (
    BOOT_SEED, DCF_C_FA, DCF_C_MISS, DCF_LLR_THRESHOLD, DCF_P_SPOOF, EVAL_FAMILIES, EVAL_SUBGROUP_REL_MAX,
    MIN_VALID_BOOT_DRAWS, N_BOOT_DRAWS, REQUIRED_EVAL_CODECS, REQUIRED_EVAL_FAMILIES, V14_CALIBRATOR_SHA256,
)
from .metrics_v15 import paired_min_dcf_bootstrap, prepare_paired_frames, simultaneous_subgroup_bounds
from .train import sha256_file, write_json

PANELS = ("eval_18k", "f1", "external_itw")
SCORE_COLUMNS = ("ensemble_llr", "llr")
KEYS = ["utt_id", "speaker_id", "label", "attack_id", "codec_id"]


def _score_column(frame, explicit=None):
    if explicit:
        if explicit not in frame:
            raise ValueError(f"Score column {explicit!r} is missing")
        return explicit
    column = next((c for c in SCORE_COLUMNS if c in frame), None)
    if column is None:
        raise ValueError(f"No score column among {SCORE_COLUMNS}")
    return column


def min_valid_draws(n_boot):
    return MIN_VALID_BOOT_DRAWS if n_boot == N_BOOT_DRAWS else int(math.ceil(0.95 * n_boot))


def _load(path, explicit_score=None):
    frame = pd.read_parquet(path)
    if "utterance_id" in frame and "utt_id" not in frame:
        frame = frame.rename(columns={"utterance_id": "utt_id"})
    missing = set(KEYS) - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing pairing keys {sorted(missing)}")
    frame = frame.copy()
    for key in ("utt_id", "speaker_id", "attack_id", "codec_id"):
        frame[key] = frame[key].fillna("").astype(str)
    return frame, _score_column(frame, explicit_score)


def classwise_costs(y, s, thr):
    norm = min(DCF_C_MISS * (1 - DCF_P_SPOOF), DCF_C_FA * DCF_P_SPOOF)
    reject_bona = float(np.mean(s[y == 0] >= thr))
    accept_spoof = float(np.mean(s[y == 1] < thr))
    return {"threshold": float(thr), "bona_rejection_rate": reject_bona, "spoof_acceptance_rate": accept_spoof,
            "bona_cost": DCF_C_MISS * (1 - DCF_P_SPOOF) * reject_bona / norm,
            "spoof_cost": DCF_C_FA * DCF_P_SPOOF * accept_spoof / norm}


def pooled_metrics(y, s, thr) -> dict:
    dcf, dcf_thr = min_dcf(y, s)
    return {
        "eer": float(eer(y, s)[0]), "min_dcf": float(dcf), "min_dcf_threshold": float(dcf_thr),
        "act_dcf_frozen_threshold": float(act_dcf(y, s, thr=thr)), "frozen_threshold": float(thr),
        "act_dcf_bayes_llr": float(act_dcf(y, s, thr=DCF_LLR_THRESHOLD)), "cllr": float(cllr(y, s)),
        "cllr_min": float(cllr_min(y, s)), "fpr_at_1fnr": float(fpr_at_fnr(y, s, 0.01)),
        "classwise_costs": classwise_costs(y, s, thr),
    }


def first_window(frame, thr):
    if "first_window_llr" not in frame:
        return {"status": "unavailable", "note": "parquet has no first_window_llr (archived Stage 5 scores)"}
    y = frame["label"].to_numpy(dtype=np.int64)
    s = frame["first_window_llr"].to_numpy(dtype=np.float64)
    if not np.isfinite(s).all():
        raise ValueError("Non-finite first-window scores")
    return {"status": "ok", "min_dcf": float(min_dcf(y, s)[0]), "eer": float(eer(y, s)[0]),
            "accuracy_at_frozen_threshold": float(np.mean((s >= thr) == y)),
            "act_dcf_frozen_threshold": float(act_dcf(y, s, thr=thr))}


def stage5_replay(baseline, score_col, report_path) -> dict:
    """The baseline parquet must reproduce the archived Stage 5 V14 ensemble metrics exactly."""
    report = json.loads(Path(report_path).read_text())
    archived = report["v14_ensemble"]
    y = baseline["label"].to_numpy(dtype=np.int64)
    s = baseline[score_col].to_numpy(dtype=np.float64)
    recomputed = {"eer": eer(y, s)[0], "min_dcf": min_dcf(y, s)[0], "act_dcf_llr": act_dcf(y, s), "cllr": cllr(y, s)}
    checks = {k: {"archived": float(archived[k]), "recomputed": float(v),
                  "match": math.isclose(float(archived[k]), float(v), rel_tol=1e-9, abs_tol=1e-12)}
              for k, v in recomputed.items()}
    checks["n_utterances"] = {"archived": int(report["n_utterances"]), "recomputed": int(len(baseline)),
                              "match": int(report["n_utterances"]) == len(baseline)}
    cal_sha = report.get("calibrator_sha256")
    checks["calibrator_sha256"] = {"archived": cal_sha, "expected": V14_CALIBRATOR_SHA256, "match": cal_sha == V14_CALIBRATOR_SHA256}
    return {"report": str(report_path), "report_sha256": sha256_file(report_path),
            "pass": all(c["match"] for c in checks.values()), "checks": checks,
            "baseline_threshold": float((report.get("calibrator") or {}).get("optimal_threshold", DCF_LLR_THRESHOLD))}


def _attack_diagnostics(a, b, col_a, col_b):
    y = a["label"].to_numpy(dtype=np.int64)
    base = per_attack(y, a[col_a].to_numpy(), a["attack_id"].to_numpy())
    cand = per_attack(y, b[col_b].to_numpy(), b["attack_id"].to_numpy())
    out = {}
    for attack in sorted(base):
        bv, cv = base[attack]["min_dcf"], cand[attack]["min_dcf"]
        out[attack] = {"family": EVAL_FAMILIES.get(attack), "base_min_dcf": bv, "cand_min_dcf": cv,
                       "rel_ratio": cv / bv if bv else (1.0 if cv == 0 else float("inf")),
                       "point_within_1_10": bool(cv <= EVAL_SUBGROUP_REL_MAX * bv), "n_spoof": base[attack]["n"]}
    return out


def compare(panel, baseline, candidate, base_col, cand_col, *, base_thr, cand_thr, n_boot=N_BOOT_DRAWS,
            seed=BOOT_SEED, margin=None, replay=None) -> dict:
    a, b = prepare_paired_frames(baseline, candidate, base_col, cand_col)  # exact 1:1 join before any bootstrap
    y = a["label"].to_numpy(dtype=np.int64)
    sa, sb = a[base_col].to_numpy(dtype=np.float64), b[cand_col].to_numpy(dtype=np.float64)
    needed = min_valid_draws(n_boot)
    result = {
        "panel": panel, "n_utterances": int(len(a)), "n_bona_fide": int((y == 0).sum()), "n_spoof": int((y == 1).sum()),
        "n_speakers": int(a["speaker_id"].nunique()),
        "n_bona_speakers": int(a.loc[y == 0, "speaker_id"].nunique()), "n_spoof_speakers": int(a.loc[y == 1, "speaker_id"].nunique()),
        "join": {"keys": KEYS, "status": "exact_1to1"}, "n_boot": n_boot, "seed": seed, "min_valid_draws": needed,
        "baseline": {**pooled_metrics(y, sa, base_thr), "first_window": first_window(baseline.set_index("utt_id").loc[a["utterance_id"]].reset_index(), base_thr)},
        "candidate": {**pooled_metrics(y, sb, cand_thr), "first_window": first_window(candidate.set_index("utt_id").loc[a["utterance_id"]].reset_index(), cand_thr)},
    }
    reasons = []
    try:
        boot = paired_min_dcf_bootstrap(baseline, candidate, base_col, cand_col, n_boot=n_boot, seed=seed,
                                        min_valid_draws=needed)
        boot["primary_pass"] = bool(boot["delta_ci95_high"] < 0.0)
    except ValueError as exc:
        boot = {"primary_pass": False, "error": str(exc)}
    result["primary"] = boot
    if not boot["primary_pass"]:
        reasons.append("primary: paired minDCF upper 95% bound is not below zero" if "error" not in boot
                       else f"primary: {boot['error']}")
    eer_pass = result["candidate"]["eer"] <= result["baseline"]["eer"]
    result["eer_no_regression"] = {"base": result["baseline"]["eer"], "cand": result["candidate"]["eer"], "pass": bool(eer_pass)}
    if not eer_pass:
        reasons.append("pooled EER(V15) > EER(V14)")

    if panel in ("eval_18k", "f1"):
        try:
            sub = simultaneous_subgroup_bounds(
                baseline, candidate, base_col, cand_col, family_map=EVAL_FAMILIES,
                required_families=REQUIRED_EVAL_FAMILIES, required_codecs=REQUIRED_EVAL_CODECS,
                rel_margin=EVAL_SUBGROUP_REL_MAX, n_boot=n_boot, seed=seed, min_valid_draws=needed,
            )
            sub["statistical_non_inferiority"] = "PASS" if sub["all_sim_ub_below_zero"] else "INCONCLUSIVE"
            failing = [g for g, v in sub["groups"].items() if not v["point_pass"]]
            sub["point_failures"] = failing
            if failing:
                reasons.append(f"subgroup point limit 1.10x breached: {failing}")
        except ValueError as exc:
            sub = {"all_point_pass": False, "error": str(exc), "statistical_non_inferiority": "INCONCLUSIVE"}
            reasons.append(f"subgroups blocked: {exc}")
        result["subgroups"] = sub
        result["per_attack_diagnostics"] = _attack_diagnostics(a, b, base_col, cand_col)
    if panel == "external_itw":
        result["external_limitations"] = [
            f"{result['n_speakers']} speakers; uncertainty is speaker-clustered",
            "Both systems share SSL pretraining (XLS-R / WavLM) whose corpora are not traceable; "
            "full pretraining independence is not claimed",
            "Primarily uncoded panel: codec robustness is not tested here",
        ]
        if margin is not None and "delta_ci95_high" in boot:
            result["non_inferiority"] = {"margin": float(margin), "pass": bool(boot["delta_ci95_high"] < margin),
                                         "note": "Sensitivity only; supports an external safety claim, not a win"}
        else:
            result["non_inferiority"] = {"margin": margin, "pass": None, "note": "No margin registered"}
    if panel == "eval_18k":
        if replay is None:
            reasons.append("eval_18k requires --v14-stage5-report replay sanity")
            result["stage5_replay"] = {"pass": False, "error": "not provided"}
        else:
            result["stage5_replay"] = replay
            if not replay["pass"]:
                reasons.append("baseline parquet does not replay the archived Stage 5 report")
    result["verdict"] = "PASS" if not reasons else "FAIL"
    result["fail_reasons"] = reasons
    return result


def _parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panel", choices=PANELS, required=True)
    parser.add_argument("--baseline-parquet", required=True)
    parser.add_argument("--candidate-parquet", required=True)
    parser.add_argument("--baseline-score-col", default=None)
    parser.add_argument("--candidate-score-col", default=None)
    parser.add_argument("--calibrator-path", required=True, help="Frozen V15 calibrator (threshold and SHA-256)")
    parser.add_argument("--baseline-calibrator-path", default=None, help="Frozen V14 calibrator (baseline threshold)")
    parser.add_argument("--v14-stage5-report", default=None, help="eval_18k: archived stage5_eval_report.json")
    parser.add_argument("--non-inferiority-margin", type=float, default=None,
                        help="external_itw sensitivity only; register it before scoring")
    parser.add_argument("--n-boot", type=int, default=N_BOOT_DRAWS)
    parser.add_argument("--seed", type=int, default=BOOT_SEED)
    parser.add_argument("--out-json", required=True)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.n_boot < 1:
        raise ValueError("--n-boot must be positive")
    if args.non_inferiority_margin is not None and args.panel != "external_itw":
        raise ValueError("--non-inferiority-margin is a registered sensitivity for the external panel only")
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    provenance = {"baseline_parquet": str(args.baseline_parquet), "candidate_parquet": str(args.candidate_parquet),
                  "baseline_sha256": sha256_file(args.baseline_parquet), "candidate_sha256": sha256_file(args.candidate_parquet)}
    try:
        baseline, base_col = _load(args.baseline_parquet, args.baseline_score_col)
        candidate, cand_col = _load(args.candidate_parquet, args.candidate_score_col)
        cal_sha = sha256_file(args.calibrator_path)
        calibrator = json.loads(Path(args.calibrator_path).read_text())
        cand_thr = float(calibrator.get("optimal_threshold", DCF_LLR_THRESHOLD))
        cand_report = Path(args.candidate_parquet).parent / "confirm_eval_report.json"
        if cand_report.is_file():
            meta = json.loads(cand_report.read_text())
            if meta.get("calibrator_sha256") != cal_sha:
                raise ValueError("Candidate scores were produced with a different calibrator than --calibrator-path")
            if meta.get("panel") != args.panel:
                raise ValueError(f"Candidate scores are for panel {meta.get('panel')!r}, not {args.panel!r}")
        for frame, name in ((baseline, "baseline"), (candidate, "candidate")):
            if "panel" in frame and set(frame["panel"].astype(str)) != {args.panel}:
                raise ValueError(f"{name} parquet panel column disagrees with --panel")
        replay = None
        base_thr = DCF_LLR_THRESHOLD
        if args.baseline_calibrator_path:
            base_thr = float(json.loads(Path(args.baseline_calibrator_path).read_text()).get("optimal_threshold", DCF_LLR_THRESHOLD))
        if args.v14_stage5_report:
            replay = stage5_replay(baseline, base_col, args.v14_stage5_report)
            base_thr = replay["baseline_threshold"]
        result = compare(args.panel, baseline, candidate, base_col, cand_col, base_thr=base_thr, cand_thr=cand_thr,
                         n_boot=args.n_boot, seed=args.seed, margin=args.non_inferiority_margin, replay=replay)
        result.update({"calibrator_path": str(args.calibrator_path), "calibrator_sha256": cal_sha,
                       "calibrator_hypothesis": calibrator.get("hypothesis"), "score_columns": [base_col, cand_col],
                       **provenance})
    except Exception as exc:
        write_json(out, _sanitize({"panel": args.panel, "verdict": "FAIL", "error": f"{type(exc).__name__}: {exc}",
                                   **provenance}))
        raise
    write_json(out, _sanitize(result))
    summary = {"panel": args.panel, "verdict": result["verdict"], "fail_reasons": result["fail_reasons"],
               "delta_min_dcf_ci95": [result["primary"].get("delta_ci95_low"), result["primary"].get("delta_ci95_high")],
               "n_valid_boot": result["primary"].get("n_valid_boot")}
    print(json.dumps(_sanitize(summary), indent=2), flush=True)
    return result


if __name__ == "__main__":
    sys.exit(0 if main()["verdict"] == "PASS" else 1)
