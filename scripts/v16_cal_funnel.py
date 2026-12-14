"""Two-stage Mac mini CPU calibration funnel across verified V14/V15/V16 12k score parquets."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.v14.metrics import act_dcf, cllr, min_dcf
from src.v15.calibrate_v15 import (
    DEFAULT_DEV_SPLIT,
    assemble_table,
    held_attacks,
    load_member_scores,
    load_split,
    ridge_cv,
    subgroup_guards,
)
from src.v16 import calibrate_v16 as c16
from src.v16.config import V15_SCRATCH_ROOT, V16_SCRATCH_ROOT

DEFAULT_EXTRA_SCORE_DIRS = [
    V15_SCRATCH_ROOT / "kaggle_downloads/step4/v15-step4-dev-eval-12k/production/scores",
    V16_SCRATCH_ROOT / "kaggle_downloads/v16-pcl-dev-eval-12k/production/scores",
    V16_SCRATCH_ROOT / "kaggle_downloads/v16-w3-dev-eval-12k/production/scores",
]

_WORKER_CTX: dict[str, Any] = {}


def _init_worker(table_pkl: str, held: dict[int, str], base_oof: np.ndarray, base_attr: dict[str, Any]) -> None:
    table = pd.read_pickle(table_pkl)
    _WORKER_CTX["table"] = table
    _WORKER_CTX["held"] = held
    _WORKER_CTX["base_oof"] = base_oof
    _WORKER_CTX["base_attr"] = base_attr
    _WORKER_CTX["y"] = table["label"].to_numpy(dtype=np.int64)
    _WORKER_CTX["conds"] = table["condition"].astype(str).to_numpy()
    _WORKER_CTX["atks"] = table["attack_id"].astype(str).to_numpy()
    _WORKER_CTX["folds"] = table["cal_fold"].to_numpy()
    _WORKER_CTX["extra_masks"] = c16._held_masks(table, held)
    _WORKER_CTX["base_min"] = float(min_dcf(_WORKER_CTX["y"], base_oof)[0])
    _WORKER_CTX["base_act"] = float(act_dcf(_WORKER_CTX["y"], base_oof, thr=c16.DCF_LLR_THRESHOLD))
    _WORKER_CTX["base_cllr"] = float(cllr(_WORKER_CTX["y"], base_oof))
    clean_m = _WORKER_CTX["conds"] == "clean"
    _WORKER_CTX["clean_m"] = clean_m
    _WORKER_CTX["clean_base"] = float(min_dcf(_WORKER_CTX["y"][clean_m], base_oof[clean_m])[0])


def _screen_worker(task: tuple[str, list[str]]) -> list[dict[str, Any]]:
    pname, pmembers = task
    table = _WORKER_CTX["table"]
    held = _WORKER_CTX["held"]
    y = _WORKER_CTX["y"]
    conds = _WORKER_CTX["conds"]
    atks = _WORKER_CTX["atks"]
    folds = _WORKER_CTX["folds"]
    clean_m = _WORKER_CTX["clean_m"]
    base_oof = _WORKER_CTX["base_oof"]
    base_attr = _WORKER_CTX["base_attr"]

    bos = ridge_cv(table, pmembers, held)
    tpc = c16._fit_temp_prior_cv(table, pmembers, held)
    out = []
    for method, scores in (("bosaris_ridge", bos["oof"]), ("temp_prior_cal", tpc["oof"])):
        cand_min = float(min_dcf(y, scores)[0])
        cand_act = float(act_dcf(y, scores, thr=c16.DCF_LLR_THRESHOLD))
        cand_cllr = float(cllr(y, scores))
        clean_cand = float(min_dcf(y[clean_m], scores[clean_m])[0])
        attr = c16._attribution(table, scores)
        a13_pp = 100.0 * (attr["spoof_miss_rate_by_attack"].get("A13", 0.0) - base_attr["spoof_miss_rate_by_attack"].get("A13", 0.0))
        a15_pp = 100.0 * (attr["spoof_miss_rate_by_attack"].get("A15", 0.0) - base_attr["spoof_miss_rate_by_attack"].get("A15", 0.0))
        guards = subgroup_guards(y, base_oof, scores, conds, atks, folds, extra_masks=_WORKER_CTX["extra_masks"], rel=c16.SUBGROUP_REL_MAX)
        breaches = [g for g, cell in guards["groups"].items() if not all(cell.get(f"{k}_pass", True) for k in ("min_dcf_pooled", "min_dcf_within_fold", "act_dcf"))]
        flags = {
            "point_min_dcf_improved": cand_min < _WORKER_CTX["base_min"],
            "bayes_act_dcf_improved": cand_act < _WORKER_CTX["base_act"],
            "cllr_improved": cand_cllr < _WORKER_CTX["base_cllr"],
            "clean_min_dcf_nonreg": (clean_cand - _WORKER_CTX["clean_base"]) <= c16.CLEAN_DELTA_MAX,
            "a13_miss_nonreg": a13_pp <= 2.0,
            "a15_miss_nonreg": a15_pp <= 2.0,
            "subgroup_110x_all_pass": len(breaches) == 0,
        }
        out.append({
            "portfolio": pname,
            "method": method,
            "members": list(pmembers),
            "deploy_variant": "duo_fp16" if len(pmembers) == 2 else "shared_xlsr_trio_fp16",
            "min_dcf": cand_min,
            "act_dcf": cand_act,
            "cllr": cand_cllr,
            "clean_delta": clean_cand - _WORKER_CTX["clean_base"],
            "a13_delta_pp": a13_pp,
            "a15_delta_pp": a15_pp,
            "n_breaches": len(breaches),
            "breaches": breaches,
            "flags_passed": sum(flags.values()),
            "all_fast_pass": all(flags.values()),
        })
    return out


def _classify_role(name: str) -> str:
    low = name.lower()
    if "wavlm" in low and "base" not in low:
        return "wavlm_large"
    if "aasist" in low:
        return "xlsr_aasist"
    if "nes2net" in low and "hubert" not in low:
        return "xlsr_nes2net"
    if "hubert" in low:
        return "hubert_nes2net"
    if "wavlmbase" in low or "wavlm-base" in low:
        return "wavlm_base"
    return "other"


def _discover_members(score_dirs: list[Path]) -> dict[str, Path]:
    members: dict[str, Path] = {}
    for sdir in score_dirs:
        if not sdir.is_dir():
            continue
        for p in sorted(sdir.glob("*_utt.parquet")):
            if p.name == "fused_utt.parquet":
                continue
            name = p.name[: -len("_utt.parquet")]
            members[name] = p
    for name, p in c16.V14_DEFAULT_CONTROLS.items():
        if p.is_file():
            members.setdefault(name, p)
    return members


def _select_candidate_portfolios(
    standalones: dict[str, dict[str, float]],
    *,
    top_wavlm: int = 6,
    top_aasist: int = 3,
    top_nes2net: int = 3,
) -> dict[str, list[str]]:
    by_role: dict[str, list[tuple[str, float]]] = {}
    for name, m in standalones.items():
        role = _classify_role(name)
        score = m["cal_min_dcf"] + 0.5 * m["a15_min_dcf"]
        by_role.setdefault(role, []).append((name, score))
    for role in by_role:
        by_role[role].sort(key=lambda kv: kv[1])

    wavlms = [k for k, _ in by_role.get("wavlm_large", [])[:top_wavlm]]
    aasists = [k for k, _ in by_role.get("xlsr_aasist", [])[:top_aasist]]
    nes2s = [k for k, _ in by_role.get("xlsr_nes2net", [])[:top_nes2net]]

    # Always preserve frozen V14 + Wave-4 members in candidate pools
    for name, role_list in (
        ("v14-w2-wavlmlarge-mhfa", wavlms),
        ("v14-w2-xlsr-aasist", aasists),
        ("v14-w3-xlsr-nes2net-hard", nes2s),
    ):
        if name in standalones and name not in role_list:
            role_list.append(name)
    for name in sorted(standalones):
        if "-w4-" in name:
            role = _classify_role(name)
            if role == "wavlm_large" and name not in wavlms:
                wavlms.append(name)
            elif role == "xlsr_aasist" and name not in aasists:
                aasists.append(name)
            elif role == "xlsr_nes2net" and name not in nes2s:
                nes2s.append(name)

    portfolios: dict[str, list[str]] = {
        "v14_control": ["v14-w2-wavlmlarge-mhfa", "v14-w2-xlsr-aasist", "v14-w3-xlsr-nes2net-hard"],
    }
    for w, a, n in itertools.product(wavlms, aasists, nes2s):
        portfolios[f"trio_{len(portfolios)}"] = [w, a, n]
    for w, a in itertools.product(wavlms[:5], aasists[:4]):
        portfolios[f"duo_wa_{len(portfolios)}"] = [w, a]
    for w, n in itertools.product(wavlms[:5], nes2s[:4]):
        portfolios[f"duo_wn_{len(portfolios)}"] = [w, n]

    dedup: dict[str, list[str]] = {}
    seen: set[tuple[str, ...]] = set()
    for _, mems in portfolios.items():
        if not all(m in standalones for m in mems):
            continue
        sig = tuple(mems)
        if sig in seen:
            continue
        seen.add(sig)
        if mems == ["v14-w2-wavlmlarge-mhfa", "v14-w2-xlsr-aasist", "v14-w3-xlsr-nes2net-hard"]:
            dedup["v14_control"] = mems
        else:
            short = "__".join(
                m.replace("v16-w4-soup-", "sp_")
                .replace("v16-w4-", "w4_")
                .replace("v16-w3-", "w3_")
                .replace("v16-pcl-", "pcl_")
                .replace("v14-w2-", "v14_")
                .replace("v14-w3-", "v14_")
                for m in mems
            )
            dedup[short] = mems
    return dedup


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp-id", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--scores-dir", action="append", default=[])
    p.add_argument("--top-k", type=int, default=12)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--no-router", action="store_true")
    p.add_argument("--skip-official", action="store_true")
    args = p.parse_args(argv)

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    dirs = [*DEFAULT_EXTRA_SCORE_DIRS, *(Path(d) for d in args.scores_dir)]
    all_members = _discover_members(dirs)
    if not all_members:
        raise FileNotFoundError("No score parquets discovered")

    panel, folds_by_idx, _, fold_speakers = load_split(DEFAULT_DEV_SPLIT)
    loaded: dict[str, pd.DataFrame] = {}
    standalones: dict[str, dict[str, float]] = {}
    for name, path in sorted(all_members.items()):
        df_m, _ = load_member_scores(path, name, panel, folds_by_idx, fold_speakers)
        if not np.isfinite(df_m["blended"].to_numpy(dtype=np.float64)).all():
            print(f"SKIP NON-FINITE member {name}", file=sys.stderr)
            continue
        loaded[name] = df_m

    table = assemble_table(loaded)
    held = held_attacks(table)
    y = table["label"].to_numpy(dtype=np.int64)
    conds = table["condition"].astype(str).to_numpy()
    atks = table["attack_id"].astype(str).to_numpy()
    for name in loaded:
        s = table[name].to_numpy(dtype=np.float64)
        a15m = (y == 0) | (atks == "A15")
        a13m = (y == 0) | (atks == "A13")
        standalones[name] = {
            "cal_min_dcf": float(min_dcf(y, s)[0]),
            "clean_min_dcf": float(min_dcf(y[conds == "clean"], s[conds == "clean"])[0]),
            "a13_min_dcf": float(min_dcf(y[a13m], s[a13m])[0]),
            "a15_min_dcf": float(min_dcf(y[a15m], s[a15m])[0]),
            "mimi_min_dcf": float(min_dcf(y[conds == "mimi"], s[conds == "mimi"])[0]),
            "c04_min_dcf": float(min_dcf(y[conds == "C04"], s[conds == "C04"])[0]),
        }

    ctrl = ["v14-w2-wavlmlarge-mhfa", "v14-w2-xlsr-aasist", "v14-w3-xlsr-nes2net-hard"]
    base_oof = ridge_cv(table, ctrl, held)["oof"]
    base_attr = c16._attribution(table, base_oof)

    portfolios = _select_candidate_portfolios(standalones)
    print(f"[funnel] Loaded {len(loaded)} members ({len(table)} cal rows); screening {len(portfolios)} portfolios (workers={args.workers})...", flush=True)

    table_pkl = out_dir / "_tmp_table.pkl"
    table.to_pickle(table_pkl)
    screen_rows: list[dict[str, Any]] = []
    try:
        tasks = list(portfolios.items())
        if args.workers <= 1:
            _init_worker(str(table_pkl), held, base_oof, base_attr)
            for idx, task in enumerate(tasks, 1):
                screen_rows.extend(_screen_worker(task))
                if idx % 20 == 0 or idx == len(tasks):
                    print(f"[funnel] screened {idx}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)
        else:
            with ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=_init_worker,
                initargs=(str(table_pkl), held, base_oof, base_attr),
            ) as ex:
                for chunk in ex.map(_screen_worker, tasks, chunksize=4):
                    screen_rows.extend(chunk)
    finally:
        if table_pkl.exists():
            table_pkl.unlink()

    screen_rows.sort(
        key=lambda r: (
            not r["all_fast_pass"],
            -r["flags_passed"],
            r["n_breaches"],
            r["a15_delta_pp"] > 2.0,
            r["min_dcf"],
            r["act_dcf"],
        )
    )
    screen_path = out_dir / "fast_screen.json"
    screen_path.write_text(json.dumps({"standalones": standalones, "screen": screen_rows}, indent=2) + "\n")
    print(f"[funnel] Fast screen done in {time.perf_counter() - t0:.1f}s -> {screen_path}", flush=True)
    for r in screen_rows[:15]:
        print(
            f"  pass={r['flags_passed']}/7 breach={r['n_breaches']} min={r['min_dcf']:.5f} "
            f"act={r['act_dcf']:.5f} a13={r['a13_delta_pp']:+.2f}pp a15={r['a15_delta_pp']:+.2f}pp "
            f"{r['portfolio']}::{r['method']}",
            flush=True,
        )

    if args.skip_official:
        return

    selected: dict[str, list[str]] = {"v14_control": portfolios["v14_control"]}
    for r in screen_rows:
        pname = r["portfolio"]
        if pname not in selected:
            selected[pname] = r["members"]
        if len(selected) >= args.top_k:
            break

    needed_members = sorted({m for mems in selected.values() for m in mems if m not in c16.V14_DEFAULT_CONTROLS})
    argv_c16 = [
        "--exp-id", args.exp_id,
        "--out-dir", str(out_dir),
        "--n-boot", str(args.n_boot),
        "--deploy-variant", "shared_xlsr_trio_fp16",
    ]
    if not args.no_router:
        argv_c16.append("--run-router")
    for m in needed_members:
        argv_c16.extend(["--member", f"{m}={all_members[m]}"])
    for pname, mems in selected.items():
        argv_c16.extend(["--portfolio", f"{pname}={','.join(mems)}"])

    print(f"[funnel] Running official src.v16.calibrate_v16 on {len(selected)} portfolios (n_boot={args.n_boot})...", flush=True)
    report = c16.main(argv_c16)
    print(f"[funnel] WINNER: {report['winner']} | ALL_DEV_GATES_PASS={report['winner_gates']['ALL_DEV_GATES_PASS']}", flush=True)


if __name__ == "__main__":
    main()
