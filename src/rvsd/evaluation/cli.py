"""``rvsd-eval``: EER, minDCF, actDCF and Cllr from a score CSV and a label CSV."""
from __future__ import annotations

import argparse
import csv
import json
import sys

import numpy as np

from ..constants import DCF_LLR_THRESHOLD
from .bootstrap import paired_speaker_bootstrap
from .metrics import act_dcf, cllr, eer, min_dcf, summarize

_SPOOF = {"1", "spoof", "spoofed", "fake", "attack"}
_BONA = {"0", "bonafide", "bona_fide", "bona-fide", "genuine", "real", "bona fide"}


def _read(path: str) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _label(value: str) -> int:
    v = str(value).strip().lower()
    if v in _SPOOF:
        return 1
    if v in _BONA:
        return 0
    raise ValueError(f"Unrecognised label {value!r}; use 0/1 or bonafide/spoof")


def _scores(path: str, id_col: str, score_col: str) -> dict[str, float]:
    rows = _read(path)
    if rows and (id_col not in rows[0] or score_col not in rows[0]):
        raise SystemExit(f"{path}: needs columns {id_col!r} and {score_col!r}, found {list(rows[0])}")
    out: dict[str, float] = {}
    for r in rows:
        if r[id_col] in out:
            raise SystemExit(f"{path}: duplicate id {r[id_col]!r}")
        out[r[id_col]] = float(r[score_col])
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rvsd-eval", description=__doc__)
    p.add_argument("--scores", required=True, help="CSV with an id column and a score column (LLR, higher = spoof)")
    p.add_argument("--labels", required=True, help="CSV with an id column and a label column (0/1 or bonafide/spoof)")
    p.add_argument("--id-col", default="utt_id")
    p.add_argument("--score-col", default="llr")
    p.add_argument("--label-col", default="label")
    p.add_argument("--speaker-col", default=None, help="label-file column used to cluster the bootstrap")
    p.add_argument("--threshold", type=float, default=None, help=f"actDCF threshold (default {DCF_LLR_THRESHOLD:.4f})")
    p.add_argument("--compare", default=None, help="second score CSV; reports a paired speaker bootstrap of B minus A")
    p.add_argument("--compare-score-col", default=None)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    label_rows = _read(args.labels)
    labels = {r[args.id_col]: _label(r[args.label_col]) for r in label_rows}
    speakers = {r[args.id_col]: r[args.speaker_col] for r in label_rows} if args.speaker_col else None
    scores_a = _scores(args.scores, args.id_col, args.score_col)
    ids = sorted(set(scores_a) & set(labels))
    if not ids:
        raise SystemExit("No utterance ids shared by the score and label files")
    if len(ids) < len(scores_a):
        print(f"warning: {len(scores_a) - len(ids)} scored ids have no label and are skipped", file=sys.stderr)
    y = np.array([labels[i] for i in ids])
    a = np.array([scores_a[i] for i in ids])
    result: dict = {"scores": args.scores, "metrics": summarize(y, a, args.threshold)}

    if args.compare:
        if speakers is None:
            raise SystemExit("--compare requires --speaker-col")
        scores_b = _scores(args.compare, args.id_col, args.compare_score_col or args.score_col)
        if not set(ids) <= set(scores_b):
            raise SystemExit("--compare scores must cover every utterance of --scores")
        b = np.array([scores_b[i] for i in ids])
        spk = [speakers[i] for i in ids]
        thr = DCF_LLR_THRESHOLD if args.threshold is None else args.threshold
        fns = {
            "min_dcf": lambda yy, ss: min_dcf(yy, ss)[0],
            "act_dcf": lambda yy, ss: act_dcf(yy, ss, thr=thr),
            "eer": lambda yy, ss: eer(yy, ss)[0],
            "cllr": cllr,
        }
        result["compare"] = {
            "scores_b": args.compare,
            "bootstrap": {k: paired_speaker_bootstrap(y, a, b, spk, fn, n_boot=args.n_boot, seed=args.seed)
                          for k, fn in fns.items()},
        }

    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    m = result["metrics"]
    print(f"n={m['n']} (bona fide {m['n_bona_fide']}, spoof {m['n_spoof']})  threshold={m['threshold']:.4f}")
    for k in ("eer", "min_dcf", "act_dcf", "cllr", "cllr_min"):
        print(f"{k:9s} {m[k]:.4f}")
    for k, v in result.get("compare", {}).get("bootstrap", {}).items():
        print(f"B-A {k:8s} point {v['point_delta_b_minus_a']:+.4f}  95% CI [{v['delta_ci95_low']:+.4f}, "
              f"{v['delta_ci95_high']:+.4f}]  P(B better) {v['p_b_better']:.3f}  draws {v['n_valid_boot']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
