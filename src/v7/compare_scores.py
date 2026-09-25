"""Paired V6/V7 evaluation comparison on the identical capped eval manifest.

Usage: python src/v7/compare_scores.py v6_eval_scores.csv v7_eval_scores.csv
Both files need path, label, spoof_score. No model selection should use eval output.
"""

import argparse
import json

import numpy as np
import pandas as pd

from metrics import compute_eer, compute_min_dcf


def load(path):
    frame = pd.read_csv(path)
    required = {"path", "label", "spoof_score"}
    if not required <= set(frame):
        raise ValueError(f"{path}: missing {sorted(required - set(frame))}")
    if frame.path.duplicated().any():
        raise ValueError(f"{path}: duplicate paths")
    return frame.set_index("path")[["label", "spoof_score"]]


def compare(v6_path, v7_path, n_bootstrap=1000, seed=1337):
    v6, v7 = load(v6_path), load(v7_path)
    if set(v6.index) != set(v7.index):
        raise ValueError("Score files do not contain identical utterances")
    v7 = v7.loc[v6.index]
    if not np.array_equal(v6.label.to_numpy(), v7.label.to_numpy()):
        raise ValueError("Score files disagree on labels")

    labels = v6.label.to_numpy()
    a, b = v6.spoof_score.to_numpy(), v7.spoof_score.to_numpy()

    def metrics(y, scores):
        return np.array([compute_eer(y, scores)[0],
                         compute_min_dcf(y, scores)[0]])

    base_a, base_b = metrics(labels, a), metrics(labels, b)
    real, spoof = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
    rng = np.random.default_rng(seed)
    diffs = np.empty((n_bootstrap, 2))
    for i in range(n_bootstrap):
        ix = np.concatenate([rng.choice(real, len(real), replace=True),
                             rng.choice(spoof, len(spoof), replace=True)])
        diffs[i] = metrics(labels[ix], b[ix]) - metrics(labels[ix], a[ix])
    low, high = np.quantile(diffs, [0.025, 0.975], axis=0)
    names = ("eer", "min_dcf")
    return {
        "n": len(labels), "n_bootstrap": n_bootstrap,
        "v6": dict(zip(names, map(float, base_a))),
        "v7": dict(zip(names, map(float, base_b))),
        "v7_minus_v6": dict(zip(names, map(float, base_b - base_a))),
        "paired_95pct_ci": {name: [float(lo), float(hi)]
                            for name, lo, hi in zip(names, low, high)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v6_scores")
    parser.add_argument("v7_scores")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    print(json.dumps(compare(args.v6_scores, args.v7_scores, args.bootstrap), indent=2))
