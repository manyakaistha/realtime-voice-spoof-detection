"""Speaker-clustered paired bootstrap for comparing two score sets on the same utterances."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np


def paired_speaker_bootstrap(
    labels,
    scores_a,
    scores_b,
    speakers,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_boot: int = 1000,
    seed: int = 1337,
) -> dict[str, float]:
    """Resample speakers with replacement and report ``metric(B) - metric(A)``.

    Speakers, not utterances, are the resampling unit because utterances from one speaker are correlated.
    Draws whose resample contains a single class are skipped and counted out of ``n_valid_boot``.
    """
    y = np.asarray(labels, dtype=np.int64)
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    spk = np.asarray(speakers).astype(str)
    if not (y.shape == sa.shape == sb.shape == spk.shape):
        raise ValueError("labels, scores and speakers must align one-to-one")
    names = np.unique(spk)
    groups = [np.flatnonzero(spk == s) for s in names]
    point_a, point_b = float(metric_fn(y, sa)), float(metric_fn(y, sb))
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        draw = rng.integers(0, len(names), size=len(names))
        idx = np.concatenate([groups[i] for i in draw])
        yb = y[idx]
        if np.unique(yb).size < 2:
            continue
        deltas.append(float(metric_fn(yb, sb[idx])) - float(metric_fn(yb, sa[idx])))
    d = np.asarray(deltas)
    return {
        "point_a": point_a,
        "point_b": point_b,
        "point_delta_b_minus_a": point_b - point_a,
        "delta_mean": float(d.mean()),
        "delta_se": float(d.std(ddof=1)),
        "delta_ci95_low": float(np.percentile(d, 2.5)),
        "delta_ci95_high": float(np.percentile(d, 97.5)),
        "p_b_better": float(np.mean(d < 0.0)),
        "n_valid_boot": len(deltas),
    }
