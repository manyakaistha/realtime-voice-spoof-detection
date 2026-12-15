import math

import numpy as np
import pytest

from rvsd.constants import DCF_LLR_THRESHOLD
from rvsd.evaluation import act_dcf, cllr, cllr_min, eer, min_dcf, paired_speaker_bootstrap, rates, summarize


def test_dcf_threshold_matches_cost_model():
    # log((1 - 0.05) * 1 / (0.05 * 10))
    assert DCF_LLR_THRESHOLD == pytest.approx(math.log(1.9))


def test_eer_hand_case():
    # bona 1..4, spoof 3.5, 5, 6, 7: at threshold 4 both error rates are 1/4.
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s = np.array([1, 2, 3, 4, 3.5, 5, 6, 7.0])
    assert eer(y, s)[0] == pytest.approx(0.25)


def test_perfect_separation():
    y = np.array([0, 0, 1, 1])
    s = np.array([-3.0, -1.0, 1.0, 3.0])
    assert eer(y, s)[0] == 0.0
    assert min_dcf(y, s)[0] == 0.0
    assert act_dcf(y, s, thr=0.0) == 0.0
    assert cllr_min(y, s) < 1e-6


def test_act_dcf_hand_case():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s = np.array([-2, -1, 1, -3, 2, 3, -1, 4.0])
    # one of four bona fide at or above 0 (0.25), one of four spoof below 0 (0.25):
    # (1 * 0.95 * 0.25 + 10 * 0.05 * 0.25) / min(0.95, 0.5) = 0.725
    assert act_dcf(y, s, thr=0.0) == pytest.approx(0.725)


def test_cllr_uninformative_scores_cost_one_bit():
    y = np.array([0, 1, 0, 1])
    s = np.zeros(4)
    assert cllr(y, s) == pytest.approx(1.0)
    assert cllr_min(y, s) == pytest.approx(1.0)


def test_rates_are_monotone_and_start_at_reject_nothing():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.normal(y, 1.0), 1)  # many ties
    fpr, fnr, thr = rates(y, s)
    assert thr[0] == np.inf and fpr[0] == 0.0 and fnr[0] == 1.0
    assert np.all(np.diff(fpr) >= 0) and np.all(np.diff(fnr) <= 0)
    assert fpr[-1] == 1.0 and fnr[-1] == 0.0


def test_single_class_rejected():
    with pytest.raises(ValueError):
        eer(np.zeros(4, dtype=int), np.arange(4.0))


def test_cllr_min_never_exceeds_cllr():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 500)
    s = rng.normal(y * 1.5, 1.0) * 3 + 2  # miscalibrated on purpose
    assert cllr_min(y, s) <= cllr(y, s) + 1e-9


def test_matches_sklearn_when_available():
    sk = pytest.importorskip("sklearn.metrics")
    iso = pytest.importorskip("sklearn.isotonic")
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 2000)
    s = np.round(rng.normal(y * 0.8, 1.0), 1)
    fpr, tpr, thr = sk.roc_curve(y, s, pos_label=1, drop_intermediate=False)
    f2, n2, t2 = rates(y, s)
    np.testing.assert_allclose(f2, fpr)
    np.testing.assert_allclose(n2, 1 - tpr)
    p = iso.IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit_transform(s, y.astype(float))
    from rvsd.evaluation.metrics import _pav_fit

    np.testing.assert_allclose(_pav_fit(s, y.astype(float)), p, atol=1e-12)


def test_summarize_keys():
    y = np.array([0, 0, 1, 1])
    out = summarize(y, np.array([-2.0, -1.0, 1.0, 2.0]))
    assert {"eer", "min_dcf", "act_dcf", "cllr", "cllr_min", "n", "threshold"} <= set(out)


def test_bootstrap_identical_scores_have_zero_delta():
    rng = np.random.default_rng(1)
    y = np.tile([0, 1], 100)
    s = rng.normal(y, 1.0)
    spk = np.repeat(np.arange(50), 4)
    r = paired_speaker_bootstrap(y, s, s, spk, lambda a, b: eer(a, b)[0], n_boot=50, seed=0)
    assert r["point_delta_b_minus_a"] == 0.0 and r["delta_mean"] == 0.0 and r["n_valid_boot"] == 50


def test_bootstrap_detects_better_system():
    rng = np.random.default_rng(2)
    y = np.tile([0, 1], 400)
    good = rng.normal(y * 3.0, 1.0)
    bad = rng.normal(y * 0.5, 1.0)
    spk = np.repeat(np.arange(200), 4)
    r = paired_speaker_bootstrap(y, bad, good, spk, lambda a, b: eer(a, b)[0], n_boot=200, seed=0)
    assert r["point_delta_b_minus_a"] < 0 and r["delta_ci95_high"] < 0 and r["p_b_better"] > 0.99
