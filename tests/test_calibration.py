import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from rvsd.calibration import (
    QUALITY_FEATURES,
    apply_ridge_calibrator,
    apply_softmin_moe,
    blend_model_scores,
    fit_ridge_recalib,
)
from rvsd.evaluation import cllr

CONFIGS = Path(__file__).resolve().parents[1] / "src" / "rvsd" / "configs"


def _synthetic_scores(n=600, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    x = np.column_stack([rng.normal(y * m, 1.0) * s + b for m, s, b in ((1.5, 3.0, -1.0), (1.0, 5.0, 2.0), (2.0, 2.0, 0.0))])
    return x, y


def test_ridge_fit_json_roundtrip(tmp_path):
    x, y = _synthetic_scores()
    fit = fit_ridge_recalib(x, y, lam=1e-3)
    names = ["a", "b", "c"]
    artifact = {"model_names": names, "feature_names": names, "score_direction": "higher_is_spoof", **fit}
    path = tmp_path / "cal.json"
    path.write_text(json.dumps(artifact))
    loaded = json.loads(path.read_text())
    llr = apply_ridge_calibrator(loaded, {n: x[:, i] for i, n in enumerate(names)})
    manual = ((x - np.array(fit["means"])) / np.array(fit["stds"])) @ np.array(fit["weights"]) + fit["bias"]
    np.testing.assert_allclose(llr, manual, atol=1e-12)
    assert min(fit["weights"]) >= 0.0
    raw = x[:, 0]
    assert cllr(y, llr) < cllr(y, raw)  # calibration must beat the raw score as an LLR


def test_ridge_rejects_nonfinite_and_bad_direction():
    cal = {"model_names": ["a"], "feature_names": ["a"], "score_direction": "higher_is_spoof",
           "means": [0.0], "stds": [1.0], "weights": [1.0], "bias": 0.0}
    with pytest.raises(ValueError):
        apply_ridge_calibrator(cal, {"a": [np.nan]})
    with pytest.raises(ValueError):
        apply_ridge_calibrator({**cal, "score_direction": "higher_is_bonafide"}, {"a": [0.0]})


def test_blend_scores():
    np.testing.assert_allclose(blend_model_scores([2.0], [4.0], 0.25), [2.5])
    np.testing.assert_allclose(blend_model_scores([2.0], [4.0], 0.0), [2.0])
    with pytest.raises(ValueError):
        blend_model_scores([0.0], [0.0], 1.5)


def _moe(n_members=3, classes=("clean", "neural"), same_experts=False, seed=0):
    rng = np.random.default_rng(seed)
    gw = rng.uniform(0.5, 1.5, n_members + 1)
    router = {
        "router_type": "softmin_moe", "softmin_beta": 1.5, "feature_names": list(QUALITY_FEATURES),
        "feature_means": [0.0] * 7, "feature_stds": [1.0] * 7, "classes": list(classes),
        "coef": rng.normal(size=(1, 7)).tolist() if len(classes) == 2 else rng.normal(size=(len(classes), 7)).tolist(),
        "intercept": [0.1] if len(classes) == 2 else [0.0] * len(classes),
        "global_weights": gw.tolist(), "global_bias": 0.3, "confidence_threshold": 0.0,
        "group_weights": {c: (gw if same_experts else rng.uniform(0.5, 1.5, n_members + 1)).tolist() for c in classes},
        "group_biases": {c: (0.3 if same_experts else float(rng.normal())) for c in classes},
    }
    names = [f"m{i}" for i in range(n_members)]
    return {"model_names": names, "feature_names": names, "means": [0.0] * n_members, "stds": [2.0] * n_members,
            "router": router}


def test_softmin_moe_equals_global_when_experts_equal_global():
    cal = _moe(same_experts=True)
    rng = np.random.default_rng(1)
    x = rng.normal(size=(20, 3)) * 3
    feats = rng.normal(size=(20, 7))
    llr, info = apply_softmin_moe(cal, {f"m{i}": x[:, i] for i in range(3)}, feats, np.ones(20, bool))
    np.testing.assert_allclose(llr, info["global_llr"], atol=1e-10)
    assert info["router_applied"].all()


def test_softmin_moe_unsupported_rows_use_global_map():
    cal = _moe()
    x = np.random.default_rng(2).normal(size=(6, 3))
    feats = np.random.default_rng(3).normal(size=(6, 7))
    supported = np.array([True, False, True, False, True, True])
    llr, info = apply_softmin_moe(cal, {f"m{i}": x[:, i] for i in range(3)}, feats, supported)
    np.testing.assert_allclose(llr[~supported], info["global_llr"][~supported])
    assert (info["router_group"][~supported] == "").all()
    assert not np.allclose(llr[supported], info["global_llr"][supported])


def test_softmin_moe_is_monotone_in_each_member():
    cal = _moe(classes=("clean", "dsp_nb", "neural"))
    rng = np.random.default_rng(4)
    base = rng.normal(size=(1, 3))
    feats = np.repeat(rng.normal(size=(1, 7)), 41, axis=0)
    for m in range(3):
        x = np.repeat(base, 41, axis=0)
        x[:, m] = np.linspace(-8, 8, 41)
        llr, _ = apply_softmin_moe(cal, {f"m{i}": x[:, i] for i in range(3)}, feats, np.ones(41, bool))
        assert np.all(np.diff(llr) > 0), f"member {m} not monotone"


def test_softmin_moe_rejects_wrong_feature_order():
    cal = _moe()
    cal["router"]["feature_names"] = list(reversed(QUALITY_FEATURES))
    with pytest.raises(ValueError):
        apply_softmin_moe(cal, {f"m{i}": [0.0] for i in range(3)}, np.zeros((1, 7)), np.ones(1, bool))


@pytest.mark.parametrize("system", ["v14", "v16"])
def test_shipped_calibrators_match_config_hashes(system):
    cfg = yaml.safe_load((CONFIGS / f"{system}_ensemble.yaml").read_text())
    path = CONFIGS / "calibrators" / cfg["calibrator"]["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == cfg["calibrator"]["sha256"]
    cal = json.loads(path.read_text())
    assert set(cal["model_names"]) == {m["exp_id"] for m in cfg["members"]}
    for m in cfg["members"]:
        assert cal["mil_alpha"][m["exp_id"]] == m["mil_alpha"]
    assert cal["optimal_threshold"] == pytest.approx(cfg["threshold"])


def test_shipped_v16_calibrator_runs_and_is_finite():
    cal = json.loads((CONFIGS / "calibrators" / "stage6_v16_calibrator_frozen.json").read_text())
    n = len(cal["model_names"])
    x = np.random.default_rng(0).normal(size=(10, n)) * 4
    feats = np.tile([900.0, 0.8, 0.15, 0.02, 0.0, 0.9, 0.1], (10, 1))
    llr, info = apply_softmin_moe(cal, {m: x[:, i] for i, m in enumerate(cal["model_names"])}, feats, np.ones(10, bool))
    assert np.isfinite(llr).all() and info["router_confidence"].shape == (10,)


def test_shipped_v14_calibrator_runs():
    cal = json.loads((CONFIGS / "calibrators" / "stage4_calibrator_frozen.json").read_text())
    scores = {m: np.array([-5.0, 0.0, 5.0]) for m in cal["model_names"]}
    llr = apply_ridge_calibrator(cal, scores)
    assert np.all(np.diff(llr) > 0)
    scores2 = copy.deepcopy(scores)
    scores2[cal["model_names"][0]] = scores2[cal["model_names"][0]] + 1.0
    assert np.all(apply_ridge_calibrator(cal, scores2) > llr)
