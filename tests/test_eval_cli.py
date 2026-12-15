import csv
import json

import numpy as np
import pytest

from rvsd.evaluation.cli import main


def _write(tmp_path, n=200, seed=0):
    rng = np.random.default_rng(seed)
    y = np.tile([0, 1], n // 2)
    a = rng.normal(y * 3.0, 1.0)
    b = rng.normal(y * 1.0, 1.0)
    with open(tmp_path / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["utt_id", "label", "speaker"])
        for i in range(n):
            w.writerow([f"u{i}", "spoof" if y[i] else "bonafide", f"s{i // 4}"])
    for name, s in (("a", a), ("b", b)):
        with open(tmp_path / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["utt_id", "llr"])
            for i in range(n):
                w.writerow([f"u{i}", s[i]])
    return y, a


def test_eval_cli_json(tmp_path, capsys):
    y, a = _write(tmp_path)
    assert main(["--scores", str(tmp_path / "a.csv"), "--labels", str(tmp_path / "labels.csv"), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)["metrics"]
    assert out["n"] == 200 and out["n_spoof"] == 100
    assert 0.0 < out["eer"] < 0.2 and out["cllr_min"] <= out["cllr"] + 1e-9


def test_eval_cli_text_and_paired_bootstrap(tmp_path, capsys):
    _write(tmp_path)
    args = ["--scores", str(tmp_path / "b.csv"), "--labels", str(tmp_path / "labels.csv"),
            "--speaker-col", "speaker", "--compare", str(tmp_path / "a.csv"), "--n-boot", "50"]
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "eer" in text and "B-A min_dcf" in text and "P(B better)" in text


def test_eval_cli_compare_needs_speakers(tmp_path):
    _write(tmp_path)
    with pytest.raises(SystemExit):
        main(["--scores", str(tmp_path / "a.csv"), "--labels", str(tmp_path / "labels.csv"),
              "--compare", str(tmp_path / "b.csv")])


def test_eval_cli_rejects_unknown_label(tmp_path):
    (tmp_path / "labels.csv").write_text("utt_id,label\nu0,maybe\n")
    (tmp_path / "a.csv").write_text("utt_id,llr\nu0,0.1\n")
    with pytest.raises(ValueError):
        main(["--scores", str(tmp_path / "a.csv"), "--labels", str(tmp_path / "labels.csv")])
