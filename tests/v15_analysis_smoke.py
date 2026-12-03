"""Smoke tests for src.v15.analyze_dev (Step 2 paired controls, Step 3 pilot gate) on synthetic dev scores."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

os.environ["WANDB_MODE"] = "offline"
sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd

from src.v14.metrics import act_dcf, min_dcf
from src.v15 import analyze_dev as ad
from src.v15.metrics_v15 import tandem_interaction_analysis

CYCLE = ("C04", "C05", "C07", "C08")
CODED_SPEC = {  # condition -> (separation mu, shift towards spoof, extra view noise)
    "C04": (1.6, 0.4, 0.6), "C05": (2.2, 0.1, 0.4), "C07": (1.0, 0.7, 0.6), "C08": (1.8, -0.2, 0.6),
}


# ------------------------------------------------------------------ synthetic data helpers
def make_roots(n_speakers, n_ckpt, per_class, seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_speakers):
        part = "ckpt" if i < n_ckpt else f"cal_{(i - n_ckpt) % 5}"
        for label in (0, 1):
            for j in range(per_class):
                rows.append({
                    "utt_id": f"D_{i:03d}_{label}{j}", "speaker_id": f"S{i:03d}", "label": label,
                    "attack_id": "" if label == 0 else f"A{7 + (i + j) % 4:02d}", "dev_partition": part,
                    "cal_fold": -1 if part == "ckpt" else int(part[4:]), "noise": rng.normal(), "j": j, "spk_idx": i,
                })
    return pd.DataFrame(rows)


def view_noise(roots, cond):
    return np.random.default_rng(zlib.crc32(cond.encode())).normal(size=len(roots))


def score(roots, cond, mu, shift=0.0, extra=0.0):
    sign = np.where(roots["label"].to_numpy() == 1, 1.0, -1.0)
    spoof_shift = np.where(roots["label"].to_numpy() == 0, shift, 0.0)
    return sign * mu + roots["noise"].to_numpy() + extra * view_noise(roots, cond) + spoof_shift


def view_frame(roots, cond, values):
    frame = roots[["utt_id", "speaker_id", "label", "attack_id", "dev_partition", "cal_fold"]].copy()
    frame["condition"] = cond
    frame["codec_id"] = cond
    frame["blended"] = values
    frame["logit"] = frame["mil_logit"] = values
    return frame


def write_split(path, roots):
    ckpt = roots[roots["dev_partition"] == "ckpt"]
    folds = {}
    for k in range(5):
        part = roots[roots["dev_partition"] == f"cal_{k}"]
        folds[str(k)] = {"speaker_ids": sorted(set(part["speaker_id"])), "utterance_ids": list(part["utt_id"])}
    Path(path).write_text(json.dumps({
        "dev_2400_panel": dict(zip(ckpt["utt_id"], ckpt["speaker_id"])), "dev_cal_folds": folds,
    }))


def controls_frame(roots, *, c05_speakers=None, quad_speakers=()):
    parts = [view_frame(roots, "clean", score(roots, "clean", 2.5, extra=0.0))]
    for cond in CYCLE:
        mu, shift, extra = CODED_SPEC[cond]
        owns = roots["j"].to_numpy() % 4 == CYCLE.index(cond)
        if cond != "C08":
            owns = owns | roots["spk_idx"].isin(quad_speakers).to_numpy()
        if cond == "C05" and c05_speakers is not None:
            owns = owns & roots["spk_idx"].isin(c05_speakers).to_numpy()
        sub = roots[owns].reset_index(drop=True)
        parts.append(view_frame(sub, cond, score(sub, cond, mu, shift, extra)))
    return pd.concat(parts, ignore_index=True)


def strict_json(path):
    def reject(token):
        raise ValueError(f"non-finite JSON token {token}")
    return json.loads(Path(path).read_text(), parse_constant=reject)


def exposure(io=0, fir=(0, 0, 0, 20), gpu=0.40, planned=0.25):
    records = []
    for epoch in range(1, 5):
        by_class = {name: {"examples": 3000, "planned_cached_rate": planned, "realized_cached_rate": planned,
                           "realized_gpu_aug_rate": gpu, "per_codec_family_counts": {},
                           "fir_triggered_steps": fir[epoch - 1], "io_error_count": 0} for name in ad.CLASS_NAMES}
        records.append({"epoch": epoch, "by_class": by_class, "fir_triggered_steps": fir[epoch - 1],
                        "io_error_count": io})
    return records


def history(loss=0.5):
    return [{"epoch": e, "loss": loss / e, "optimizer_steps": 47, "wall_limit_hit": False} for e in range(1, 5)]


def run_cli(args):
    return subprocess.run([sys.executable, "-m", "src.v15.analyze_dev", *map(str, args)], cwd=REPO,
                          capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})


# ------------------------------------------------------------------ unit tests
def test_cost_weights_match_act_dcf():
    assert abs(ad.W_BONA_FIDE - 1.9) < 1e-12 and abs(ad.W_SPOOF - 1.0) < 1e-12
    rng = np.random.default_rng(3)
    y = np.r_[np.zeros(200, int), np.ones(120, int)]
    s = np.round(rng.normal(size=y.size) + 1.5 * (2 * y - 1), 1)  # coarse rounding creates exact ties
    for thr in (float(ad.DCF_LLR_THRESHOLD), 0.0, float(s[5]), float(s[250])):
        s2 = s.copy()
        s2[[0, 1, 250, 251]] = thr  # exact ties of both classes at the threshold
        err = ad.error_indicators(y, s2, thr)
        assert abs(ad.dcf_from_errors(y, err) - act_dcf(y, s2, thr)) < 1e-12, thr
    print("PASS cost weights equal act_dcf (incl. ties at the threshold)")


def test_paired_delta_equals_act_dcf_difference():
    roots = make_roots(60, 10, 4)
    thr = 0.3
    clean, coded = score(roots, "clean", 2.5), score(roots, "C04", 1.6, 0.4, 0.6)
    pairs = view_frame(roots, "clean", clean)[["utt_id", "speaker_id", "label", "attack_id", "dev_partition", "cal_fold"]].copy()
    pairs["s_clean"], pairs["s_coded"] = clean, coded
    cell = ad.attribution_cell(pairs, np.full(len(pairs), thr), name="C04", min_speakers=30)
    y = roots["label"].to_numpy()
    expected = act_dcf(y, coded, thr) - act_dcf(y, clean, thr)
    got = cell["normalized_cost"]["delta_act_dcf"]
    assert abs(got - expected) < 1e-12, (got, expected)
    assert abs(cell["normalized_cost"]["bootstrap"]["point"] - expected) < 1e-12
    harm = cell["bona_fide"]["harmful_0to1_rate"], cell["spoof"]["harmful_0to1_rate"]
    rev = cell["bona_fide"]["reversal_1to0_rate"], cell["spoof"]["reversal_1to0_rate"]
    net = ad.W_BONA_FIDE * (harm[0] - rev[0]) + ad.W_SPOOF * (harm[1] - rev[1])
    assert abs(net - expected) < 1e-12 and cell["support_status"] == "OK"
    assert cell["normalized_cost"]["bootstrap"]["n_valid_boot"] >= 950
    print("PASS paired delta == act_dcf(coded) - act_dcf(clean); harmful/reversal split reconciles")


def test_exact_quad_matches_repo_tandem():
    roots = make_roots(60, 60, 4)
    thr = -0.2
    views = {name: score(roots, name, *CODED_SPEC[name][:1], CODED_SPEC[name][1], CODED_SPEC[name][2])
             for name in ("C05", "C04", "C07")}
    quads = roots[["utt_id", "speaker_id", "label", "attack_id", "dev_partition"]].copy()
    quads["s_clean"], quads["s_mp3"] = score(roots, "clean", 2.5), views["C05"]
    quads["s_enc"], quads["s_tan"] = views["C04"], views["C07"]
    mine = ad.interaction_exact(quads, np.full(len(quads), thr), min_speakers=30)
    frames = []
    for col in ("s_clean", "s_mp3", "s_enc", "s_tan"):
        frames.append(roots[["utt_id", "speaker_id", "label", "attack_id"]].rename(columns={"utt_id": "utterance_id"})
                      .assign(score=quads[col].to_numpy()))
    repo = tandem_interaction_analysis(*frames, thr=thr, n_boot=1000, seed=1337)
    assert abs(mine["normalized_cost_contrast"] - repo["normalized_cost_contrast"]) < 1e-9
    assert abs(mine["bootstrap"]["ci95_low"] - repo["cost_ci95_low"]) < 1e-9
    assert abs(mine["bootstrap"]["ci95_high"] - repo["cost_ci95_high"]) < 1e-9
    assert abs(mine["bona_fide_interaction"] - repo["bonafide_interaction"]) < 1e-12
    assert mine["mode"] == "exact_root_quads" and mine["support_status"] == "OK"
    print("PASS exact quad interaction == metrics_v15.tandem_interaction_analysis "
          f"(contrast={mine['normalized_cost_contrast']:.5f} ci=[{mine['bootstrap']['ci95_low']:.5f}, {mine['bootstrap']['ci95_high']:.5f}])")


def test_match_pairs_without_replacement():
    roots = make_roots(12, 3, 4)
    roots["duration_sec"] = np.random.default_rng(1).uniform(2, 6, len(roots))
    pairs = roots.assign(s_clean=0.0, s_coded=0.0)
    matches, duration_ok = ad.match_pairs(pairs, seed=1337)
    assert duration_ok and len(matches) == 12 * 4
    assert len({b for b, _ in matches}) == len(matches) and len({s for _, s in matches}) == len(matches)
    for b, s in matches:
        assert pairs.at[b, "speaker_id"] == pairs.at[s, "speaker_id"] and pairs.at[b, "label"] == 0 and pairs.at[s, "label"] == 1
    assert matches == ad.match_pairs(pairs, seed=1337)[0]
    constant = pairs.assign(duration_sec=4.0)
    assert ad.match_pairs(constant)[1] is False
    print("PASS rank-pair matching is 1:1, within speaker, deterministic; constant duration flagged")


def test_exposure_and_history_checks():
    ok = ad.check_exposure_parity(exposure(), exposure(gpu=0.43))
    assert all(ok["checks"].values()), ok["checks"]
    assert ok["fir_epoch3_vs_epoch4"]["control"] == {"epoch3": 0, "epoch4": 20}
    assert not ad.check_exposure_parity(exposure(), exposure(io=1))["checks"]["io_error_free"]
    assert not ad.check_exposure_parity(exposure(), exposure(gpu=0.55))["checks"]["planned_and_gpu_aug_rate_parity"]
    assert not ad.check_exposure_parity(exposure(), exposure(fir=(0, 0, 0, 12)))["checks"]["fir_schedule_parity"]
    assert not ad.check_exposure_parity(exposure(fir=(0, 0, 0, 0)), exposure(fir=(0, 0, 0, 0)))["checks"]["fir_epoch_reached_and_active"]
    assert not ad.check_exposure_parity(exposure(), exposure()[:3])["checks"]["epochs_match_and_nonempty"]
    assert ad.check_training_history(history(), "c", [1, 2, 3, 4])["ok"]
    assert not ad.check_training_history(history(float("nan")), "c", [1, 2, 3, 4])["ok"]
    assert not ad.check_training_history(history()[:3], "c", [1, 2, 3, 4])["ok"]
    print("PASS exposure parity / FIR / io-error / training-history checks")


# ------------------------------------------------------------------ controls mode
def test_controls_cli_one_view_per_root(tmp):
    roots = make_roots(120, 24, 4)
    split, scores, out = tmp / "split.json", tmp / "fused_utt.parquet", tmp / "controls.json"
    write_split(split, roots)
    frame = controls_frame(roots)
    frame.to_parquet(scores, index=False)
    done = run_cli(["--mode", "controls", "--dev-split-json", split, "--scores-parquet", scores,
                    "--member-parquet", f"member_a={scores}", "--out-json", out])
    assert done.returncode == 0, done.stderr[-2000:]
    payload = strict_json(out)
    assert set(payload["sources"]) == {"fused", "member_a"} and payload["cost_weights"]["bona_fide_reject"] == 1.9
    src = payload["sources"]["fused"]
    head, ops = src["headline"], src["operating_points"]

    # cross-fitted thresholds never see their own fold's labels
    clean = frame[frame["condition"] == "clean"]
    for k in range(5):
        fit = clean[clean["dev_partition"].str.startswith("cal_") & (clean["dev_partition"] != f"cal_{k}")]
        assert abs(ops[f"cal_{k}"]["threshold"] - min_dcf(fit["label"], fit["blended"])[1]) < 1e-12
        assert f"cal_{k}" not in ops[f"cal_{k}"]["fit_partitions"]
    fit = clean[clean["dev_partition"].str.startswith("cal_")]
    assert abs(ops["ckpt"]["threshold"] - min_dcf(fit["label"], fit["blended"])[1]) < 1e-12 and "ckpt" not in ops["ckpt"]["fit_partitions"]

    # paired attribution is non-empty and recomputes independently from the reported thresholds
    attribution = head["paired_attribution"]
    assert set(CYCLE) <= set(attribution)
    for cond in CYCLE:
        cell = attribution[cond]
        assert cell["support_status"] == "OK" and cell["normalized_cost"]["bootstrap"]["n_valid_boot"] >= 950, (cond, cell)
        rows = frame[frame["condition"].isin(["clean", cond]) & frame["dev_partition"].str.startswith("cal_")]
        wide = rows.pivot(index="utt_id", columns="condition", values="blended").dropna()
        meta = frame[frame["condition"] == "clean"].set_index("utt_id").loc[wide.index]
        thr = meta["dev_partition"].map({p: ops[p]["threshold"] for p in ops}).to_numpy()
        y = meta["label"].to_numpy()
        ec, ek = ad.error_indicators(y, wide["clean"].to_numpy(), thr), ad.error_indicators(y, wide[cond].to_numpy(), thr)
        expected = ad.W_BONA_FIDE * (ek - ec)[y == 0].mean() + ad.W_SPOOF * (ek - ec)[y == 1].mean()
        assert abs(cell["normalized_cost"]["delta_act_dcf"] - expected) < 1e-12, cond
        assert cell["bona_fide"]["harmful_0to1_count"] + cell["bona_fide"]["reversal_1to0_count"] >= 0
        assert np.isfinite(cell["within_cell_reoptimized"]["coded_min_dcf"])
        assert cell["within_cell_reoptimized"]["delta_min_dcf_bootstrap"]["n_valid_boot"] >= 950
        t = head["location_transport_check"][cond]
        assert t["support_status"] == "OK", (cond, t)
        assert set(t["coded_act_dcf_by_operating_point"]) == {
            "raw_llr", "clean_first_frozen", "clean_refit_same_fit_speakers", "coded_refit"}
        inc = t["incremental_coded_over_shared_clean_correction"]
        assert np.isfinite(inc["point"]) and inc["n_valid_boot"] >= 950
    assert head["paired_attribution"]["C07"]["spoof"]["mean_score_displacement"] != 0

    # one view per root -> no identical-root quads; speaker-paired family contrast instead
    tandem = head["tandem_interaction"]
    assert tandem["exact_root_quads"]["n_quad_roots"] == 0 and tandem["mode"] == "speaker_paired_family", tandem["mode"]
    family = tandem["speaker_paired_family"]
    assert np.isfinite(family["normalized_cost_contrast"]) and family["n_shared_speakers"] >= 96
    assert family["support_status"] == "OK" and family["identical_roots"] is False

    # rank probe: duration absent -> descriptive only, fractions bounded, weighted != unweighted
    probe = head["rank_reversal_probe"]["C04"]
    assert probe["duration_matching"] == "unavailable_or_constant" and probe["evidence_level"] == "descriptive_only"
    assert probe["support_status"] == "OK" and probe["n_matched_speakers"] >= 30
    assert 0.0 <= probe["unweighted_reversal_fraction"] <= 1.0 and 0.0 <= probe["weighted_reversal_fraction"] <= 1.0
    assert probe["unweighted_reversal_fraction"] != probe["weighted_reversal_fraction"]

    # ckpt slice (24 speakers) is reported but flagged low support
    ckpt = src["ckpt"]["paired_attribution"]["C04"]
    assert ckpt["support_status"] == ad.LOW_SUPPORT and src["ckpt"]["rank_reversal_probe"]["C04"]["support_status"] == ad.LOW_SUPPORT
    print(f"PASS controls CLI (subprocess): attribution/transport/family tandem/probe; C04 delta_act_dcf="
          f"{attribution['C04']['normalized_cost']['delta_act_dcf']:.4f}")
    return roots


def test_controls_tandem_inconclusive_and_exact(tmp, roots):
    split = tmp / "split.json"
    # sparse C05 -> fewer than 30 shared speakers and no 4-way roots
    sparse = tmp / "sparse.parquet"
    controls_frame(roots, c05_speakers=range(24, 40)).to_parquet(sparse, index=False)
    out = tmp / "sparse.json"
    assert ad.main(["--mode", "controls", "--dev-split-json", str(split), "--scores-parquet", str(sparse),
                    "--out-json", str(out)]) == 0
    tandem = strict_json(out)["sources"]["fused"]["headline"]["tandem_interaction"]
    assert tandem["mode"] == "INCONCLUSIVE_INSUFFICIENT_CELLS", tandem["mode"]
    assert tandem["exact_root_quads"]["n_quad_roots"] == 0
    assert tandem["speaker_paired_family"]["n_shared_speakers"] < 30
    # 4-way matched roots supplied for 60 cal speakers -> numeric exact quad interaction
    quads = tmp / "quads.parquet"
    controls_frame(roots, quad_speakers=range(24, 84)).to_parquet(quads, index=False)
    out = tmp / "quads.json"
    assert ad.main(["--mode", "controls", "--dev-split-json", str(split), "--scores-parquet", str(quads),
                    "--out-json", str(out), "--no-cal-folds-only"]) == 0
    payload = strict_json(out)
    assert payload["cal_folds_only"] is False and "ckpt" not in payload["sources"]["fused"]
    tandem = payload["sources"]["fused"]["headline"]["tandem_interaction"]
    pooled = tandem["exact_root_quads"]["pooled"]
    assert tandem["mode"] == "exact_root_quads" and tandem["exact_root_quads"]["n_quad_roots"] == 60 * 8
    assert np.isfinite(pooled["normalized_cost_contrast"]) and pooled["support_status"] == "OK", pooled
    assert pooled["bootstrap"]["n_valid_boot"] >= 950 and pooled["claim_status"].startswith(("KILL", "DIRECTION"))
    assert set(pooled["within_cell_min_dcf"]) == {"clean", "mp3", "enc", "tan"}
    print(f"PASS tandem: INCONCLUSIVE when sparse; exact quads contrast={pooled['normalized_cost_contrast']:.4f} "
          f"ci=[{pooled['bootstrap']['ci95_low']:.4f}, {pooled['bootstrap']['ci95_high']:.4f}] claim={pooled['claim_status']}")


def test_cli_errors(tmp):
    for argv in (["--mode", "controls", "--out-json", str(tmp / "x.json")],
                 ["--mode", "pilot_gate", "--out-json", str(tmp / "x.json")]):
        try:
            ad.main(argv)
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError("expected argparse failure")
    bad = tmp / "nan.parquet"
    roots = make_roots(40, 8, 2)
    frame = controls_frame(roots)
    frame.loc[0, "blended"] = np.nan
    frame.to_parquet(bad, index=False)
    try:
        ad.load_scored_frame(bad, ad.load_dev_split(tmp / "split.json"))
    except ValueError:
        pass
    else:
        raise AssertionError("NaN scores must be rejected")
    print("PASS CLI argument errors and NaN score rejection")


# ------------------------------------------------------------------ pilot gate
PILOT_CONDS = ("clean", "C04", "C07", "C08", "C10", "C11_proxy", "dac", "mimi")


def pilot_pair(roots, *, clean_treat=1.6, rir_treat=1.5, held_treat=1.5, pilot_treat=2.2, drop=()):
    """Control mu per condition vs treatment mu; treatment shares the control noise so deltas are paired."""
    control, treat = [], []
    for cond in PILOT_CONDS:
        if cond in drop:
            continue
        c_mu, t_mu = {"clean": (1.6, clean_treat), "C11_proxy": (1.5, rir_treat), "dac": (1.5, held_treat),
                      "mimi": (1.5, held_treat)}.get(cond, (1.0, pilot_treat))
        control.append(view_frame(roots, cond, score(roots, cond, c_mu, extra=0.5)))
        treat.append(view_frame(roots, cond, score(roots, cond, t_mu, extra=0.5)))
    return pd.concat(control, ignore_index=True), pd.concat(treat, ignore_index=True)


def run_pilot(tmp, tag, roots, frames, *, ctrl_exposure=None, treat_exposure=None, with_history=True):
    paths = {name: tmp / f"{tag}_{name}" for name in ("c.parquet", "t.parquet", "ce.json", "te.json", "ch.json", "th.json", "out.json")}
    frames[0].to_parquet(paths["c.parquet"], index=False)
    frames[1].to_parquet(paths["t.parquet"], index=False)
    paths["ce.json"].write_text(json.dumps(ctrl_exposure or exposure()))
    paths["te.json"].write_text(json.dumps(treat_exposure or exposure(gpu=0.42)))
    argv = ["--mode", "pilot_gate", "--dev-split-json", str(tmp / "pilot_split.json"),
            "--control-utt-parquet", str(paths["c.parquet"]), "--treatment-utt-parquet", str(paths["t.parquet"]),
            "--control-exposure-json", str(paths["ce.json"]), "--treatment-exposure-json", str(paths["te.json"]),
            "--out-json", str(paths["out.json"])]
    if with_history:
        paths["ch.json"].write_text(json.dumps(history()))
        paths["th.json"].write_text(json.dumps(history(0.45)))
        argv += ["--control-history-json", str(paths["ch.json"]), "--treatment-history-json", str(paths["th.json"])]
    started = time.perf_counter()
    code = ad.main(argv)
    report = strict_json(paths["out.json"])
    print(f"   [{tag}] exit={code} decision={report['decision']} failed={report['failed_checks']} "
          f"errors={report['errors']} ({time.perf_counter() - started:.0f}s)")
    return code, report


def test_pilot_gate(tmp):
    roots = make_roots(50, 10, 3, seed=11)
    write_split(tmp / "pilot_split.json", roots)

    code, go = run_pilot(tmp, "go", roots, pilot_pair(roots))
    assert code == 0 and go["decision"] == "GO" and go["errors"] == [] and go["failed_checks"] == [], go["failed_checks"]
    gate = go["gate"]
    assert gate["macro_ci95_high"] < 0 and gate["n_valid_draws"] >= 950 and gate["clean_delta"] == 0.0
    assert gate["rir_condition"] == "C11_proxy" and gate["held_out_conditions"] == ["dac", "mimi"] and gate["held_out_pass"]
    assert set(go["held_out_per_codec_delta"]) == {"dac", "mimi"} and set(go["per_condition_paired"]) >= {"C04", "dac", "mimi", "clean"}
    assert go["per_condition_paired"]["C04"]["delta_ci95_high"] < 0
    assert go["partition_breakdown"]["ckpt"]["status"] == "INCONCLUSIVE"  # 10 speakers < 30 per class
    assert "gate_pass" in go["partition_breakdown"]["cal"]
    assert go["exposure_parity"]["checks"]["fir_epoch_reached_and_active"] and go["dev_split"]["sha256"]
    print("PASS pilot gate: GO when treatment wins C04/C07/C08/C10 and clean/RIR/DAC/Mimi/exposure pass")

    code, bad = run_pilot(tmp, "clean", roots, pilot_pair(roots, clean_treat=0.9))
    assert bad["decision"] == "NO_GO" and "clean_guard" in bad["failed_checks"] and bad["gate"]["clean_delta"] > 0.0015
    code, bad = run_pilot(tmp, "held", roots, pilot_pair(roots, held_treat=0.6))
    assert bad["decision"] == "NO_GO" and "held_out_macro_non_regression" in bad["failed_checks"]
    assert all(v > 0 for v in bad["held_out_per_codec_delta"].values())
    code, bad = run_pilot(tmp, "io", roots, pilot_pair(roots), treat_exposure=exposure(io=1))
    assert bad["decision"] == "NO_GO" and "exposure.io_error_free" in bad["failed_checks"]
    code, bad = run_pilot(tmp, "noheld", roots, pilot_pair(roots, drop=("dac", "mimi")))
    assert bad["decision"] == "NO_GO" and "required_held_out_cells_present" in bad["failed_checks"]
    code, bad = run_pilot(tmp, "rir", roots, pilot_pair(roots, rir_treat=0.8))
    assert bad["decision"] == "NO_GO" and "rir_guard" in bad["failed_checks"] and not bad["rir_checks"]["C11_proxy"]["pass"]
    code, bad = run_pilot(tmp, "nowin", roots, pilot_pair(roots, pilot_treat=1.0))
    assert bad["decision"] == "NO_GO" and "macro_ci_high_below_zero" in bad["failed_checks"]
    code, bad = run_pilot(tmp, "missing", roots, pilot_pair(roots, drop=("C10",)))
    assert code == 2 and bad["decision"] == "NO_GO" and any("Missing paired pilot condition" in e for e in bad["errors"])
    print("PASS pilot gate: NO_GO on clean regression, DAC/Mimi regression, io errors, missing held-out, RIR miss, "
          "no macro win and a missing required codec cell")


def main():
    started = time.perf_counter()
    test_cost_weights_match_act_dcf()
    test_paired_delta_equals_act_dcf_difference()
    test_exact_quad_matches_repo_tandem()
    test_match_pairs_without_replacement()
    test_exposure_and_history_checks()
    with tempfile.TemporaryDirectory(prefix="v15_analysis_smoke_") as name:
        tmp = Path(name)
        roots = test_controls_cli_one_view_per_root(tmp)
        test_controls_tandem_inconclusive_and_exact(tmp, roots)
        test_cli_errors(tmp)
        test_pilot_gate(tmp)
    print(f"ALL PASS ({time.perf_counter() - started:.0f}s)")


if __name__ == "__main__":
    main()
