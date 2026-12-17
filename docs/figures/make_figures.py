"""Export the result tables and draw the figures used in the documentation.

Two stages, kept separate so the figures only ever read ``results/``:

    python docs/figures/make_figures.py --export-results --facts <facts_dir>
    python docs/figures/make_figures.py

``--export-results`` copies an explicit allowlist of values out of the curated fact files
(``facts.json`` and ``facts_tables.json``) into ``results/``. Nothing is dumped wholesale: the fact
files carry local file paths and account identifiers that must not ship, and the script asserts that
none of the written files contain them. The figure stage reads ``results/*.json|csv`` only.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGDIR = Path(__file__).resolve().parent

# Fixed per-system colours across every figure (harmonised editorial Cobalt + Vermilion, high CVD contrast).
C_V14 = "#1e3799"
C_V16 = "#d9342e"
C_PASS = "#0f766e"
C_OTHER = "#64748b"
C_GRID = "#e2e2df"
C_TEXT = "#141416"
C_TEXT2 = "#58554f"
C_BG = "#ffffff"
C_PANEL = "#faf9f6"

# Built from fragments so that this file itself carries none of the strings it forbids.
_FORBIDDEN = ["/Vol" + "umes", "/Us" + "ers", "kag" + "gle\\.com", "many" + "akaistha", "many" + "atest", "@" + "gmail", "wandb" + "\\.ai"]
LEAK = re.compile("|".join(_FORBIDDEN))
_OLD_WORD = "ro" + "bust"  # legacy wording in the fact files, renamed on export


# --------------------------------------------------------------------------- export


def q(x, dp: int) -> float:
    """Round half up on the decimal repr, so a tie such as 0.259025 is not decided by binary floats."""
    return float(Decimal(str(x)).quantize(Decimal(1).scaleb(-dp), rounding=ROUND_HALF_UP))


def qs(x, dp: int) -> str:
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-dp), rounding=ROUND_HALF_UP))


def export(facts_dir: Path) -> None:
    facts = {f["key"]: f for f in json.loads((facts_dir / "facts.json").read_text())}
    tables = json.loads((facts_dir / "facts_tables.json").read_text())

    def v(key):
        return facts[key]["value"]

    RESULTS.mkdir(exist_ok=True)
    written: list[Path] = []

    def dump(name: str, obj) -> None:
        p = RESULTS / name
        p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(p)

    # ---- headline.json
    panels = {}
    for pk, fk, label in (("eval_18k", "eval_18k", "eval_18k"), ("f1", "f1", "F1"), ("itw", "itw", "In-the-Wild")):
        sysd = {}
        for sysname, prefix in (("V14", "v14"), ("V16", "v16")):
            sysd[sysname] = {
                "min_dcf": v(f"{prefix}.{fk}.min_dcf"),
                "eer_percent": q(v(f"{prefix}.{fk}.eer"), 3),
                "act_dcf": v(f"{prefix}.{fk}.act_dcf"),
                "cllr": v(f"{prefix}.{fk}.cllr"),
                "cllr_min": v(f"{prefix}.{fk}.cllr_min"),
                "spoof_acceptance_at_frozen_threshold_percent": v(f"{prefix}.{fk}.spoof_acceptance_at_frozen_threshold"),
            }
        entry = {
            "label": label,
            "n_utterances": v(f"v14.{fk}.n_utterances"),
            "n_speakers": v(f"v14.{fk}.n_speakers"),
            "n_bona_fide": v(f"v14.{fk}.n_bona_fide"),
            "n_spoof": v(f"v14.{fk}.n_spoof"),
            "systems": sysd,
            "bootstrap": {
                "n_boot": v(f"v16.{fk}.bootstrap.n_boot"),
                "n_valid_boot": v(f"v16.{fk}.bootstrap.n_valid_boot"),
                "seed": v(f"v16.{fk}.bootstrap.seed"),
                "delta_point": v(f"v16.{fk}.bootstrap.point_delta_cand_minus_base"),
                "delta_ci95_low": v(f"v16.{fk}.bootstrap.delta_ci95_low"),
                "delta_ci95_high": v(f"v16.{fk}.bootstrap.delta_ci95_high"),
                "p_cand_better": v(f"v16.{fk}.bootstrap.p_cand_better"),
            },
            "verdict": v(f"v16.{fk}.verdict"),
            "primary_pass": v(f"v16.{fk}.primary_pass"),
            "eer_no_regression_pass": v(f"v16.{fk}.eer_no_regression_pass"),
            "relative_change_min_dcf_percent": v(f"v16.{fk}.relative_change_min_dcf_pct"),
        }
        if fk in ("eval_18k", "f1"):
            entry["subgroup_point_failures_1p10x"] = v(f"v16.{fk}.subgroups.point_failures")
        panels[pk] = entry
    headline = {
        "description": "Sealed confirmation of the V16 candidate against the V14 champion. Candidate minus baseline; lower is better.",
        "decision": v("v16.summary.decision"),
        "cost_parameters": {"pi_spoof": 0.05, "c_miss": 1.0, "c_fa": 10.0, "normaliser": 0.5},
        "frozen_threshold_llr": v("v16.calibrator.frozen_threshold"),
        "frozen_threshold_expression": "ln((1 - 0.05) * 1 / (0.05 * 10)) = ln(1.9)",
        "subgroup_relative_margin": v("v16.subgroup_rel_margin"),
        "panels": panels,
        "v14_baseline_provenance": {
            "eval_18k": "archived Stage 5 score file of the separate-backbone deployment, replayed exactly",
            "f1": "reference run with the shared_xlsr_trio_fp16 deployment variant",
            "itw": "reference run with the shared_xlsr_trio_fp16 deployment variant",
        },
        "integrity": {
            "f2_reserve_untouched_flag": v("v16.integrity.f2_reserve_untouched"),
            "f2_manifest_sha256_preregistered": v("v16.integrity.f2_manifest_sha256"),
            "all_downloads_sha_verified": v("v16.integrity.all_downloads_sha_verified"),
            "all_io_errors_zero": v("v16.integrity.all_io_errors_zero"),
            "all_nonfinite_zero": v("v16.integrity.all_nonfinite_zero"),
            "stage5_replay_pass": v("v16.integrity.stage5_replay_pass"),
        },
    }
    dump("headline.json", headline)

    # ---- per-codec CSV (round half up from the table raws; C04/C07 cross-checked against facts)
    rows = []
    for panel in ("eval_18k", "f1"):
        for r in tables["per_codec_min_dcf"]["panels"][panel]["rows"]:
            rows.append(
                {
                    "panel": panel,
                    "codec": r["codec"],
                    "n_bona_fide": r["n_real"],
                    "n_spoof": r["n_spoof"],
                    "v14_min_dcf": qs(r["v14_min_dcf"], 5),
                    "v16_min_dcf": qs(r["v16_min_dcf"], 5),
                    "ratio_v16_over_v14": qs(r["ratio_v16_over_v14"], 4),
                    "relative_change_percent": qs(r["relative_change_pct"], 1),
                    "exceeds_1p10x": str(bool(r["exceeds_1p10x"])).lower(),
                    "v14_act_dcf": qs(r["v14_act_dcf"], 5),
                    "v16_act_dcf": qs(r["v16_act_dcf"], 5),
                }
            )
    for row in rows:
        for panel, codec in (("eval_18k", "C04"), ("eval_18k", "C07"), ("f1", "C04"), ("f1", "C07")):
            if row["panel"] == panel and row["codec"] == codec:
                base = f"codec.{panel}.{codec}"
                assert float(row["v14_min_dcf"]) == v(f"{base}.v14_min_dcf"), (panel, codec, "v14")
                assert float(row["v16_min_dcf"]) == v(f"{base}.v16_min_dcf"), (panel, codec, "v16")
                assert float(row["relative_change_percent"]) == v(f"{base}.relative_change_pct"), (panel, codec, "rel")
    p = RESULTS / "per_codec_min_dcf.csv"
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    written.append(p)

    # ---- per-family CSV
    fam_rows = []
    for fam in tables["per_family_min_dcf_eval_18k"]["rows"]:
        fam_rows.append(
            {
                "panel": "eval_18k",
                "family": fam["family"],
                "n_spoof": fam["n_spoof"],
                "v14_min_dcf": qs(fam["v14_min_dcf"], 5),
                "v16_min_dcf": qs(fam["v16_min_dcf"], 5),
                "ratio_v16_over_v14": qs(fam["ratio"], 4),
            }
        )
    for fam in ("ADVERSARIAL", "CLONE", "TTS", "VC"):
        f1_ratio = v(f"family.f1.{fam}.ratio_v16_over_v14")
        fam_rows.append(
            {
                "panel": "f1", "family": fam, "n_spoof": "", "v14_min_dcf": "", "v16_min_dcf": "",
                "ratio_v16_over_v14": qs(f1_ratio, 4),
            }
        )
    p = RESULTS / "per_family_min_dcf.csv"
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fam_rows[0]))
        w.writeheader()
        w.writerows(fam_rows)
    written.append(p)

    # ---- deploy bench (matched protocol rows plus the Stage 5 per-member rows, kept apart)
    sp = tables["deploy_bench"]["same_protocol_statistics"]
    matched = []
    for name, variant, key, shipped in (
        ("V14 trio (separate XLS-R x2 + WavLM)", "default_trio_fp16", "v14_protocol_v15bench.default_trio_fp16", "frozen champion"),
        ("V16 candidate (shared WavLM + XLS-R)", "shared_wavlm_trio_fp16", "v16.deploy", "locked candidate"),
        ("Shared-XLS-R trio", "shared_xlsr_trio_fp16", "v14_protocol_v15bench.shared_xlsr_trio_fp16", "bench variant, not shipped"),
        ("WavLM + AASIST duo", "duo_fp16", "v14_protocol_v15bench.duo_fp16", "bench variant, not shipped"),
    ):
        gib_key = f"{key}.peak_allocated_gib"
        matched.append(
            {
                "system": name,
                "variant": variant,
                "status": shipped,
                "p95_ms": v(f"{key}.p95_ms"),
                "median_of_run_p95_ms": v(f"{key}.median_run_p95_ms"),
                "mean_ms": v(f"{key}.mean_ms"),
                "peak_allocated_gb_decimal": v(f"{key}.peak_allocated_gb_dec"),
                "peak_allocated_gib": v(gib_key),
                "passes_release_gate": v(f"{key}.passes_release_gate"),
            }
        )
    members = []
    for m, label in (
        ("v14-w2-wavlmlarge-mhfa", "WavLM-Large + MHFA-Disp"),
        ("v14-w2-xlsr-aasist", "XLS-R-300M + SLS-AASIST"),
        ("v14-w3-xlsr-nes2net-hard", "XLS-R-300M + Nes2Net-X"),
    ):
        members.append(
            {
                "member": label,
                "mean_ms": v(f"v14.latency.member.{m}.mean_ms"),
                "p95_ms": v(f"v14.latency.member.{m}.p95_ms"),
                "peak_vram_gib": v(f"v14.latency.member.{m}.peak_vram_gib"),
            }
        )
    deploy = {
        "gpu": "NVIDIA Tesla T4, FP16",
        "gates": {"latency_limit_ms": v("v16.deploy.latency_limit_ms"), "vram_limit_gb_decimal": v("v16.deploy.vram_limit_gb_dec")},
        "matched_protocol": {
            "description": "Same 50-clip manifest (identical SHA-256), 5 runs x 50 clips, FLAC decode excluded. p95 is the maximum over the 5 per-run p95 values.",
            "manifest_sha256": tables["deploy_bench"]["manifest_sha256_v16"],
            "same_manifest": bool(v("deploy.same_manifest_v15_v16")),
            "n_runs": v("v16.deploy.n_runs"),
            "clips_per_run": v("v16.deploy.clips_per_run"),
            "flac_decode_p95_ms_excluded": v("v16.deploy.flac_decode_p95_ms"),
            "v16_peak_reserved_gb_decimal": v("v16.deploy.peak_reserved_gb_dec"),
            "rows": matched,
            "per_run_p95_ms": {
                "V14 trio": sp["v14_trio_v15_bench"]["per_run_p95_ms"],
                "V16 candidate": sp["v16_locked_v16_bench"]["per_run_p95_ms"],
            },
        },
        "stage5_per_member": {
            "description": "V14 Stage 5 protocol: one member at a time, random-noise 4 s input, mean and p95 over 50 passes. Not comparable to the matched protocol.",
            "members": members,
            "sum_of_member_means_ms": v("v14.latency.total_ensemble_mean_ms"),
            "sum_of_member_p95_ms": v("v14.latency.sum_of_member_p95_ms"),
            "max_member_peak_gib": v("v14.vram.max_member_peak_gib"),
            "max_member_peak_gb_decimal": v("v14.vram.max_member_peak_gb_decimal"),
        },
    }
    dump("deploy_bench.json", deploy)

    # ---- evolution curve (decision labels come from the project's experiment ledger and READMEs)
    decisions = {
        "V6": "superseded", "V7": "superseded", "V8": "superseded", "V9": "KEEP (complementary member)",
        "V10": "NO_KEEP", "V11": "NO_KEEP", "V12": "KEEP (ensemble member)", "V13": "superseded by V14",
        "V14": "KEEP (champion)", "V15": "NO_KEEP", "V16": "NO_KEEP as replacement",
    }
    evo = []
    for r in tables["evolution_curve"]["rows"]:
        if r["value"] is None:
            continue
        if r["unit"] == "fraction":
            shown = qs(r["value"], 5)
        else:
            dp = 3 if (r["comparable_group"] == "eval_18k_eer" and r["version"] != "V8") else 2
            shown = qs(r["value"], dp)
        group = r["comparable_group"].replace(f"dev_{_OLD_WORD}_selection", "dev_selection_score")
        metric = r["metric"].replace(f"{_OLD_WORD} selection", "selection score")
        note = re.sub(r"src/v\d+/README\.md", "the project's version notes", r["note"].replace(f"{_OLD_WORD} selection", "selection score"))
        evo.append(
            {
                "version": r["version"],
                "value_display": shown,
                "comparable_group": group,
                "metric": metric,
                "panel": r["panel"],
                "unit": r["unit"],
                "value": r["value"],
                "decision": decisions.get(r["version"], ""),
                "note": note,
            }
        )
    p = RESULTS / "evolution.csv"
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(evo[0]))
        w.writeheader()
        w.writerows(evo)
    written.append(p)

    # ---- calibrators, members, locks
    dump(
        "frozen_artifacts.json",
        {
            "frozen_threshold_llr": v("v14.calibrator.optimal_threshold"),
            "v14_calibrator": {
                "method": v("v14.calibrator.method"),
                "ridge_lambda": v("v14.calibrator.ridge_lambda"),
                "recalib_lambda": v("v14.calibrator.recalib_lambda"),
                "recalib_scale": v("v14.calibrator.recalib_scale"),
                "llr_prior_calibration_parameter": v("v14.calibrator.llr_prior"),
                "sha256": v("v14.calibrator.sha256_file_bytes"),
                "member_weights": {
                    "WavLM-Large + MHFA-Disp": v("v14.member.v14-w2-wavlmlarge-mhfa.weight"),
                    "XLS-R-300M + SLS-AASIST": v("v14.member.v14-w2-xlsr-aasist.weight"),
                    "XLS-R-300M + Nes2Net-X": v("v14.member.v14-w3-xlsr-nes2net-hard.weight"),
                },
            },
            "v16_calibrator": {
                "method": v("v16.calibrator.method"),
                "ridge_lambda": v("v16.calibrator.ridge_lambda"),
                "moe_shrinkage": v("v16.calibrator.moe_shrinkage"),
                "softmin_beta": v("v16.calibrator.softmin_beta"),
                "router_features": v("v16.calibrator.router_features"),
                "router_groups": v("v16.calibrator.router_groups"),
                "sha256": v("v16.calibrator.sha256"),
            },
            "v16_candidate_lock": {
                "experiment": v("v16.lock.exp_id"),
                "deploy_variant": v("v16.lock.deploy_variant"),
                "sha256": v("v16.lock.sha256_file_bytes"),
                "shared_wavlm_base_sha256": v("v16.deploy.shared_base_sha256"),
                "fused_fp16_max_abs_diff": v("v16.deploy.fused_fp16_max_abs_diff"),
            },
            "f2_reserve_manifest_sha256_preregistered": v("v16.f2.manifest_sha256_preregistered_v15"),
            "v16_candidate_score_file_sha256": {
                k: val["sha256_recorded"] for k, val in v("v16.phase4.candidate_score_files").items()
            },
            "deploy_bench_manifest_sha256": tables["deploy_bench"]["manifest_sha256_v16"],
            "encodec_24khz_checkpoint_sha256": tables["codec_provenance"]["encodec_24khz_v15"]["sha256"],
            "mimi_revision": tables["codec_provenance"]["mimi_held_out"]["revision"],
            "members": {
                "v14-w2-wavlmlarge-mhfa": {
                    "arch": v("v14.member.v14-w2-wavlmlarge-mhfa.arch"),
                    "backbone": v("v14.member.v14-w2-wavlmlarge-mhfa.backbone"),
                    "sha256": v("v14.member.v14-w2-wavlmlarge-mhfa.ckpt_sha256"),
                    "mil_alpha": v("v14.member.v14-w2-wavlmlarge-mhfa.mil_alpha"),
                    "eval_18k_min_dcf_alone": v("v14.member.v14-w2-wavlmlarge-mhfa.eval_18k.min_dcf"),
                    "eval_18k_eer_percent_alone": v("v14.member.v14-w2-wavlmlarge-mhfa.eval_18k.eer"),
                },
                "v14-w2-xlsr-aasist": {
                    "arch": v("v14.member.v14-w2-xlsr-aasist.arch"),
                    "backbone": v("v14.member.v14-w2-xlsr-aasist.backbone"),
                    "sha256": v("v14.member.v14-w2-xlsr-aasist.ckpt_sha256"),
                    "mil_alpha": v("v14.member.v14-w2-xlsr-aasist.mil_alpha"),
                    "eval_18k_min_dcf_alone": v("v14.member.v14-w2-xlsr-aasist.eval_18k.min_dcf"),
                    "eval_18k_eer_percent_alone": v("v14.member.v14-w2-xlsr-aasist.eval_18k.eer"),
                },
                "v14-w3-xlsr-nes2net-hard": {
                    "arch": v("v14.member.v14-w3-xlsr-nes2net-hard.arch"),
                    "backbone": v("v14.member.v14-w3-xlsr-nes2net-hard.backbone"),
                    "sha256": v("v14.member.v14-w3-xlsr-nes2net-hard.ckpt_sha256"),
                    "mil_alpha": v("v14.member.v14-w3-xlsr-nes2net-hard.mil_alpha"),
                    "eval_18k_min_dcf_alone": v("v14.member.v14-w3-xlsr-nes2net-hard.eval_18k.min_dcf"),
                    "eval_18k_eer_percent_alone": v("v14.member.v14-w3-xlsr-nes2net-hard.eval_18k.eer"),
                },
                "v16-w3-wavlmlarge-pcl2w3-ft": {
                    "sha256": v("v16.member.v16-w3-wavlmlarge-pcl2w3-ft.sha256"),
                    "mil_alpha": v("v16.member.v16-w3-wavlmlarge-pcl2w3-ft.mil_alpha"),
                },
                "v16-w5-soup-aasist-v14-w4ep2-a30": {
                    "sha256": v("v16.member.v16-w5-soup-aasist-v14-w4ep2-a30.sha256"),
                    "mil_alpha": v("v16.member.v16-w5-soup-aasist-v14-w4ep2-a30.mil_alpha"),
                },
            },
        },
    )

    # ---- codec banks (counts and verification status only)
    banks = []
    for b in tables["codec_banks"]["banks"]:
        banks.append(
            {
                "bank": b["bank"],
                "status": b["status"],
                "rows": b.get("rows_hashed"),
                "family_counts": b.get("family_counts"),
                "sealed_overlap": b.get("sealed_overlap"),
                "banned_codecs": b.get("banned_codecs"),
                "decoded_samples_checked": b.get("decoded_checked"),
                "class_symmetry_required": b.get("class_symmetry_required"),
            }
        )
    prov = tables["codec_provenance"]
    dump(
        "codec_banks.json",
        {
            "banks": banks,
            "eval_codec_family_names": prov["asvspoof5_eval_codec_family_names"]["value"],
            "expected_encoders": prov["expected_ffmpeg_or_model_encoders"]["value"],
            "banned_train_codecs": prov["banned_train_codecs"]["value"],
            "banned_external_generators": prov["banned_external_generators"]["value"],
            "c11_v2_submodes": prov["v16_c11v2_bank"]["submodes"],
            "neural_codec_bank": {
                "encodec_48khz_bandwidths_kbps": prov["v16_neural_codec_bank"]["encodec_bandwidths_kbps"],
                "speechtokenizer_nq": prov["v16_neural_codec_bank"]["speechtokenizer_nq"],
                "family_counts": prov["v16_neural_codec_bank"]["family_counts"],
            },
        },
    )

    # ---- bootstrap protocol
    bm = tables["bootstrap_methodology"]
    dump(
        "bootstrap_protocol.json",
        {
            "n_boot": v("bootstrap.n_boot"),
            "seed": v("bootstrap.seed"),
            "min_valid_draws": v("bootstrap.min_valid_draws"),
            "paired": bm["paired"],
            "clustering_unit": bm["clustering_unit"],
            "ci": bm["ci"],
            "statistic": "delta = minDCF(candidate) - minDCF(baseline), threshold re-optimised on every resample for both systems",
            "p_cand_better_definition": bm["field_definition"],
            "caveats": bm["caveats"],
        },
    )

    # ---- single-member / ensemble ablation and the small dev-panel comparison
    dump(
        "dev_panels.json",
        {
            "calibration_panel": {
                "description": "Speaker-disjoint development calibration panel, 9,008 utterances, 585 speakers",
                "v14_min_dcf": next(r["value"] for r in tables["evolution_curve"]["rows"] if r["version"] == "V14" and r["comparable_group"] == "dev_cal_9008_min_dcf"),
                "v16_min_dcf": next(r["value"] for r in tables["evolution_curve"]["rows"] if r["version"] == "V16" and r["comparable_group"] == "dev_cal_9008_min_dcf"),
            },
            "per_panel_caveats": tables["panel_caveats"],
        },
    )

    for p in written:
        text = p.read_text(encoding="utf-8")
        m = LEAK.search(text)
        assert m is None, f"{p.name} contains a forbidden string: {m.group(0)}"
    print("wrote", ", ".join(p.name for p in written))


# --------------------------------------------------------------------------- figures


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.edgecolor": "#c7c3b8",
            "axes.labelcolor": C_TEXT,
            "xtick.color": C_TEXT2,
            "ytick.color": C_TEXT2,
            "text.color": C_TEXT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": C_GRID,
            "grid.linewidth": 0.65,
            "axes.axisbelow": True,
            "axes.titleweight": "bold",
            "svg.fonttype": "none",
            "svg.hashsalt": "rvsd-report",
            "figure.facecolor": C_BG,
            "axes.facecolor": C_PANEL,
            "savefig.facecolor": C_BG,
        }
    )
    return plt


def _save(fig, name: str) -> None:
    for ext in ("png", "svg"):
        metadata = {"Software": "Matplotlib"} if ext == "png" else {"Date": None}
        fig.savefig(FIGDIR / f"{name}.{ext}", dpi=220, bbox_inches="tight", metadata=metadata)
    print("saved", name)


def _read_csv(name: str):
    with (RESULTS / name).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fig_per_codec() -> None:
    plt = _mpl()
    rows = _read_csv("per_codec_min_dcf.csv")
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 6.6), sharey=True)
    titles = {
        "eval_18k": "A. eval_18k (18,000 utterances · 737 speakers · held-out-informed)",
        "f1": "B. F1 (24,000 utterances · 737 speakers · sealed confirmation)",
    }
    for ax, panel in zip(axes, ("eval_18k", "f1")):
        sub = [r for r in rows if r["panel"] == panel]
        n = len(sub)
        w = 0.36
        # Shade neural-codec / tandem hard conditions (C04 index 4, C07 index 7)
        for hi_idx in (4, 7):
            ax.axvspan(hi_idx - 0.48, hi_idx + 0.48, color=C_V16, alpha=0.055, zorder=0)
        for i, r in enumerate(sub):
            v14 = float(r["v14_min_dcf"])
            v16 = float(r["v16_min_dcf"])
            ax.bar(i - w / 2 - 0.015, v14, w, color=C_V14, label="V14 (champion)" if i == 0 else None, zorder=3)
            ax.bar(i + w / 2 + 0.015, v16, w, color=C_V16, label="V16 (candidate)" if i == 0 else None, zorder=3)
            rel = float(r["relative_change_percent"])
            if r["codec"] in ("C04", "C07") or r["exceeds_1p10x"] == "true":
                col = C_PASS if rel < -5.0 else (C_V16 if r["exceeds_1p10x"] == "true" else C_TEXT2)
                ax.annotate(
                    f"{rel:+.1f}%",
                    (i, max(v14, v16) + 0.0045),
                    ha="center",
                    fontsize=7.6,
                    weight="bold",
                    color=col,
                    family="monospace",
                )
        labels = [
            ("*" if r["exceeds_1p10x"] == "true" else "") + ("Raw" if r["codec"] == "uncompressed" else r["codec"])
            for r in sub
        ]
        ax.set_xticks(range(n), labels, rotation=0)
        ax.set_ylabel("minDCF (lower is better)")
        ax.set_title(titles[panel], loc="left", fontsize=9.8, pad=8)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 0.175)
    axes[0].legend(frameon=False, loc="upper left", ncol=2, fontsize=8.8)
    axes[1].set_xlabel("Codec condition  (* = V16 exceeds 1.10× V14 gate margin; shaded = EnCodec neural/tandem C04, C07)")
    fig.tight_layout()
    _save(fig, "fig3_per_codec_min_dcf")
    plt.close(fig)


def fig_deploy() -> None:
    plt = _mpl()
    d = json.loads((RESULTS / "deploy_bench.json").read_text())
    gates = d["gates"]
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    ax.axvspan(100, gates["latency_limit_ms"], ymin=0, ymax=(gates["vram_limit_gb_decimal"] - 1.30) / (2.16 - 1.30),
               color=C_PASS, alpha=0.055, zorder=0)
    style = {
        "default_trio_fp16": (C_V14, "o", "V14 trio (frozen champion)\n176.65 ms · 2.0484 GB"),
        "shared_wavlm_trio_fp16": (C_V16, "s", "V16 candidate (shared WavLM)\n172.39 ms · 1.4488 GB"),
        "shared_xlsr_trio_fp16": (C_OTHER, "^", "Shared-XLS-R trio (bench only)"),
        "duo_fp16": (C_OTHER, "D", "WavLM + AASIST duo (bench only)"),
    }
    offsets = {
        "default_trio_fp16": (12, 4, "left"),
        "shared_wavlm_trio_fp16": (10, -22, "left"),
        "shared_xlsr_trio_fp16": (10, 10, "left"),
        "duo_fp16": (10, 6, "left"),
    }
    for r in d["matched_protocol"]["rows"]:
        color, marker, label = style[r["variant"]]
        y = r["peak_allocated_gb_decimal"]
        ax.plot([r["median_of_run_p95_ms"], r["p95_ms"]], [y, y], color=color, lw=2.4, alpha=0.75, solid_capstyle="round", zorder=2)
        ax.scatter([r["median_of_run_p95_ms"]], [y], s=22, color=color, zorder=3, alpha=0.7)
        hollow = r["variant"] in ("shared_xlsr_trio_fp16", "duo_fp16")
        ax.scatter(
            [r["p95_ms"]], [y], s=74, marker=marker,
            facecolor="white" if hollow else color, edgecolor=color, linewidth=1.8, zorder=4,
        )
        dx, dy, ha = offsets[r["variant"]]
        ax.annotate(label, (r["p95_ms"], y), textcoords="offset points", xytext=(dx, dy),
                    ha=ha, va="center", fontsize=8.3, color=C_TEXT)
    ax.axhline(gates["vram_limit_gb_decimal"], color=C_V16, ls="--", lw=1.1, zorder=2)
    ax.text(103, gates["vram_limit_gb_decimal"] + 0.015, "VRAM release gate: 2.0 GB", fontsize=8.3, color=C_V16, weight="bold", family="monospace")
    ax.axvline(gates["latency_limit_ms"], color=C_V16, ls="--", lw=1.1, zorder=2)
    ax.text(gates["latency_limit_ms"] - 2.5, 1.35, "Latency gate: 250 ms", fontsize=8.3, color=C_V16, ha="right", rotation=90, va="bottom", weight="bold", family="monospace")
    ax.text(104, 1.93, "PASS REGION", fontsize=8.0, color=C_PASS, weight="bold", family="monospace")
    ax.set_xlim(100, 262)
    ax.set_ylim(1.30, 2.16)
    ax.set_xlabel("p95 latency per 4 s clip (ms) · segment spans median-of-run p95 to max p95")
    ax.set_ylabel("Peak allocated GPU memory (GB, 10⁹ bytes)")
    ax.set_title("Matched T4 FP16 deployment benchmark (5 runs × 50 clips, FLAC decode excluded)", loc="left", fontsize=9.8, pad=10)
    fig.tight_layout()
    _save(fig, "fig5_latency_vs_vram")
    plt.close(fig)


def fig_calibration() -> None:
    plt = _mpl()
    h = json.loads((RESULTS / "headline.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.2))
    for ax, key in zip(axes, ("eval_18k", "f1", "itw")):
        p = h["panels"][key]
        for yi, (sysname, color, marker) in enumerate((("V14", C_V14, "o"), ("V16", C_V16, "s"))):
            m = p["systems"][sysname]
            lo, hi = m["min_dcf"], m["act_dcf"]
            gap = hi - lo
            ax.plot([lo, hi], [yi, yi], color=color, lw=2.4, alpha=0.85, zorder=2)
            ax.scatter([lo], [yi], s=56, color=color, marker=marker, zorder=3)
            ax.scatter([hi], [yi], s=56, facecolor="white", edgecolor=color, marker=marker, linewidth=1.9, zorder=4)
            ax.annotate(f"{lo:.4f}", (lo, yi), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=7.6, family="monospace")
            ax.annotate(f"{hi:.4f}", (hi, yi), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=7.6, family="monospace", color=color, weight="bold")
            ax.annotate(f"+{gap:.4f}", ((lo + hi) / 2, yi), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.2, color=C_TEXT2, family="monospace")
        ax.set_yticks([0, 1], ["V14", "V16"])
        ax.set_ylim(-0.75, 1.85)
        ax.set_title(f"{p['label']} ({p['n_utterances']:,} utt)", loc="left", fontsize=9.5, pad=6)
        xs = [p["systems"][s][k] for s in ("V14", "V16") for k in ("min_dcf", "act_dcf")]
        pad = (max(xs) - min(xs)) * 0.22
        ax.set_xlim(min(xs) - pad, max(xs) + pad)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Normalised DCF")
    axes[0].scatter([], [], s=52, color=C_TEXT2, label="minDCF (re-optimised threshold)")
    axes[0].scatter([], [], s=52, facecolor="white", edgecolor=C_TEXT2, linewidth=1.8, label="actDCF (frozen threshold ln 1.9)")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.09), fontsize=8.8)
    fig.tight_layout()
    _save(fig, "fig2_calibration_min_vs_act_dcf")
    plt.close(fig)


def fig_evolution() -> None:
    plt = _mpl()
    rows = _read_csv("evolution.csv")

    def group(g):
        return [r for r in rows if r["comparable_group"] == g]

    facets = [
        ("eval_18k_min_dcf", "eval_18k · minDCF", "minDCF"),
        ("eval_18k_eer", "eval_18k · EER (%)", "EER (%)"),
        ("dev_pooled_eer", "ASVspoof 5 dev A09–A16 · pooled EER", "EER (%)"),
        ("dev_selection_score", "dev A09–A16 · V9–V13 selection score\n(0.5 clean + 0.5 worst channel)", "selection score"),
        ("dev_12k_overall_min_dcf", "dev 12k codec bank · Nes2Net-X alone", "minDCF"),
        ("dev_cal_9008_min_dcf", "dev calibration panel · 9,008 utt / 585 spk", "minDCF"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 6.5))
    for ax, (g, title, ylabel) in zip(axes.ravel(), facets):
        data = group(g)
        xs = list(range(len(data)))
        ys = [float(r["value"]) for r in data]
        ax.plot(xs, ys, color="#c8c4ba", lw=1.4, zorder=1)
        for x, y, r in zip(xs, ys, data):
            color = C_V14 if r["version"] == "V14" else C_V16 if r["version"] == "V16" else C_OTHER
            hollow = r["decision"].startswith("NO_KEEP")
            ax.scatter(
                [x], [y], s=62, color="white" if hollow else color,
                edgecolor=color, linewidth=1.8, zorder=3,
                marker="s" if r["version"] == "V16" else "o",
            )
            ax.annotate(
                r["value_display"], (x, y), textcoords="offset points",
                xytext=(0, 9), ha="center", fontsize=7.7, family="monospace",
                weight="bold" if r["version"] in ("V14", "V16") else "normal",
                color=color if r["version"] in ("V14", "V16") else C_TEXT,
            )
        ax.set_xticks(xs, [r["version"] for r in data])
        ax.set_xlim(-0.55, len(data) - 0.45)
        lo, hi = min(ys), max(ys)
        pad = (hi - lo) * 0.28 or hi * 0.24
        ax.set_ylim(max(0, lo - pad), hi + pad)
        ax.set_title(title, loc="left", fontsize=9.0, pad=6)
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
    fig.text(
        0.5, -0.015,
        "Hollow markers = NO_KEEP. Each facet uses one metric on one panel and is not comparable across facets. V5 has no generalisation metric.",
        ha="center", fontsize=8.2, color=C_TEXT2,
    )
    fig.tight_layout()
    _save(fig, "fig4_evolution")
    plt.close(fig)


def fig_bootstrap() -> None:
    plt = _mpl()
    h = json.loads((RESULTS / "headline.json").read_text())
    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    keys = ["eval_18k", "f1", "itw"]
    ax.axvspan(-0.036, 0.0, color=C_PASS, alpha=0.06, zorder=0)
    ax.axvline(0, color=C_TEXT2, ls="--", lw=1.1, zorder=1)
    for i, k in enumerate(keys):
        b = h["panels"][k]["bootstrap"]
        verdict = h["panels"][k]["verdict"]
        col = C_PASS if verdict == "PASS" else C_V16
        y = len(keys) - 1 - i
        ax.plot([b["delta_ci95_low"], b["delta_ci95_high"]], [y, y], color=col, lw=2.8, solid_capstyle="round", zorder=2)
        ax.scatter([b["delta_point"]], [y], s=64, color=col, zorder=3, edgecolors="white", linewidths=1.0)
        ax.annotate(
            f"{b['delta_point']:+.5f}  [{b['delta_ci95_low']:+.5f}, {b['delta_ci95_high']:+.5f}]\n"
            f"p_cand_better = {b['p_cand_better']:.3f}  ·  {verdict}",
            (b["delta_ci95_high"], y),
            textcoords="offset points",
            xytext=(10, 0),
            fontsize=7.9,
            va="center",
            family="monospace",
            color=C_TEXT,
            bbox={"facecolor": C_PANEL, "edgecolor": "none", "pad": 1.6, "alpha": 0.92},
        )
    ax.set_yticks(range(len(keys)), [h["panels"][k]["label"] for k in reversed(keys)])
    ax.set_xlim(-0.034, 0.028)
    ax.set_ylim(-0.65, len(keys) - 0.35)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Δ minDCF = minDCF(V16) − minDCF(V14)  (1,000 paired speaker-clustered draws, seed 1337; < 0 favours V16)")
    ax.set_title("Sealed confirmation · paired speaker-clustered bootstrap 95% intervals", loc="left", fontsize=9.6, pad=8)
    fig.tight_layout()
    _save(fig, "fig1_bootstrap_delta")
    plt.close(fig)


def fig_calibrator_anatomy() -> None:
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    plt = _mpl()
    cal14 = json.loads((ROOT / "src/rvsd/configs/calibrators/stage4_calibrator_frozen.json").read_text())
    cal16 = json.loads((ROOT / "src/rvsd/configs/calibrators/stage6_v16_calibrator_frozen.json").read_text())
    router = cal16["router"]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Left: V16 5-group expert weights + intercepts
    ax = axes[0]
    groups = ["clean", "dsp_wb", "dsp_nb", "compound", "neural"]
    g_labels = ["clean", "dsp_wb", "dsp_nb", "compound", "neural"]
    feat_labels = ["WavLM-W3 (pcl2w3)", "WavLM-V14 (mhfa)", "XLS-R Soup (AASIST)", "softmin (β=1.5)"]
    feat_cols = [C_V16, C_V14, "#475569", C_PASS]
    x = np.arange(len(groups))
    w = 0.19
    for fi, (flab, fcol) in enumerate(zip(feat_labels, feat_cols)):
        vals = [router["group_weights"][g][fi] for g in groups]
        ax.bar(x + (fi - 1.5) * w, vals, w, color=fcol, label=flab, zorder=3)
    for gi, g in enumerate(groups):
        bval = router["group_biases"][g]
        ax.text(gi, 1.54, f"b={bval:.2f}", ha="center", va="bottom", fontsize=7.6, family="monospace",
                color=C_V16 if g == "neural" else C_TEXT2, weight="bold" if g == "neural" else "normal")
    ax.set_xticks(x, g_labels)
    ax.set_ylim(0, 1.92)
    ax.set_ylabel("Standardised feature weight")
    ax.set_title("A. V16 softmin_moe expert weights & biases", loc="left", fontsize=9.6, pad=10)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.0)
    ax.text(
        0.02, 0.96,
        f"V14 ridge ref: w=[{cal14['weights'][0]:.2f}, {cal14['weights'][1]:.2f}, {cal14['weights'][2]:.2f}], b={cal14['bias']:.2f}",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.5, family="monospace", color=C_V14,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#eef2ff", "edgecolor": "#c7d2fe", "linewidth": 0.7},
    )

    # Right: Multinomial router coefficient heatmap (5 groups x 7 features)
    ax = axes[1]
    class_order = router["classes"]
    coef_map = {c: router["coef"][i] for i, c in enumerate(class_order)}
    mat = np.array([coef_map[g] for g in groups], dtype=float)
    short_feats = ["rolloff85", "low 0–1k", "mid 1–4k", "high 4–8k", "clipping", "voicing", "ZCR"]
    cmap = LinearSegmentedColormap.from_list("router_div", [C_V14, "#f7f5ef", C_V16])
    ax.grid(False)
    ax.imshow(mat, cmap=cmap, norm=TwoSlopeNorm(vmin=-15.0, vcenter=0.0, vmax=8.5), aspect="auto")
    for x_sep in np.arange(-0.5, len(short_feats), 1.0):
        ax.axvline(x_sep, color="white", lw=1.2)
    for y_sep in np.arange(-0.5, len(groups), 1.0):
        ax.axhline(y_sep, color="white", lw=1.2)
    for (i, j), val in np.ndenumerate(mat):
        dark_cell = val < -5.5 or val > 4.5
        ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7.8, family="monospace",
                color="white" if dark_cell else C_TEXT, weight="bold" if abs(val) > 2.0 else "normal")
    ax.set_xticks(range(len(short_feats)), short_feats, rotation=22, ha="right")
    ax.set_yticks(range(len(groups)), g_labels)
    ax.tick_params(length=0, pad=6)
    ax.set_title("B. Multinomial router coefficients (7D quality → 5 channel groups)", loc="left", fontsize=9.6, pad=8)
    for sp in ax.spines.values():
        sp.set_visible(False)

    fig.tight_layout()
    _save(fig, "fig6_calibrator_anatomy")
    plt.close(fig)


def fig_codec_calibration_loss() -> None:
    plt = _mpl()
    rows = _read_csv("per_codec_min_dcf.csv")
    fig, axes = plt.subplots(2, 1, figsize=(9.8, 6.6), sharey=True)
    titles = {
        "eval_18k": "A. eval_18k · Per-codec minDCF (filled) vs. actDCF at frozen threshold (hollow)",
        "f1": "B. F1 · Per-codec minDCF (filled) vs. actDCF at frozen threshold (hollow)",
    }
    for ax, panel in zip(axes, ("eval_18k", "f1")):
        sub = [r for r in rows if r["panel"] == panel]
        for i, r in enumerate(sub):
            for off, sysname, col, mk in ((-0.16, "v14", C_V14, "o"), (0.16, "v16", C_V16, "s")):
                lo = float(r[f"{sysname}_min_dcf"])
                hi = float(r[f"{sysname}_act_dcf"])
                ax.plot([i + off, i + off], [lo, hi], color=col, lw=2.1, alpha=0.82, zorder=2)
                ax.scatter([i + off], [lo], color=col, marker=mk, s=36, zorder=3,
                           label=f"{sysname.upper()} minDCF" if i == 0 else None)
                ax.scatter([i + off], [hi], facecolor="white", edgecolor=col, marker=mk, s=36, lw=1.6, zorder=4,
                           label=f"{sysname.upper()} actDCF" if i == 0 else None)
        labels = ["Raw" if r["codec"] == "uncompressed" else r["codec"] for r in sub]
        ax.set_xticks(range(len(sub)), labels)
        ax.set_ylabel("Normalised DCF")
        ax.set_ylim(0, 0.205)
        ax.set_title(titles[panel], loc="left", fontsize=9.6, pad=8)
        ax.grid(axis="x", visible=False)
    axes[0].legend(frameon=False, loc="upper right", ncol=4, fontsize=8.3)
    axes[1].set_xlabel("Codec condition · vertical segment length = per-condition calibration loss (actDCF − minDCF)")
    fig.tight_layout()
    _save(fig, "fig7_codec_act_vs_min_dcf")
    plt.close(fig)


def fig_families_and_members() -> None:
    import numpy as np

    plt = _mpl()
    fam_rows = _read_csv("per_family_min_dcf.csv")
    art = json.loads((RESULTS / "frozen_artifacts.json").read_text())
    hl = json.loads((RESULTS / "headline.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # Left: Per-attack-family V16/V14 minDCF ratio on eval_18k vs F1
    ax = axes[0]
    families = ["ADVERSARIAL", "CLONE", "TTS", "VC"]
    r18 = {r["family"]: float(r["ratio_v16_over_v14"]) for r in fam_rows if r["panel"] == "eval_18k"}
    rf1 = {r["family"]: float(r["ratio_v16_over_v14"]) for r in fam_rows if r["panel"] == "f1"}
    y = np.arange(len(families))
    h = 0.34
    ax.axvspan(1.10, 1.24, color=C_V16, alpha=0.08, zorder=0)
    ax.axvline(1.00, color=C_TEXT2, ls="-", lw=1.0, zorder=1)
    ax.axvline(1.10, color=C_V16, ls="--", lw=1.1, zorder=2)
    vals18 = [r18[f] for f in families]
    valsf1 = [rf1[f] for f in families]
    ax.barh(y - h / 2, vals18, h, color=C_V14, label="eval_18k", zorder=3)
    ax.barh(y + h / 2, valsf1, h, color=C_V16, label="F1 (sealed)", zorder=3)
    for yi, (v1, v2) in enumerate(zip(vals18, valsf1)):
        ax.text(v1 + 0.006, yi - h / 2, f"{v1:.4f}×", va="center", fontsize=7.8, family="monospace", color=C_V14)
        ax.text(v2 + 0.006, yi + h / 2, f"{v2:.4f}×", va="center", fontsize=7.8, family="monospace",
                color=C_V16, weight="bold" if v2 > 1.10 else "normal")
    ax.text(1.106, -0.42, "1.10× gate", fontsize=7.8, color=C_V16, family="monospace", weight="bold", va="top")
    ax.set_yticks(y, families)
    ax.invert_yaxis()
    ax.set_ylim(3.6, -0.6)
    ax.set_xlim(0.85, 1.25)
    ax.set_xlabel("minDCF ratio V16 / V14  (< 1.0 favours V16)")
    ax.set_title("A. Attack-family ratios & TTS sign flip", loc="left", fontsize=9.6, pad=10)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.4)

    # Right: V14 single members vs V14 ensemble on eval_18k
    ax = axes[1]
    members = [
        ("SLS-AASIST\n(XLS-R, dev #1)", art["members"]["v14-w2-xlsr-aasist"]["eval_18k_min_dcf_alone"],
         art["members"]["v14-w2-xlsr-aasist"]["eval_18k_eer_percent_alone"], C_OTHER),
        ("MHFA-Disp\n(WavLM, dev #2)", art["members"]["v14-w2-wavlmlarge-mhfa"]["eval_18k_min_dcf_alone"],
         art["members"]["v14-w2-wavlmlarge-mhfa"]["eval_18k_eer_percent_alone"], C_OTHER),
        ("Nes2Net-X hard\n(XLS-R, dev #3)", art["members"]["v14-w3-xlsr-nes2net-hard"]["eval_18k_min_dcf_alone"],
         art["members"]["v14-w3-xlsr-nes2net-hard"]["eval_18k_eer_percent_alone"], C_PASS),
        ("V14 Ensemble\n(BOSARIS ridge)", hl["panels"]["eval_18k"]["systems"]["V14"]["min_dcf"],
         hl["panels"]["eval_18k"]["systems"]["V14"]["eer_percent"], C_V14),
    ]
    ym = np.arange(len(members))
    ax.barh(ym, [m[1] for m in members], height=0.52, color=[m[3] for m in members], zorder=3)
    for yi, (_, dcf, eer_pct, col) in enumerate(members):
        ax.text(dcf + 0.0018, yi, f"minDCF {dcf:.5f} · EER {eer_pct:.3f}%", va="center", fontsize=7.9,
                family="monospace", color=C_TEXT, weight="bold" if yi >= 2 else "normal")
    ax.set_yticks(ym, [m[0] for m in members])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.118)
    ax.set_xlabel("eval_18k minDCF (lower is better)")
    ax.set_title("B. V14 members alone vs. ensemble (eval_18k)", loc="left", fontsize=9.6, pad=8)
    ax.grid(axis="y", visible=False)

    fig.tight_layout()
    _save(fig, "fig8_attack_families_and_members")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export-results", action="store_true", help="regenerate results/ from the curated fact files")
    ap.add_argument("--facts", default=None, help="directory holding facts.json and facts_tables.json (required with --export-results)")
    args = ap.parse_args()
    if args.export_results:
        if not args.facts:
            ap.error("--export-results requires --facts")
        export(Path(args.facts))
        return 0
    fig_per_codec()
    fig_deploy()
    fig_calibration()
    fig_evolution()
    fig_bootstrap()
    fig_calibrator_anatomy()
    fig_codec_calibration_loss()
    fig_families_and_members()
    return 0


if __name__ == "__main__":
    sys.exit(main())
