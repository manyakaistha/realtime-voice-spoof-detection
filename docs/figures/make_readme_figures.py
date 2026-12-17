"""Draw README charts from the archived results in Obsidian (dark) and Archival Paper (light) themes.

    python docs/figures/make_readme_figures.py

This script plots recorded measurements from ``results/``; it does not run models or benchmarks.
Each chart is emitted in ``_dark`` and ``_light`` PNG/SVG pairs for GitHub ``<picture>`` switching,
plus unsuffixed light PNG/SVG files for compatibility.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

THEMES = {
    "dark": {
        "bg": "#121213",
        "panel": "#18181b",
        "grid": "#2a2a30",
        "spine": "#3a3a42",
        "ink": "#f2f2f2",
        "muted": "#9e9ea4",
        "v14": "#60a5fa",
        "v16": "#e53b35",
        "pass": "#34d399",
        "neutral": "#71717a",
        "badge_v14_bg": "#17253d",
        "badge_v16_bg": "#341515",
        "badge_pass_bg": "#102d24",
        "heat_lo": "#3b82f6",
        "heat_mid": "#1e1e23",
        "heat_hi": "#e53b35",
    },
    "light": {
        "bg": "#f8f5ee",
        "panel": "#ffffff",
        "grid": "#e6e0d4",
        "spine": "#c8c0b0",
        "ink": "#141416",
        "muted": "#58554f",
        "v14": "#1e3799",
        "v16": "#d9342e",
        "pass": "#0f766e",
        "neutral": "#78746c",
        "badge_v14_bg": "#e8eefc",
        "badge_v16_bg": "#fdecec",
        "badge_pass_bg": "#e6f6f3",
        "heat_lo": "#1e3799",
        "heat_mid": "#f5f2ea",
        "heat_hi": "#d9342e",
    },
}


def _apply_theme(t: dict) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "text.color": t["ink"],
        "axes.labelcolor": t["muted"],
        "axes.edgecolor": t["spine"],
        "xtick.color": t["muted"],
        "ytick.color": t["muted"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.titleweight": "bold",
        "figure.facecolor": t["bg"],
        "axes.facecolor": t["panel"],
        "savefig.facecolor": t["bg"],
        "svg.hashsalt": "rvsd-readme",
    })


def _save(fig, name: str, theme: str, eyebrow: str, title: str, subtitle: str, footer: str, t: dict) -> None:
    fig.text(0.055, 0.958, eyebrow, fontsize=8.5, color=t["v16"], weight="bold", family="monospace")
    fig.text(0.055, 0.892, title, fontsize=19, color=t["ink"], weight="bold")
    fig.text(0.055, 0.828, subtitle, fontsize=10.5, color=t["muted"])
    fig.text(0.055, 0.025, footer, fontsize=8.5, color=t["muted"], family="monospace")
    for ext in ("png", "svg"):
        metadata = {"Software": "Matplotlib"} if ext == "png" else {"Date": None}
        fig.savefig(OUT / f"readme_{name}_{theme}.{ext}", dpi=180, metadata=metadata)
        if theme == "light":
            fig.savefig(OUT / f"readme_{name}.{ext}", dpi=180, metadata=metadata)
    plt.close(fig)


def draw_confirmation(theme: str, headline: dict) -> None:
    t = THEMES[theme]
    _apply_theme(t)
    panels = list(headline["panels"].values())

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.9))
    fig.subplots_adjust(left=0.075, right=0.965, top=0.69, bottom=0.17, wspace=0.28)

    for ax, panel in zip(axes, panels):
        v14 = panel["systems"]["V14"]["min_dcf"]
        v16 = panel["systems"]["V16"]["min_dcf"]
        rel = panel["relative_change_min_dcf_percent"]
        verdict = panel["verdict"]
        ymax = max(v14, v16) * 1.42

        bars = ax.bar([0, 1], [v14, v16], color=[t["v14"], t["v16"]], width=0.50, zorder=3)
        for idx, (bar, val) in enumerate(zip(bars, (v14, v16))):
            is_best = (idx == 0 and v14 <= v16) or (idx == 1 and v16 < v14)
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + ymax * 0.035,
                f"{val:.5f}",
                ha="center",
                va="bottom",
                fontsize=11,
                weight="bold" if is_best else "normal",
                color=t["ink"] if is_best else t["muted"],
                family="monospace",
            )

        pill_text = f"V16 PASS ({rel:+.1f}%)" if verdict == "PASS" else f"V14 WINS ({rel:+.1f}%)"
        pill_fg = t["pass"] if verdict == "PASS" else t["v14"]
        pill_bg = t["badge_pass_bg"] if verdict == "PASS" else t["badge_v14_bg"]
        ax.text(
            0.98, 0.93, pill_text,
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8.5, weight="bold", color=pill_fg, family="monospace",
            bbox={"boxstyle": "round,pad=0.32", "facecolor": pill_bg, "edgecolor": pill_fg, "linewidth": 0.8},
        )

        ax.set_xticks([0, 1], ["V14", "V16"])
        ax.tick_params(axis="x", labelsize=10.5, length=0, pad=7)
        ax.set_ylim(0, ymax)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.set_title(
            f"{panel['label']}\n{panel['n_utterances']:,} clips · {panel['n_speakers']} speakers",
            loc="left", fontsize=11, pad=10, color=t["ink"],
        )
        ax.grid(axis="y", color=t["grid"], linewidth=0.8, zorder=0)

    axes[0].set_ylabel("minDCF (lower is better)", labelpad=8)
    _save(
        fig, "confirmation", theme,
        "SEALED CONFIRMATION · ASVSPOOF 5 TRACK 1 & IN-THE-WILD",
        "Better out of domain. No in-domain replacement.",
        "V14 remains the ASVspoof 5 champion on eval_18k and F1; V16 passes the registered In-the-Wild gate only.",
        "Source: results/headline.json · Frozen systems, one candidate score file per panel · Vertical axes scaled per panel",
        t,
    )


def draw_uncertainty(theme: str, headline: dict) -> None:
    t = THEMES[theme]
    _apply_theme(t)
    panels = list(headline["panels"].values())

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.1))
    fig.subplots_adjust(left=0.11, right=0.965, top=0.71, bottom=0.19, wspace=0.28)

    # Left: Paired bootstrap forest plot
    ax = axes[0]
    ax.axvspan(-0.035, 0.0, color=t["pass"], alpha=0.07 if theme == "dark" else 0.06, zorder=0)
    ax.axvline(0.0, color=t["muted"], ls="--", lw=1.1, zorder=1)
    for i, panel in enumerate(panels):
        b = panel["bootstrap"]
        col = t["pass"] if panel["verdict"] == "PASS" else t["v16"]
        ax.plot([b["delta_ci95_low"], b["delta_ci95_high"]], [i, i], color=col, lw=3.2, solid_capstyle="round", zorder=3)
        ax.scatter([b["delta_point"]], [i], color=col, s=78, zorder=4, edgecolors=t["bg"], linewidths=1.2)
        ax.text(
            b["delta_point"], i - 0.27,
            f"{b['delta_point']:+.5f}  (p_better={b['p_cand_better']:.3f})",
            ha="center", va="bottom", fontsize=8.5, color=t["ink"], family="monospace",
        )
    ax.set_yticks(range(3), [p["label"] for p in panels])
    ax.invert_yaxis()
    ax.set_ylim(2.55, -0.65)
    ax.set_xlim(-0.033, 0.012)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel("Δ minDCF = minDCF(V16) − minDCF(V14)  (negative favors V16)", labelpad=6)
    ax.set_title("Paired speaker-clustered bootstrap (95% CI)", loc="left", fontsize=11, pad=10, color=t["ink"])
    ax.grid(axis="x", color=t["grid"], linewidth=0.8, zorder=0)

    # Right: Calibration loss dumbbell chart (minDCF -> actDCF)
    ax = axes[1]
    y_pos = np.arange(3)
    offsets = {"V14": -0.16, "V16": 0.16}
    colors = {"V14": t["v14"], "V16": t["v16"]}
    for sysname in ("V14", "V16"):
        col = colors[sysname]
        off = offsets[sysname]
        for i, p in enumerate(panels):
            m = p["systems"][sysname]
            lo, hi = m["min_dcf"], m["act_dcf"]
            y = i + off
            ax.plot([lo, hi], [y, y], color=col, lw=2.4, alpha=0.85, zorder=2)
            ax.scatter([lo], [y], color=col, s=58, zorder=3, label=f"{sysname} minDCF" if i == 0 else None)
            ax.scatter([hi], [y], facecolor=t["panel"], edgecolor=col, lw=2.0, s=58, zorder=4,
                       label=f"{sysname} actDCF" if i == 0 else None)
            ax.text(hi + 0.012, y, f"{hi:.3f}", va="center", ha="left", fontsize=8.5, color=col, family="monospace")
    ax.set_yticks(y_pos, [p["label"] for p in panels])
    ax.invert_yaxis()
    ax.set_ylim(2.55, -0.65)
    ax.set_xlim(0.0, 0.64)
    ax.set_xlabel("Normalized DCF · filled = minDCF, hollow = actDCF at ln(1.9)", labelpad=6)
    ax.set_title("Calibration loss at frozen threshold", loc="left", fontsize=11, pad=10, color=t["ink"])
    ax.grid(axis="x", color=t["grid"], linewidth=0.8, zorder=0)
    ax.legend(frameon=False, loc="upper right", fontsize=8.5, ncol=1)

    _save(
        fig, "uncertainty", theme,
        "UNCERTAINTY & OPERATING-POINT CALIBRATION",
        "The cross-domain gain comes with calibration drift.",
        "Only In-the-Wild excludes zero (54 speakers). V16 widens the minDCF-to-actDCF gap on every panel.",
        "Source: results/headline.json · 1,000 paired speaker-clustered draws, seed 1337 · Frozen threshold ln(1.9) = 0.6419",
        t,
    )


def draw_codecs(theme: str, rows: list[dict]) -> None:
    t = THEMES[theme]
    _apply_theme(t)
    codecs = [r["codec"] for r in rows if r["panel"] == "eval_18k"]
    values = np.array([[float(r["relative_change_percent"]) for r in rows if r["panel"] == p]
                       for p in ("eval_18k", "f1")])
    breach = np.array([[r["exceeds_1p10x"] == "true" for r in rows if r["panel"] == p]
                       for p in ("eval_18k", "f1")])

    cmap = LinearSegmentedColormap.from_list("rvsd_div", [t["heat_lo"], t["heat_mid"], t["heat_hi"]])

    fig, ax = plt.subplots(figsize=(12.2, 4.7))
    fig.subplots_adjust(left=0.09, right=0.965, top=0.67, bottom=0.22)

    ax.imshow(values, cmap=cmap, norm=TwoSlopeNorm(vmin=-25, vcenter=0, vmax=25), aspect="auto")

    # Subtle cell gridlines
    for x in np.arange(-0.5, len(codecs), 1.0):
        ax.axvline(x, color=t["bg"], lw=2.0)
    ax.axhline(0.5, color=t["bg"], lw=3.0)

    for (i, j), val in np.ndenumerate(values):
        strong = abs(val) > 12.5
        txt_col = "#ffffff" if strong else t["ink"]
        star = "*" if breach[i, j] else ""
        ax.text(
            j, i, f"{val:+.1f}%{star}",
            ha="center", va="center", fontsize=9.8,
            color=txt_col, weight="bold", family="monospace",
        )

    short_labels = ["Raw" if c == "uncompressed" else c for c in codecs]
    ax.set_xticks(range(len(codecs)), short_labels)
    ax.set_yticks([0, 1], ["eval_18k\n(18k)", "F1\n(24k)"])
    ax.tick_params(length=0, pad=9, labelsize=10)
    for sp in ax.spines.values():
        sp.set_visible(False)

    # Codec family brackets above top edge
    groups = [
        (0, 0, "RAW"),
        (1, 3, "WB DSP"),
        (4, 4, "NEURAL"),
        (5, 6, "MP3/AAC"),
        (7, 7, "TANDEM"),
        (8, 10, "NB DSP"),
        (11, 11, "C11"),
    ]
    for lo, hi, label in groups:
        mid = 0.5 * (lo + hi)
        ax.text(mid, -0.68, label, ha="center", va="bottom", fontsize=8.0,
                color=t["muted"], family="monospace", weight="bold")
        ax.plot([lo - 0.38, hi + 0.38], [-0.58, -0.58], color=t["spine"], lw=1.0, clip_on=False)

    _save(
        fig, "codecs", theme,
        "PER-CODEC SUBGROUP TRANSFER · C01–C11",
        "Hard-codec gains on eval_18k shrink sharply on F1.",
        "Relative minDCF change (V16 vs V14) · Blue = improvement · Red = regression · * exceeds 1.10× gate margin",
        "Source: results/per_codec_min_dcf.csv · Point estimates only (no codec-level CIs) · C04 −16.8%→−0.9%, C07 −22.9%→−0.8%",
        t,
    )


def draw_deployment(theme: str, bench: dict) -> None:
    t = THEMES[theme]
    _apply_theme(t)
    rows = bench["matched_protocol"]["rows"][:2]
    per_run = bench["matched_protocol"]["per_run_p95_ms"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    fig.subplots_adjust(left=0.085, right=0.965, top=0.69, bottom=0.19, wspace=0.25)

    # Left: Latency with per-run p95 scatter + median-to-max bar
    ax = axes[0]
    ys = [1, 0]
    cols = [t["v14"], t["v16"]]
    keys = ["V14 trio", "V16 candidate"]
    for y, row, col, key in zip(ys, rows, cols, keys):
        ax.barh(y, row["p95_ms"], color=col, alpha=0.22, height=0.46, zorder=2)
        ax.barh(y, row["median_of_run_p95_ms"], color=col, alpha=0.88, height=0.46, zorder=3)
        pts = per_run[key]
        jitter = np.linspace(-0.08, 0.08, len(pts))
        ax.scatter(pts, y + jitter, color=t["ink"], s=24, zorder=5, alpha=0.85)
        ax.text(
            row["p95_ms"] + 5, y,
            f"max {row['p95_ms']:.2f} ms\nmed {row['median_of_run_p95_ms']:.2f} ms",
            va="center", ha="left", fontsize=9.2, color=t["ink"], family="monospace",
        )
    ax.axvline(250, color=t["v16"], ls="--", lw=1.2, zorder=4)
    ax.text(246, 1.50, "250 ms gate", ha="right", va="bottom", fontsize=9, color=t["v16"], family="monospace", weight="bold")
    ax.set_xlim(0, 295)
    ax.set_ylim(-0.55, 1.85)
    ax.set_yticks([1, 0], ["V14 trio", "V16"])
    ax.set_xlabel("Latency per 4 s clip (ms) · dots = 5 individual run p95s", labelpad=6)
    ax.set_title("Matched latency (ordering inconclusive)", loc="left", fontsize=11, pad=10, color=t["ink"])
    ax.grid(axis="x", color=t["grid"], linewidth=0.8, zorder=0)

    # Right: Peak VRAM
    ax = axes[1]
    vals = [r["peak_allocated_gb_decimal"] for r in rows]
    ax.barh([1, 0], vals, color=[t["v14"], t["v16"]], height=0.46, zorder=3)
    for y, val, status in zip([1, 0], vals, ["FAILS >2.0 GB", "PASS (−29.3%)"]):
        st_col = t["v16"] if "FAIL" in status else t["pass"]
        ax.text(val + 0.05, y + 0.07, f"{val:.4f} GB", va="center", ha="left",
                fontsize=10, weight="bold", color=t["ink"], family="monospace")
        ax.text(val + 0.05, y - 0.14, status, va="center", ha="left",
                fontsize=8.5, weight="bold", color=st_col, family="monospace")
    ax.axvline(2.0, color=t["v16"], ls="--", lw=1.2, zorder=4)
    ax.text(1.96, 1.50, "2.0 GB gate", ha="right", va="bottom", fontsize=9, color=t["v16"], family="monospace", weight="bold")
    ax.set_xlim(0, 2.85)
    ax.set_ylim(-0.55, 1.85)
    ax.set_yticks([1, 0], ["V14 trio", "V16"])
    ax.set_xlabel("Peak allocated GPU memory (decimal GB, 10⁹ bytes)", labelpad=6)
    ax.set_title("Resident memory footprint", loc="left", fontsize=11, pad=10, color=t["ink"])
    ax.grid(axis="x", color=t["grid"], linewidth=0.8, zorder=0)

    _save(
        fig, "deployment", theme,
        "DEPLOYMENT BUDGET · SINGLE NVIDIA T4 · FP16",
        "Shared WavLM fits the 2.0 GB VRAM gate. Latency is inconclusive.",
        "Same 50-clip manifest · 5 runs × 50 clips · FLAC decode (101.54 ms p95) excluded from both timings.",
        "Source: results/deploy_bench.json · V16 peak reserved: 1.5162 GB · Solid bar = median-of-run p95, shaded = max p95",
        t,
    )


def main() -> None:
    headline = json.loads((ROOT / "results/headline.json").read_text(encoding="utf-8"))
    codec_rows = list(csv.DictReader((ROOT / "results/per_codec_min_dcf.csv").open(encoding="utf-8")))
    bench = json.loads((ROOT / "results/deploy_bench.json").read_text(encoding="utf-8"))

    for theme in ("dark", "light"):
        draw_confirmation(theme, headline)
        draw_uncertainty(theme, headline)
        draw_codecs(theme, codec_rows)
        draw_deployment(theme, bench)
        print(f"generated README figures ({theme})")


if __name__ == "__main__":
    main()
