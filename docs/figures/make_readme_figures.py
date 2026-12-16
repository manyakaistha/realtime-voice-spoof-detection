"""Draw README charts from the archived results. Requires matplotlib and numpy.

    python docs/figures/make_readme_figures.py

This script plots recorded measurements; it does not run models or benchmarks.
"""
from pathlib import Path
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#172b46", "#52647b", "#e3eaf2"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.titleweight": "bold",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "svg.hashsalt": "rvsd-readme",
})


def save(fig, name, title, subtitle, footer):
    fig.suptitle(title, x=.07, y=.98, ha="left", fontsize=21, weight="bold")
    fig.text(.07, .895, subtitle, fontsize=11, color=MUTED)
    fig.text(.07, .025, footer, fontsize=9, color=MUTED)
    fig.subplots_adjust(left=.1, right=.97, top=.73, bottom=.2, wspace=.3)
    for ext in ("png", "svg"):
        metadata = {"Software": "Matplotlib"} if ext == "png" else {"Date": None}
        fig.savefig(OUT / f"readme_{name}.{ext}", dpi=180, metadata=metadata)
    plt.close(fig)


def main():
    headline = json.loads((ROOT / "results/headline.json").read_text())
    panels = list(headline["panels"].values())
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    for ax, panel in zip(axes, panels):
        for i, (system, color) in enumerate((("V14", BLUE), ("V16", ORANGE))):
            value = panel["systems"][system]["min_dcf"]
            ax.bar(i, value, color=color, width=.55, zorder=3)
            ax.text(i, value, f"{value:.5f}", ha="center", va="bottom", fontsize=12,
                    weight="bold", bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
        ax.set_xticks([0, 1], ["V14", "V16"])
        ax.set_ylim(0, max(p["min_dcf"] for p in panel["systems"].values()) * 1.3)
        ax.set_title(f"{panel['label']}\n{panel['n_utterances']:,} clips · {panel['n_speakers']} speakers",
                     loc="left", fontsize=12, pad=15)
        ax.grid(axis="y", color=GRID, zorder=0)
    axes[0].set_ylabel("minDCF · lower is better")
    save(fig, "confirmation", "Better out of domain. No in-domain replacement.",
         "V14 remains the ASVspoof 5 champion; V16 passes the registered In-the-Wild gate only.",
         "Source: results/headline.json · Frozen systems, one candidate score file per panel · Panel axes use different scales")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axes[0]
    for i, panel in enumerate(panels):
        b = panel["bootstrap"]
        color = BLUE if panel["verdict"] == "PASS" else MUTED
        ax.plot([b["delta_ci95_low"], b["delta_ci95_high"]], [i, i], color=color, lw=3)
        ax.scatter(b["delta_point"], i, color=color, s=65, zorder=3)
    ax.axvline(0, color=MUTED, ls="--", lw=1)
    ax.set_yticks(range(3), [p["label"] for p in panels])
    ax.invert_yaxis()
    ax.set_ylim(2.6, -.6)
    ax.set_xlim(-.032, .008)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel("Δ minDCF, V16 − V14\nNegative favors V16")
    ax.set_title("Paired bootstrap · 95% intervals", loc="left", fontsize=12)
    ax.grid(axis="x", color=GRID)
    ax = axes[1]
    x = np.arange(3)
    for system, offset, color in (("V14", -.18, BLUE), ("V16", .18, ORANGE)):
        ax.bar(x + offset, [p["systems"][system]["act_dcf"] for p in panels],
               .32, color=color, label=system, zorder=3)
    ax.set_xticks(x, [p["label"] for p in panels])
    ax.set_ylabel("actDCF · lower is better")
    ax.set_title("Frozen threshold · calibration cost", loc="left", fontsize=12)
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.legend(frameon=False)
    save(fig, "uncertainty", "The cross-domain gain comes with calibration drift.",
         "Only the In-the-Wild minDCF interval excludes zero. V16 raises actDCF on every panel.",
         "Source: results/headline.json · 1,000 paired speaker-clustered draws, seed 1337 · Frozen LLR threshold ln(1.9)")

    rows = list(csv.DictReader((ROOT / "results/per_codec_min_dcf.csv").open()))
    codecs = [r["codec"] for r in rows if r["panel"] == "eval_18k"]
    values = np.array([[float(r["relative_change_percent"]) for r in rows if r["panel"] == p]
                       for p in ("eval_18k", "f1")])
    fig, ax = plt.subplots(figsize=(12, 4.3))
    ax.imshow(values, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-25, vcenter=0, vmax=25), aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:+.1f}%", ha="center", va="center",
                fontsize=10, color="white" if abs(value) > 15 else INK, weight="bold")
    ax.set_xticks(range(len(codecs)), ["Raw" if c == "uncompressed" else c for c in codecs])
    ax.set_yticks([0, 1], ["eval_18k", "F1"])
    ax.tick_params(length=0, pad=12)
    save(fig, "codecs", "Codec gains do not transfer uniformly.",
         "Relative minDCF change, V16 versus V14 · Blue = improvement · Red = regression · Raw = uncompressed",
         "Source: results/per_codec_min_dcf.csv · Point estimates only · C04 and C07 gains shrink on F1 · No codec-level confidence intervals")

    bench = json.loads((ROOT / "results/deploy_bench.json").read_text())
    rows = bench["matched_protocol"]["rows"][:2]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, key, limit, title, unit, digits in (
        (axes[0], "p95_ms", 250, "Latency", "ms", 2),
        (axes[1], "peak_allocated_gb_decimal", 2, "Peak allocated memory", "GB", 4),
    ):
        vals = [r[key] for r in rows]
        ax.barh([1, 0], vals, color=[BLUE, ORANGE], height=.45, zorder=3)
        for y, value in zip([1, 0], vals):
            ax.text(value + limit * .025, y, f"{value:.{digits}f} {unit}", va="center", weight="bold")
        ax.axvline(limit, color=MUTED, ls="--", lw=1)
        ax.text(limit, 1.5, f"{limit:g} {unit} gate", ha="center", fontsize=10, color=MUTED)
        ax.set_xlim(0, limit * 1.28)
        ax.set_ylim(-.55, 1.9)
        ax.set_yticks([1, 0], ["V14", "V16"])
        ax.set_xlabel(unit + (" · decimal" if unit == "GB" else ""))
        ax.set_title(title, loc="left", fontsize=12)
        ax.grid(axis="x", color=GRID, zorder=0)
    save(fig, "deployment", "V16 fits the memory budget. Latency is inconclusive.",
         "Single NVIDIA T4 · FP16 · Same 50-clip manifest · 5 runs × 50 clips · FLAC decode excluded",
         "Source: results/deploy_bench.json · p95 = maximum of five per-run p95 values · Latency ordering changes with the statistic")


if __name__ == "__main__":
    main()
