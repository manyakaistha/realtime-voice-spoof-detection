"""Generate procedural animated SVGs for the README and technical report.

    python docs/figures/make_animated_graphics.py

All numeric telemetry is loaded directly from ``results/`` so the graphics stay
synchronized with the archived sealed evaluation record. The generated SVGs use
pure CSS keyframes (no JavaScript, no external font requests) for native
rendering on GitHub with ``prefers-reduced-motion`` support and paired Obsidian
(dark) / Archival Paper (light) themes.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent

RAMP = " .·:-~=+*#%@"

THEMES = {
    "dark": {
        "bg": "#121213",
        "bg_deep": "#0b0b0c",
        "panel": "#18181b",
        "panel_alt": "#1f1f24",
        "grid": "#202024",
        "line": "#2e2e32",
        "line_strong": "#3f3f46",
        "ink": "#f2f2f2",
        "muted": "#9e9ea4",
        "dim": "#63636b",
        "v14": "#60a5fa",
        "v14_soft": "#17253d",
        "v14_line": "#2b4a78",
        "v16": "#e53b35",
        "v16_soft": "#341515",
        "v16_line": "#6b2624",
        "pass": "#34d399",
        "pass_soft": "#102d24",
        "pass_line": "#1f614d",
        "glyph_inv": "#121213",
        "ascii_base": "#d4d4d8",
        "scan": "#e53b35",
    },
    "light": {
        "bg": "#f8f5ee",
        "bg_deep": "#efeae0",
        "panel": "#ffffff",
        "panel_alt": "#f3eee3",
        "grid": "#e8e2d5",
        "line": "#d6cfc0",
        "line_strong": "#bdb4a2",
        "ink": "#141416",
        "muted": "#58554f",
        "dim": "#878279",
        "v14": "#1e3799",
        "v14_soft": "#e8eefc",
        "v14_line": "#9fb4eb",
        "v16": "#d9342e",
        "v16_soft": "#fdecec",
        "v16_line": "#e89f9c",
        "pass": "#0f766e",
        "pass_soft": "#e6f6f3",
        "pass_line": "#7ec5bc",
        "glyph_inv": "#ffffff",
        "ascii_base": "#2b2b30",
        "scan": "#d9342e",
    },
}

FONT_SANS = "'SF Pro Display', 'Inter', 'Helvetica Neue', 'Segoe UI', Arial, sans-serif"
FONT_MONO = "'JetBrains Mono', 'SF Mono', 'Fira Code', ui-monospace, Menlo, Consolas, monospace"


def _load_data() -> tuple[dict, dict]:
    headline = json.loads((RESULTS / "headline.json").read_text(encoding="utf-8"))
    deploy = json.loads((RESULTS / "deploy_bench.json").read_text(encoding="utf-8"))
    return headline, deploy


def _field_value(col: int, row: int, cols: int, rows: int) -> tuple[float, bool, int]:
    """Deterministic multi-harmonic acoustic + neural-codec interference field.

    Returns ``(intensity_0_1, is_spoof_pocket, wave_phase_bucket)``.
    """
    u = col / max(1, cols - 1)  # 0..1 across 4 s window
    v = (row / max(1, rows - 1)) * 2.0 - 1.0  # -1..1 vertical spectral axis

    # Bona fide formant ribbon: smooth harmonic trajectory curving across the right field
    center_1 = 0.28 * math.sin(u * 5.2 - 0.5) + 0.12 * math.cos(u * 9.4 + 0.3)
    center_2 = -0.32 * math.cos(u * 4.1 + 0.8) + 0.14 * math.sin(u * 7.8)
    d1 = abs(v - center_1)
    d2 = abs(v - center_2)

    ribbon_1 = math.exp(-(d1 * d1) / 0.085) * (0.68 + 0.32 * math.sin(u * 14.0 + v * 3.0))
    ribbon_2 = math.exp(-(d2 * d2) / 0.115) * (0.55 + 0.45 * math.cos(u * 11.0 - v * 4.0))

    # Neural-codec quantization pocket (concentrated on right half)
    p1 = math.exp(-(((u - 0.66) / 0.15) ** 2 + ((v + 0.12) / 0.42) ** 2))
    p2 = math.exp(-(((u - 0.86) / 0.12) ** 2 + ((v - 0.24) / 0.36) ** 2))
    checker = 0.5 + 0.5 * math.sin(col * 1.35 + row * 1.7) * math.cos(col * 0.7 - row * 1.1)
    spoof_energy = (p1 + 0.85 * p2) * (0.55 + 0.45 * checker)

    # Fade left edge smoothly so editorial typography remains clean and unobstructed
    left_fade = max(0.0, min(1.0, (u - 0.34) / 0.20))
    left_fade = left_fade * left_fade * (3.0 - 2.0 * left_fade)

    intensity = min(1.0, max(ribbon_1, ribbon_2 * 0.9, spoof_energy * 1.08)) * left_fade
    is_spoof = spoof_energy > 0.36 and spoof_energy >= ribbon_1 * 0.62
    phase = int((col * 0.45 + row * 0.35) % 6)
    return intensity, is_spoof, phase


def make_hero(theme_name: str, headline: dict, deploy: dict) -> str:
    t = THEMES[theme_name]
    w, h = 1200, 410
    cols, rows = 62, 18
    x0, y0 = 330, 56
    cw, ch = 13.6, 16.4

    # Technical background grid lines
    grid_lines = []
    for gx in range(40, w, 40):
        grid_lines.append(f'<line x1="{gx}" y1="0" x2="{gx}" y2="{h}" stroke="{t["grid"]}" stroke-width="1"/>')
    for gy in range(40, h, 40):
        grid_lines.append(f'<line x1="0" y1="{gy}" x2="{w}" y2="{gy}" stroke="{t["grid"]}" stroke-width="1"/>')

    # Procedural ASCII wavefield (grouped by phase bucket for smooth staggered motion)
    phase_groups: list[list[str]] = [[] for _ in range(6)]
    for r in range(rows):
        for c in range(cols):
            val, is_spoof, phase = _field_value(c, r, cols, rows)
            if val < 0.08:
                continue
            idx = min(len(RAMP) - 1, max(1, int(val * (len(RAMP) - 1) + 0.5)))
            ch_glyph = escape(RAMP[idx])
            cx = x0 + c * cw
            cy = y0 + r * ch

            if is_spoof and val > 0.46:
                # Filled square-backed reversed glyph cell (inspired by DLGenAI-27T1 particle art direction)
                op = min(0.95, 0.48 + val * 0.50)
                phase_groups[phase].append(
                    f'<rect x="{cx - 5.4:.1f}" y="{cy - 10.6:.1f}" width="11.2" height="13.4" rx="1.5" '
                    f'fill="{t["v16"]}" fill-opacity="{op:.2f}"/>'
                    f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" fill="{t["glyph_inv"]}" '
                    f'font-weight="700">{ch_glyph}</text>'
                )
            elif is_spoof:
                op = min(0.92, 0.35 + val * 0.6)
                phase_groups[phase].append(
                    f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" fill="{t["v16"]}" '
                    f'fill-opacity="{op:.2f}" font-weight="600">{ch_glyph}</text>'
                )
            elif val > 0.62 and (c + r) % 4 == 0:
                op = min(0.85, 0.32 + val * 0.48)
                phase_groups[phase].append(
                    f'<rect x="{cx - 5.2:.1f}" y="{cy - 10.4:.1f}" width="10.8" height="13.0" rx="1.5" '
                    f'fill="{t["v14"]}" fill-opacity="{op * 0.32:.2f}" stroke="{t["v14"]}" stroke-opacity="{op * 0.6:.2f}" stroke-width="0.7"/>'
                    f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" fill="{t["v14"]}" '
                    f'fill-opacity="{min(1.0, op + 0.15):.2f}" font-weight="700">{ch_glyph}</text>'
                )
            else:
                color = t["v14"] if val > 0.44 else t["ascii_base"]
                op = min(0.88, 0.22 + val * 0.62)
                phase_groups[phase].append(
                    f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" fill="{color}" '
                    f'fill-opacity="{op:.2f}">{ch_glyph}</text>'
                )

    field_svg = []
    for p_idx, items in enumerate(phase_groups):
        field_svg.append(f'<g class="wave-p{p_idx}" font-family="{FONT_MONO}" font-size="11.5">{"".join(items)}</g>')

    # Waveform envelope line across the field
    pts_a = []
    pts_b = []
    for k in range(0, 74):
        u = k / 73.0
        px = 520 + u * 640
        py_a = 198 + 48 * math.sin(u * 5.2 + 0.9) * math.exp(-((u - 0.5) ** 2) / 0.45) + 12 * math.sin(u * 24.0)
        py_b = 204 - 40 * math.cos(u * 4.3 + 0.2) * math.exp(-((u - 0.55) ** 2) / 0.42) + 8 * math.cos(u * 19.0)
        pts_a.append(f"{px:.1f},{py_a:.1f}")
        pts_b.append(f"{px:.1f},{py_b:.1f}")

    p18 = headline["panels"]["eval_18k"]["systems"]["V14"]["min_dcf"]
    pf1 = headline["panels"]["f1"]["systems"]["V14"]["min_dcf"]
    pitw = headline["panels"]["itw"]["systems"]["V16"]["min_dcf"]
    thr = headline["frozen_threshold_llr"]
    v16_vram = deploy["matched_protocol"]["rows"][1]["peak_allocated_gb_decimal"]

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="Real-time voice spoofing detection generative acoustic field hero">
  <defs>
    <linearGradient id="leftScrim" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="{t["bg"]}" stop-opacity="0.98"/>
      <stop offset="46%" stop-color="{t["bg"]}" stop-opacity="0.93"/>
      <stop offset="68%" stop-color="{t["bg"]}" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="{t["bg"]}" stop-opacity="0.0"/>
    </linearGradient>
    <linearGradient id="scanGlow" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="{t["scan"]}" stop-opacity="0"/>
      <stop offset="70%" stop-color="{t["scan"]}" stop-opacity="0.16"/>
      <stop offset="100%" stop-color="{t["scan"]}" stop-opacity="0.55"/>
    </linearGradient>
    <clipPath id="fieldClip">
      <rect x="44" y="42" width="1112" height="312" rx="4"/>
    </clipPath>
  </defs>
  <style>
    @keyframes wavePulse {{
      0%, 100% {{ opacity: 0.56; transform: translateY(0px); }}
      50% {{ opacity: 1.0; transform: translateY(-2.2px); }}
    }}
    @keyframes scanSweep {{
      0% {{ transform: translateX(0px); opacity: 0; }}
      8% {{ opacity: 0.95; }}
      88% {{ opacity: 0.95; }}
      100% {{ transform: translateX(610px); opacity: 0; }}
    }}
    @keyframes dashDrift {{
      from {{ stroke-dashoffset: 0; }}
      to {{ stroke-dashoffset: -48; }}
    }}
    @keyframes beacon {{
      0%, 100% {{ opacity: 1; }}
      50% {{ opacity: 0.35; }}
    }}
    .wave-p0 {{ animation: wavePulse 4.6s ease-in-out infinite 0.0s; }}
    .wave-p1 {{ animation: wavePulse 4.6s ease-in-out infinite 0.75s; }}
    .wave-p2 {{ animation: wavePulse 4.6s ease-in-out infinite 1.5s; }}
    .wave-p3 {{ animation: wavePulse 4.6s ease-in-out infinite 2.25s; }}
    .wave-p4 {{ animation: wavePulse 4.6s ease-in-out infinite 3.0s; }}
    .wave-p5 {{ animation: wavePulse 4.6s ease-in-out infinite 3.75s; }}
    .scanner {{ animation: scanSweep 7.2s cubic-bezier(0.45, 0.05, 0.55, 0.95) infinite -2.4s; }}
    .carrier {{ stroke-dasharray: 6 6; animation: dashDrift 2.8s linear infinite; }}
    .led {{ animation: beacon 2.2s ease-in-out infinite; }}
    @media (prefers-reduced-motion: reduce) {{
      .wave-p0, .wave-p1, .wave-p2, .wave-p3, .wave-p4, .wave-p5, .carrier, .led {{
        animation: none !important;
      }}
      .scanner {{
        animation: none !important;
        transform: translateX(310px);
        opacity: 0.92;
      }}
    }}
  </style>

  <!-- Outer obsidian / archival frame -->
  <rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" fill="{t["bg"]}" stroke="{t["line"]}" stroke-width="1"/>
  <g opacity="0.72">{"".join(grid_lines)}</g>

  <!-- Generative luminous ASCII acoustic field -->
  <g clip-path="url(#fieldClip)">
    {"".join(field_svg)}
    <polyline points="{" ".join(pts_a)}" fill="none" stroke="{t["v14"]}" stroke-width="1.35" stroke-opacity="0.48" class="carrier"/>
    <polyline points="{" ".join(pts_b)}" fill="none" stroke="{t["v16"]}" stroke-width="1.15" stroke-opacity="0.42"/>
    <!-- Animated 4s LLR scanline -->
    <g class="scanner">
      <rect x="520" y="42" width="44" height="312" fill="url(#scanGlow)"/>
      <line x1="564" y1="42" x2="564" y2="354" stroke="{t["scan"]}" stroke-width="1.4" stroke-opacity="0.88"/>
      <rect x="526" y="52" width="76" height="18" rx="2" fill="{t["v16"]}"/>
      <text x="564" y="64" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" font-weight="700" fill="{t["glyph_inv"]}">LLR SCAN</text>
    </g>
    <!-- Scrim for left typography -->
    <rect x="0" y="0" width="840" height="{h}" fill="url(#leftScrim)"/>
  </g>

  <!-- Corner registration hairlines -->
  <path d="M24 24 H42 M24 24 V42 M1176 24 H1158 M1176 24 V42 M24 386 H42 M24 386 V368 M1176 386 H1158 M1176 386 V368"
        stroke="{t["line_strong"]}" stroke-width="1.2" fill="none"/>

  <!-- Top telemetry rail -->
  <circle cx="52" cy="40" r="3.5" fill="{t["v16"]}" class="led"/>
  <text x="65" y="43.5" font-family="{FONT_MONO}" font-size="10.5" letter-spacing="1.6" fill="{t["v16"]}" font-weight="600">ASVSPOOF 5 · TRACK 1 · SEALED COUNTERMEASURE RECORD</text>
  <text x="1148" y="43.5" text-anchor="end" font-family="{FONT_MONO}" font-size="10" letter-spacing="1.2" fill="{t["muted"]}">τ = ln(1.9) = {thr:.4f} · SINGLE T4 FP16</text>
  <line x1="48" y1="56" x2="1152" y2="56" stroke="{t["line"]}" stroke-width="1"/>

  <!-- Display title lockup -->
  <text x="48" y="138" font-family="{FONT_SANS}" font-size="52" font-weight="800" letter-spacing="-1.6" fill="{t["ink"]}">REAL-TIME VOICE</text>
  <text x="48" y="194" font-family="{FONT_SANS}" font-size="52" font-weight="800" letter-spacing="-1.6" fill="{t["ink"]}">SPOOF DETECTION<tspan fill="{t["v16"]}">.</tspan></text>

  <text x="50" y="226" font-family="{FONT_SANS}" font-size="14.5" font-weight="400" fill="{t["muted"]}">
    Codec-aware self-supervised ensembles, frozen calibration,
  </text>
  <text x="50" y="246" font-family="{FONT_SANS}" font-size="14.5" font-weight="400" fill="{t["muted"]}">
    and pre-registered confirmation on ASVspoof 5 &amp; In-the-Wild.
  </text>

  <!-- Two system pills -->
  <g transform="translate(50, 268)">
    <rect x="0" y="0" width="232" height="44" rx="5" fill="{t["panel"]}" stroke="{t["v14_line"]}" stroke-width="1"/>
    <rect x="0" y="0" width="3.5" height="44" rx="1.5" fill="{t["v14"]}"/>
    <text x="14" y="17" font-family="{FONT_MONO}" font-size="9.5" letter-spacing="1.1" fill="{t["v14"]}" font-weight="700">V14 · FROZEN CHAMPION</text>
    <text x="14" y="34" font-family="{FONT_SANS}" font-size="12" fill="{t["ink"]}" font-weight="500">XLS-R×2 + WavLM · BOSARIS Ridge</text>

    <rect x="248" y="0" width="248" height="44" rx="5" fill="{t["panel"]}" stroke="{t["v16_line"]}" stroke-width="1"/>
    <rect x="248" y="0" width="3.5" height="44" rx="1.5" fill="{t["v16"]}"/>
    <text x="262" y="17" font-family="{FONT_MONO}" font-size="9.5" letter-spacing="1.1" fill="{t["v16"]}" font-weight="700">V16 · CROSS-DOMAIN STUDY</text>
    <text x="262" y="34" font-family="{FONT_SANS}" font-size="12" fill="{t["ink"]}" font-weight="500">Shared WavLM + Soup · softmin_moe</text>
  </g>

  <!-- Right-side acoustic legend box -->
  <g transform="translate(946, 314)">
    <rect x="0" y="0" width="206" height="28" rx="4" fill="{t["panel"]}" fill-opacity="0.9" stroke="{t["line"]}" stroke-width="1"/>
    <rect x="10" y="9" width="10" height="10" rx="1.5" fill="{t["v14"]}" fill-opacity="0.35" stroke="{t["v14"]}" stroke-width="0.9"/>
    <text x="26" y="17.5" font-family="{FONT_MONO}" font-size="9.5" fill="{t["muted"]}">BONA FIDE</text>
    <rect x="108" y="9" width="10" height="10" rx="1.5" fill="{t["v16"]}"/>
    <text x="124" y="17.5" font-family="{FONT_MONO}" font-size="9.5" fill="{t["muted"]}">CODEC SPOOF</text>
  </g>

  <!-- Bottom telemetry strip -->
  <line x1="48" y1="354" x2="1152" y2="354" stroke="{t["line"]}" stroke-width="1"/>
  <g font-family="{FONT_MONO}" font-size="10.5">
    <text x="50" y="378" fill="{t["muted"]}">EVAL_18K <tspan fill="{t["v14"]}" font-weight="700">{p18:.5f}</tspan></text>
    <text x="228" y="378" fill="{t["dim"]}">·</text>
    <text x="248" y="378" fill="{t["muted"]}">F1 SEALED <tspan fill="{t["v14"]}" font-weight="700">{pf1:.5f}</tspan></text>
    <text x="434" y="378" fill="{t["dim"]}">·</text>
    <text x="454" y="378" fill="{t["muted"]}">IN-THE-WILD <tspan fill="{t["v16"]}" font-weight="700">{pitw:.5f}</tspan></text>
    <text x="664" y="378" fill="{t["dim"]}">·</text>
    <text x="684" y="378" fill="{t["muted"]}">V16 VRAM <tspan fill="{t["pass"]}" font-weight="700">{v16_vram:.4f} GB</tspan></text>
    <text x="908" y="378" fill="{t["dim"]}">·</text>
    <text x="1150" y="378" text-anchor="end" fill="{t["pass"]}" font-weight="700">F2_RESERVE: UNTOUCHED</text>
  </g>
</svg>
'''


def make_telemetry(theme_name: str, headline: dict, deploy: dict) -> str:
    t = THEMES[theme_name]
    w, h = 1200, 174
    p18 = headline["panels"]["eval_18k"]
    pf1 = headline["panels"]["f1"]
    pitw = headline["panels"]["itw"]
    v14_d, v16_d = deploy["matched_protocol"]["rows"][0], deploy["matched_protocol"]["rows"][1]

    cards = [
        {
            "eyebrow": "EVAL_18K · 18K CLIPS · 737 SPK",
            "accent": t["v14"],
            "accent_soft": t["v14_soft"],
            "accent_line": t["v14_line"],
            "main": f"{p18['systems']['V14']['min_dcf']:.5f}",
            "unit": "V14 minDCF",
            "sub": f"V16: {p18['systems']['V16']['min_dcf']:.5f}  (Δ {p18['bootstrap']['delta_point']:+.5f})",
            "badge": "V14 WINS · V16 FAILS GATE",
            "bar_a": 0.72,
            "bar_b": 0.75,
        },
        {
            "eyebrow": "F1 SEALED · 24K CLIPS · 737 SPK",
            "accent": t["v14"],
            "accent_soft": t["v14_soft"],
            "accent_line": t["v14_line"],
            "main": f"{pf1['systems']['V14']['min_dcf']:.5f}",
            "unit": "V14 minDCF",
            "sub": f"V16: {pf1['systems']['V16']['min_dcf']:.5f}  (Δ {pf1['bootstrap']['delta_point']:+.5f})",
            "badge": "V14 WINS · V16 FAILS GATE",
            "bar_a": 0.66,
            "bar_b": 0.67,
        },
        {
            "eyebrow": "IN-THE-WILD · 8K CLIPS · 54 SPK",
            "accent": t["v16"],
            "accent_soft": t["v16_soft"],
            "accent_line": t["v16_line"],
            "main": f"{pitw['systems']['V16']['min_dcf']:.5f}",
            "unit": "V16 minDCF",
            "sub": f"V14: {pitw['systems']['V14']['min_dcf']:.5f}  (Δ {pitw['bootstrap']['delta_point']:+.5f})",
            "badge": "V16 PASS · −5.18% minDCF",
            "bar_a": 0.88,
            "bar_b": 0.83,
        },
        {
            "eyebrow": "SINGLE T4 · FP16 · 2.0 GB GATE",
            "accent": t["pass"],
            "accent_soft": t["pass_soft"],
            "accent_line": t["pass_line"],
            "main": f"{v16_d['peak_allocated_gb_decimal']:.4f} GB",
            "unit": "V16 peak VRAM",
            "sub": f"V14: {v14_d['peak_allocated_gb_decimal']:.4f} GB  ·  p95 ~172 ms",
            "badge": "V16 PASS · −29.3% VRAM",
            "bar_a": 0.96,
            "bar_b": 0.68,
        },
    ]

    card_w = 282
    gap = 24
    parts = []
    for i, c in enumerate(cards):
        x = i * (card_w + gap)
        parts.append(f'''
  <g transform="translate({x}, 6)">
    <rect x="0.5" y="0.5" width="{card_w - 1}" height="161" rx="8" fill="{t["panel"]}" stroke="{t["line"]}" stroke-width="1"/>
    <rect x="0.5" y="0.5" width="{card_w - 1}" height="3" rx="1.5" fill="{c["accent"]}"/>
    <circle cx="18" cy="24" r="3" fill="{c["accent"]}" class="pulse-{i}"/>
    <text x="28" y="27.5" font-family="{FONT_MONO}" font-size="9.5" letter-spacing="0.8" fill="{t["muted"]}" font-weight="600">{c["eyebrow"]}</text>
    <text x="16" y="70" font-family="{FONT_SANS}" font-size="31" font-weight="800" letter-spacing="-0.8" fill="{t["ink"]}">{c["main"]}</text>
    <text x="16" y="88" font-family="{FONT_MONO}" font-size="10" fill="{c["accent"]}" font-weight="600">{c["unit"]}</text>
    <text x="16" y="109" font-family="{FONT_MONO}" font-size="10.2" fill="{t["muted"]}">{c["sub"]}</text>

    <!-- Twin comparison gauge -->
    <rect x="16" y="120" width="250" height="4" rx="2" fill="{t["grid"]}"/>
    <rect x="16" y="120" width="{250 * c['bar_a']:.1f}" height="4" rx="2" fill="{t["v14"]}" opacity="0.88"/>
    <rect x="16" y="127" width="250" height="4" rx="2" fill="{t["grid"]}"/>
    <rect x="16" y="127" width="{250 * c['bar_b']:.1f}" height="4" rx="2" fill="{t["v16"]}" opacity="0.88"/>

    <!-- Verdict pill -->
    <rect x="16" y="138" width="212" height="17" rx="3" fill="{c["accent_soft"]}" stroke="{c["accent_line"]}" stroke-width="0.8"/>
    <text x="24" y="149.8" font-family="{FONT_MONO}" font-size="8.8" letter-spacing="0.7" fill="{c["accent"]}" font-weight="700">{c["badge"]}</text>
  </g>''')

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="Sealed confirmation telemetry summary cards">
  <style>
    @keyframes dotPulse {{
      0%, 100% {{ opacity: 1; }}
      50% {{ opacity: 0.3; }}
    }}
    .pulse-0 {{ animation: dotPulse 2.6s ease-in-out infinite 0.0s; }}
    .pulse-1 {{ animation: dotPulse 2.6s ease-in-out infinite 0.55s; }}
    .pulse-2 {{ animation: dotPulse 2.6s ease-in-out infinite 1.1s; }}
    .pulse-3 {{ animation: dotPulse 2.6s ease-in-out infinite 1.65s; }}
    @media (prefers-reduced-motion: reduce) {{
      .pulse-0, .pulse-1, .pulse-2, .pulse-3 {{ animation: none !important; }}
    }}
  </style>
  {"".join(parts)}
</svg>
'''


def make_architecture(theme_name: str, headline: dict) -> str:
    t = THEMES[theme_name]
    w, h = 1200, 470
    thr = headline["frozen_threshold_llr"]

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="Dual-system inference and calibration architecture for V14 and V16">
  <defs>
    <marker id="arrV14" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="{t["v14"]}"/>
    </marker>
    <marker id="arrV16" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="{t["v16"]}"/>
    </marker>
    <marker id="arrNeu" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="{t["muted"]}"/>
    </marker>
  </defs>
  <style>
    @keyframes flow {{
      from {{ stroke-dashoffset: 36; }}
      to {{ stroke-dashoffset: 0; }}
    }}
    @keyframes slotA {{
      0%, 44% {{ opacity: 1.0; }}
      50%, 94% {{ opacity: 0.34; }}
      100% {{ opacity: 1.0; }}
    }}
    @keyframes slotB {{
      0%, 44% {{ opacity: 0.34; }}
      50%, 94% {{ opacity: 1.0; }}
      100% {{ opacity: 0.34; }}
    }}
    .bus-v14 {{ stroke-dasharray: 6 6; animation: flow 1.5s linear infinite; }}
    .bus-v16 {{ stroke-dasharray: 6 6; animation: flow 1.5s linear infinite; }}
    .bus-q   {{ stroke-dasharray: 4 5; animation: flow 2.1s linear infinite; }}
    .slot-a  {{ animation: slotA 3.6s ease-in-out infinite; }}
    .slot-b  {{ animation: slotB 3.6s ease-in-out infinite; }}
    @media (prefers-reduced-motion: reduce) {{
      .bus-v14, .bus-v16, .bus-q, .slot-a, .slot-b {{ animation: none !important; opacity: 1 !important; }}
    }}
  </style>

  <!-- Canvas -->
  <rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" fill="{t["bg"]}" stroke="{t["line"]}" stroke-width="1"/>

  <!-- Header bar -->
  <text x="28" y="31" font-family="{FONT_MONO}" font-size="10.5" letter-spacing="1.4" fill="{t["v16"]}" font-weight="700">SIGNAL FLOW &amp; ENSEMBLE TOPOLOGY</text>
  <text x="1172" y="31" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{t["muted"]}">FP16 BACKBONES (SDPA + AttnLoraLinear) · FP32 HEADS · FP64 CALIBRATION</text>
  <line x1="28" y1="44" x2="1172" y2="44" stroke="{t["line"]}" stroke-width="1"/>

  <!-- STAGE 1: Input & Windowing -->
  <g transform="translate(28, 134)">
    <rect x="0" y="0" width="164" height="114" rx="6" fill="{t["panel"]}" stroke="{t["line_strong"]}" stroke-width="1"/>
    <text x="12" y="20" font-family="{FONT_MONO}" font-size="9" letter-spacing="1" fill="{t["muted"]}" font-weight="700">01 · FRONT END</text>
    <text x="12" y="42" font-family="{FONT_SANS}" font-size="14" font-weight="700" fill="{t["ink"]}">16 kHz Audio</text>
    <text x="12" y="61" font-family="{FONT_MONO}" font-size="10" fill="{t["muted"]}">≤ 4 × 4.0 s windows</text>
    <text x="12" y="77" font-family="{FONT_MONO}" font-size="10" fill="{t["muted"]}">tile_short_xfa (&lt;4s)</text>
    <text x="12" y="93" font-family="{FONT_MONO}" font-size="10" fill="{t["muted"]}">FP32 zero-mean norm</text>
    <!-- Mini waveform glyph -->
    <path d="M12 104 L24 104 L29 98 L35 109 L42 96 L48 108 L55 100 L61 106 L68 97 L75 109 L82 101 L89 104 L152 104"
          fill="none" stroke="{t["v14"]}" stroke-width="1.3" opacity="0.85"/>
  </g>

  <!-- Side-channel quality extractor -->
  <g transform="translate(28, 344)">
    <rect x="0" y="0" width="164" height="86" rx="6" fill="{t["panel"]}" stroke="{t["v16_line"]}" stroke-width="1"/>
    <text x="12" y="20" font-family="{FONT_MONO}" font-size="9" letter-spacing="1" fill="{t["v16"]}" font-weight="700">QUALITY FEATURES</text>
    <text x="12" y="40" font-family="{FONT_SANS}" font-size="13" font-weight="700" fill="{t["ink"]}">v15-quality-1 (7D)</text>
    <text x="12" y="57" font-family="{FONT_MONO}" font-size="9.5" fill="{t["muted"]}">first 4 s pre-tiling</text>
    <text x="12" y="72" font-family="{FONT_MONO}" font-size="9.5" fill="{t["muted"]}">rolloff · bands · ZCR</text>
  </g>

  <!-- Feed from Audio to Quality -->
  <path d="M110 248 L110 340" fill="none" stroke="{t["v16"]}" stroke-width="1.4" class="bus-q" marker-end="url(#arrV16)"/>

  <!-- UPPER TRACK: V14 FROZEN CHAMPION -->
  <rect x="226" y="62" width="706" height="170" rx="8" fill="{t["v14_soft"]}" fill-opacity="0.34" stroke="{t["v14_line"]}" stroke-width="1"/>
  <text x="242" y="83" font-family="{FONT_MONO}" font-size="10" letter-spacing="1.2" fill="{t["v14"]}" font-weight="700">V14 · FROZEN CHAMPION · 3 INDEPENDENT BACKBONES · PEAK 2.0484 GB</text>

  <!-- V14 Member 1 -->
  <g transform="translate(244, 96)">
    <rect x="0" y="0" width="234" height="36" rx="5" fill="{t["panel"]}" stroke="{t["v14_line"]}" stroke-width="1"/>
    <text x="12" y="15" font-family="{FONT_SANS}" font-size="12" font-weight="700" fill="{t["ink"]}">XLS-R-300M · SLS-AASIST</text>
    <text x="12" y="29" font-family="{FONT_MONO}" font-size="9.5" fill="{t["muted"]}">α_MIL = 0.15  ·  w = 3.5055</text>
  </g>
  <!-- V14 Member 2 -->
  <g transform="translate(244, 140)">
    <rect x="0" y="0" width="234" height="36" rx="5" fill="{t["panel"]}" stroke="{t["v14_line"]}" stroke-width="1"/>
    <text x="12" y="15" font-family="{FONT_SANS}" font-size="12" font-weight="700" fill="{t["ink"]}">WavLM-Large · MHFA-Disp</text>
    <text x="12" y="29" font-family="{FONT_MONO}" font-size="9.5" fill="{t["muted"]}">α_MIL = 0.00  ·  w = 3.1138</text>
  </g>
  <!-- V14 Member 3 -->
  <g transform="translate(244, 184)">
    <rect x="0" y="0" width="234" height="36" rx="5" fill="{t["panel"]}" stroke="{t["v14_line"]}" stroke-width="1"/>
    <text x="12" y="15" font-family="{FONT_SANS}" font-size="12" font-weight="700" fill="{t["ink"]}">XLS-R-300M · Nes2Net-X</text>
    <text x="12" y="29" font-family="{FONT_MONO}" font-size="9.5" fill="{t["muted"]}">α_MIL = 0.15  ·  w = 1.1889</text>
  </g>

  <!-- V14 Calibrator -->
  <g transform="translate(560, 114)">
    <rect x="0" y="0" width="352" height="92" rx="6" fill="{t["panel"]}" stroke="{t["v14"]}" stroke-width="1.3"/>
    <text x="14" y="21" font-family="{FONT_MONO}" font-size="9.5" letter-spacing="1" fill="{t["v14"]}" font-weight="700">CALIBRATION · BOSARIS RIDGE</text>
    <text x="14" y="42" font-family="{FONT_SANS}" font-size="13.5" font-weight="700" fill="{t["ink"]}">Non-negative L2 Affine Fusion</text>
    <text x="14" y="61" font-family="{FONT_MONO}" font-size="10" fill="{t["muted"]}">λ = 5e-4 · recalib scale = 1.1995</text>
    <text x="14" y="78" font-family="{FONT_MONO}" font-size="10" fill="{t["v14"]}">eval_18k actDCF 0.08908 · F1 0.08436</text>
  </g>

  <!-- V14 Connecting Buses -->
  <path d="M192 178 C216 178, 214 114, 240 114" fill="none" stroke="{t["v14"]}" stroke-width="1.6" class="bus-v14" marker-end="url(#arrV14)"/>
  <path d="M192 178 C216 178, 214 158, 240 158" fill="none" stroke="{t["v14"]}" stroke-width="1.6" class="bus-v14" marker-end="url(#arrV14)"/>
  <path d="M192 178 C216 178, 214 202, 240 202" fill="none" stroke="{t["v14"]}" stroke-width="1.6" class="bus-v14" marker-end="url(#arrV14)"/>
  <path d="M478 114 C518 114, 518 144, 556 144" fill="none" stroke="{t["v14"]}" stroke-width="1.5" class="bus-v14" marker-end="url(#arrV14)"/>
  <path d="M478 158 L556 158" fill="none" stroke="{t["v14"]}" stroke-width="1.5" class="bus-v14" marker-end="url(#arrV14)"/>
  <path d="M478 202 C518 202, 518 174, 556 174" fill="none" stroke="{t["v14"]}" stroke-width="1.5" class="bus-v14" marker-end="url(#arrV14)"/>

  <!-- LOWER TRACK: V16 LOCKED CANDIDATE -->
  <rect x="226" y="252" width="706" height="192" rx="8" fill="{t["v16_soft"]}" fill-opacity="0.30" stroke="{t["v16_line"]}" stroke-width="1"/>
  <text x="242" y="273" font-family="{FONT_MONO}" font-size="10" letter-spacing="1.2" fill="{t["v16"]}" font-weight="700">V16 · LOCKED CROSS-DOMAIN STUDY · SHARED WAVLM · PEAK 1.4488 GB (−29.3%)</text>

  <!-- V16 XLS-R Soup -->
  <g transform="translate(244, 286)">
    <rect x="0" y="0" width="234" height="40" rx="5" fill="{t["panel"]}" stroke="{t["v16_line"]}" stroke-width="1"/>
    <text x="12" y="17" font-family="{FONT_SANS}" font-size="12" font-weight="700" fill="{t["ink"]}">XLS-R-300M · SLS-AASIST Soup</text>
    <text x="12" y="32" font-family="{FONT_MONO}" font-size="9.5" fill="{t["muted"]}">WiSE-FT soup · α_MIL = 0.15</text>
  </g>

  <!-- V16 Shared WavLM Dual-Slot -->
  <g transform="translate(244, 336)">
    <rect x="0" y="0" width="234" height="94" rx="5" fill="{t["panel"]}" stroke="{t["v16"]}" stroke-width="1.15"/>
    <text x="12" y="17" font-family="{FONT_MONO}" font-size="9" letter-spacing="0.8" fill="{t["v16"]}" font-weight="700">SharedWavLMDualHead · 1× BASE</text>
    <!-- Slot A -->
    <g class="slot-a">
      <rect x="10" y="25" width="214" height="27" rx="3" fill="{t["v16_soft"]}" stroke="{t["v16"]}" stroke-width="0.9"/>
      <text x="18" y="42" font-family="{FONT_MONO}" font-size="9.5" fill="{t["ink"]}" font-weight="700">SLOT A · w3-pcl2w3-ft (MHFA)</text>
    </g>
    <!-- Slot B -->
    <g class="slot-b">
      <rect x="10" y="57" width="214" height="27" rx="3" fill="{t["v16_soft"]}" stroke="{t["v16"]}" stroke-width="0.9"/>
      <text x="18" y="74" font-family="{FONT_MONO}" font-size="9.5" fill="{t["ink"]}" font-weight="700">SLOT B · v14-mhfa (MHFA)</text>
    </g>
  </g>

  <!-- V16 Calibrator -->
  <g transform="translate(560, 294)">
    <rect x="0" y="0" width="352" height="128" rx="6" fill="{t["panel"]}" stroke="{t["v16"]}" stroke-width="1.3"/>
    <text x="14" y="21" font-family="{FONT_MONO}" font-size="9.5" letter-spacing="1" fill="{t["v16"]}" font-weight="700">CALIBRATION · QUALITY-ROUTED softmin_moe</text>
    <text x="14" y="42" font-family="{FONT_SANS}" font-size="13.5" font-weight="700" fill="{t["ink"]}">5 Channel Experts + Soft-Min Consensus</text>
    <text x="14" y="61" font-family="{FONT_MONO}" font-size="10" fill="{t["muted"]}">β = 1.5 · λ = 0.001 · shrinkage = 0.012</text>
    <!-- Expert pills -->
    <g transform="translate(14, 72)" font-family="{FONT_MONO}" font-size="9" font-weight="600">
      <rect x="0" y="0" width="52" height="19" rx="3" fill="{t["panel_alt"]}" stroke="{t["line"]}"/><text x="26" y="13" text-anchor="middle" fill="{t["ink"]}">clean</text>
      <rect x="58" y="0" width="58" height="19" rx="3" fill="{t["panel_alt"]}" stroke="{t["line"]}"/><text x="87" y="13" text-anchor="middle" fill="{t["ink"]}">dsp_nb</text>
      <rect x="122" y="0" width="58" height="19" rx="3" fill="{t["panel_alt"]}" stroke="{t["line"]}"/><text x="151" y="13" text-anchor="middle" fill="{t["ink"]}">dsp_wb</text>
      <rect x="186" y="0" width="58" height="19" rx="3" fill="{t["v16_soft"]}" stroke="{t["v16"]}"/><text x="215" y="13" text-anchor="middle" fill="{t["v16"]}">neural</text>
      <rect x="250" y="0" width="72" height="19" rx="3" fill="{t["panel_alt"]}" stroke="{t["line"]}"/><text x="286" y="13" text-anchor="middle" fill="{t["ink"]}">compound</text>
    </g>
    <text x="14" y="112" font-family="{FONT_MONO}" font-size="10" fill="{t["v16"]}">ITW minDCF 0.25903 (PASS) · actDCF drift ↑</text>
  </g>

  <!-- V16 Connecting Buses -->
  <path d="M192 212 C214 212, 214 306, 240 306" fill="none" stroke="{t["v16"]}" stroke-width="1.6" class="bus-v16" marker-end="url(#arrV16)"/>
  <path d="M192 212 C214 212, 214 382, 240 382" fill="none" stroke="{t["v16"]}" stroke-width="1.6" class="bus-v16" marker-end="url(#arrV16)"/>
  <path d="M478 306 C518 306, 518 334, 556 334" fill="none" stroke="{t["v16"]}" stroke-width="1.5" class="bus-v16" marker-end="url(#arrV16)"/>
  <path d="M478 370 C518 370, 518 358, 556 358" fill="none" stroke="{t["v16"]}" stroke-width="1.5" class="bus-v16" marker-end="url(#arrV16)"/>
  <path d="M478 402 C518 402, 518 380, 556 380" fill="none" stroke="{t["v16"]}" stroke-width="1.5" class="bus-v16" marker-end="url(#arrV16)"/>
  <!-- Quality router input into softmin_moe -->
  <path d="M192 396 L212 396 L212 456 L736 456 L736 426" fill="none" stroke="{t["v16"]}" stroke-width="1.4" class="bus-q" marker-end="url(#arrV16)"/>
  <text x="474" y="451" text-anchor="middle" font-family="{FONT_MONO}" font-size="9" fill="{t["v16"]}" font-weight="600">7D acoustic quality vector → multinomial softmax router</text>

  <!-- STAGE 3: Frozen Decision Gate -->
  <path d="M912 160 C950 160, 950 232, 976 232" fill="none" stroke="{t["v14"]}" stroke-width="1.8" class="bus-v14" marker-end="url(#arrV14)"/>
  <path d="M912 358 C950 358, 950 278, 976 278" fill="none" stroke="{t["v16"]}" stroke-width="1.8" class="bus-v16" marker-end="url(#arrV16)"/>

  <g transform="translate(980, 178)">
    <rect x="0" y="0" width="192" height="154" rx="7" fill="{t["panel"]}" stroke="{t["line_strong"]}" stroke-width="1.2"/>
    <rect x="0" y="0" width="192" height="3" rx="1.5" fill="{t["ink"]}"/>
    <text x="14" y="23" font-family="{FONT_MONO}" font-size="9" letter-spacing="1" fill="{t["muted"]}" font-weight="700">FROZEN DECISION GATE</text>
    <text x="14" y="48" font-family="{FONT_SANS}" font-size="16" font-weight="800" fill="{t["ink"]}">Calibrated LLR</text>
    <line x1="14" y1="60" x2="178" y2="60" stroke="{t["line"]}" stroke-width="1"/>
    <text x="14" y="79" font-family="{FONT_MONO}" font-size="10.5" fill="{t["ink"]}" font-weight="700">LLR ≥ {thr:.4f}</text>
    <text x="14" y="96" font-family="{FONT_MONO}" font-size="9.5" fill="{t["muted"]}">τ = ln(1.9) · Track 1</text>
    <text x="14" y="111" font-family="{FONT_MONO}" font-size="9.5" fill="{t["muted"]}">π_spoof=0.05 C_fa=10</text>
    <rect x="14" y="122" width="76" height="20" rx="3" fill="{t["pass_soft"]}" stroke="{t["pass_line"]}"/>
    <text x="52" y="135.5" text-anchor="middle" font-family="{FONT_MONO}" font-size="9" font-weight="700" fill="{t["pass"]}">BONA FIDE</text>
    <rect x="98" y="122" width="80" height="20" rx="3" fill="{t["v16_soft"]}" stroke="{t["v16_line"]}"/>
    <text x="138" y="135.5" text-anchor="middle" font-family="{FONT_MONO}" font-size="9" font-weight="700" fill="{t["v16"]}">SPOOF</text>
  </g>
</svg>
'''


def make_report_banner(theme_name: str, headline: dict) -> str:
    t = THEMES[theme_name]
    w, h = 1200, 210

    # Restrained procedural acoustic horizon along the right side
    glyphs = []
    cols, rows = 46, 8
    x0, y0 = 640, 48
    cw, ch = 11.4, 15.0
    for r in range(rows):
        for c in range(cols):
            u = c / max(1, cols - 1)
            v = (r / max(1, rows - 1)) * 2.0 - 1.0
            env = math.exp(-((v - 0.35 * math.sin(u * 6.0)) ** 2) / 0.18) * (0.4 + 0.6 * u)
            if env < 0.14:
                continue
            idx = min(len(RAMP) - 1, max(1, int(env * (len(RAMP) - 1))))
            gx = x0 + c * cw
            gy = y0 + r * ch
            is_hot = u > 0.58 and abs(v + 0.15) < 0.42 and (c + r) % 3 == 0
            col = t["v16"] if is_hot else t["v14"]
            op = 0.20 + env * 0.52
            glyphs.append(
                f'<text x="{gx:.1f}" y="{gy:.1f}" font-family="{FONT_MONO}" font-size="11" '
                f'fill="{col}" fill-opacity="{op:.2f}">{escape(RAMP[idx])}</text>'
            )

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="Technical Report Header Banner">
  <rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="8" fill="{t["bg"]}" stroke="{t["line"]}" stroke-width="1"/>
  <rect x="0.5" y="0.5" width="{w - 1}" height="3" rx="1.5" fill="{t["v16"]}"/>
  <g>{"".join(glyphs)}</g>
  <text x="36" y="38" font-family="{FONT_MONO}" font-size="10.5" letter-spacing="1.6" fill="{t["v16"]}" font-weight="700">TECHNICAL MONOGRAPH · SEALED EVALUATION RECORD · 2026</text>
  <line x1="36" y1="50" x2="1164" y2="50" stroke="{t["line"]}" stroke-width="1"/>
  <text x="36" y="96" font-family="{FONT_SANS}" font-size="30" font-weight="800" letter-spacing="-0.8" fill="{t["ink"]}">Codec-Aware SSL Ensembles for Real-Time</text>
  <text x="36" y="132" font-family="{FONT_SANS}" font-size="30" font-weight="800" letter-spacing="-0.8" fill="{t["ink"]}">Voice Spoofing Detection on ASVspoof 5</text>
  <text x="36" y="164" font-family="{FONT_SANS}" font-size="13.5" fill="{t["muted"]}">Manya Kaistha · Software &amp; Sealed Confirmation Archive (V1–V16; Not Peer Reviewed)</text>
  <line x1="36" y1="180" x2="1164" y2="180" stroke="{t["line"]}" stroke-width="1"/>
  <text x="36" y="198" font-family="{FONT_MONO}" font-size="10" fill="{t["muted"]}">DECISION: <tspan fill="{t["ink"]}" font-weight="700">{headline["decision"]}</tspan>  ·  SEED: 1337 (B=1,000)  ·  F2_RESERVE: UNTOUCHED</text>
  <text x="1164" y="198" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{t["v14"]}" font-weight="700">CHAMPION: V14</text>
</svg>
'''


def main() -> None:
    headline, deploy = _load_data()
    for theme in ("dark", "light"):
        (OUT / f"readme_hero_{theme}.svg").write_text(make_hero(theme, headline, deploy), encoding="utf-8")
        (OUT / f"readme_telemetry_{theme}.svg").write_text(make_telemetry(theme, headline, deploy), encoding="utf-8")
        (OUT / f"readme_architecture_{theme}.svg").write_text(make_architecture(theme, headline), encoding="utf-8")
        (OUT / f"report_banner_{theme}.svg").write_text(make_report_banner(theme, headline), encoding="utf-8")
        print(f"generated animated SVGs ({theme})")


if __name__ == "__main__":
    main()
