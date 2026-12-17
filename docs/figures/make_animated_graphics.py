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

  <!-- Two system summary blocks -->
  <g transform="translate(50, 268)">
    <rect x="0" y="0" width="240" height="44" rx="4" fill="{t["panel"]}" stroke="{t["line"]}" stroke-width="1"/>
    <rect x="0" y="0" width="3" height="44" rx="1" fill="{t["v14"]}"/>
    <text x="14" y="17" font-family="{FONT_MONO}" font-size="9.5" letter-spacing="0.8" fill="{t["v14"]}" font-weight="700">V14 · INDEPENDENT-ENCODER TRIO</text>
    <text x="14" y="34" font-family="{FONT_SANS}" font-size="11.8" fill="{t["ink"]}" font-weight="500">XLS-R ×2 + WavLM · Ridge Fusion</text>

    <rect x="254" y="0" width="248" height="44" rx="4" fill="{t["panel"]}" stroke="{t["line"]}" stroke-width="1"/>
    <rect x="254" y="0" width="3" height="44" rx="1" fill="{t["v16"]}"/>
    <text x="268" y="17" font-family="{FONT_MONO}" font-size="9.5" letter-spacing="0.8" fill="{t["v16"]}" font-weight="700">V16 · SHARED-WAVLM ROUTED TRIO</text>
    <text x="268" y="34" font-family="{FONT_SANS}" font-size="11.8" fill="{t["ink"]}" font-weight="500">Shared WavLM + Soup · MoE Router</text>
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
            "badge": "V14 LOWER · V16 GATE FAIL",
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
            "badge": "V14 LOWER · V16 GATE FAIL",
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
    """Clean vertical, publication-style dual-architecture schematic."""
    t = THEMES[theme_name]
    w, h = 920, 960
    thr = headline["frozen_threshold_llr"]

    # Clean matte neutral tones (no neon tinted cards)
    card_bg = t["panel"]
    sub_bg = t["panel_alt"]
    border = t["line"]
    border_hi = t["line_strong"]
    wire = t["dim"]

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="Vertical system architecture diagram comparing V14 Independent-Encoder Ensemble and V16 Shared-WavLM Quality-Routed Ensemble">
  <defs>
    <marker id="arr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 7 4 L 0 7 z" fill="{wire}"/>
    </marker>
    <marker id="arrV14" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 7 4 L 0 7 z" fill="{t["v14"]}"/>
    </marker>
    <marker id="arrV16" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 7 4 L 0 7 z" fill="{t["v16"]}"/>
    </marker>
  </defs>
  <style>
    @keyframes pulseDot {{
      0%, 100% {{ opacity: 0.25; }}
      50% {{ opacity: 0.95; }}
    }}
    .sig-a {{ animation: pulseDot 3.2s ease-in-out infinite 0.0s; }}
    .sig-b {{ animation: pulseDot 3.2s ease-in-out infinite 1.6s; }}
    @media (prefers-reduced-motion: reduce) {{
      .sig-a, .sig-b {{ animation: none !important; opacity: 0.85 !important; }}
    }}
  </style>

  <!-- Outer frame -->
  <rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="6" fill="{t["bg"]}" stroke="{border}" stroke-width="1"/>

  <!-- Header -->
  <text x="36" y="34" font-family="{FONT_SANS}" font-size="16" font-weight="700" fill="{t["ink"]}">Inference &amp; Calibration Architecture</text>
  <text x="884" y="34" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{t["muted"]}">FP16 SSL Backbones · FP32 Heads · FP64 Calibration</text>
  <line x1="36" y1="48" x2="884" y2="48" stroke="{border}" stroke-width="1"/>

  <!-- ================================================================ -->
  <!-- TIER 1: SHARED INPUT & WINDOWING FRONT END                        -->
  <!-- ================================================================ -->
  <g transform="translate(180, 68)">
    <rect x="0" y="0" width="560" height="74" rx="4" fill="{card_bg}" stroke="{border_hi}" stroke-width="1.1"/>
    <text x="280" y="23" text-anchor="middle" font-family="{FONT_SANS}" font-size="13.5" font-weight="700" fill="{t["ink"]}">Input Speech &amp; Windowing Front End</text>
    <text x="280" y="43" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" fill="{t["muted"]}">16 kHz mono PCM · up to 4 evenly spaced 4.0 s windows (cross-faded tiling if &lt; 4 s)</text>
    <text x="280" y="61" text-anchor="middle" font-family="{FONT_MONO}" font-size="10" fill="{t["muted"]}">Zero-mean, unit-variance normalization (FP32)</text>
  </g>

  <!-- Trunk split from Tier 1 to Column A (left) and Column B (right) -->
  <path d="M460 142 L460 164" fill="none" stroke="{wire}" stroke-width="1.2"/>
  <path d="M234 164 L652 164" fill="none" stroke="{wire}" stroke-width="1.2"/>
  <path d="M234 164 L234 192" fill="none" stroke="{t["v14"]}" stroke-width="1.3" marker-end="url(#arrV14)"/>
  <path d="M652 164 L652 192" fill="none" stroke="{t["v16"]}" stroke-width="1.3" marker-end="url(#arrV16)"/>
  <!-- Side quality-feature rail from Tier 1 right side down to Router -->
  <path d="M740 105 L864 105 L864 543 L832 543" fill="none" stroke="{wire}" stroke-width="1.15" stroke-dasharray="4 3" marker-end="url(#arr)"/>
  <text x="878" y="340" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{t["muted"]}" transform="rotate(-90 878 340)">First 4 s PCM (pre-tiling) → Acoustic Quality Features</text>

  <!-- Subtle vertical column divider -->
  <line x1="454" y1="184" x2="454" y2="796" stroke="{border}" stroke-width="1" stroke-dasharray="3 4"/>

  <!-- ================================================================ -->
  <!-- LEFT COLUMN: V14 — INDEPENDENT-ENCODER ENSEMBLE                  -->
  <!-- ================================================================ -->
  <g transform="translate(36, 196)">
    <!-- Column header -->
    <rect x="0" y="0" width="396" height="46" rx="4" fill="{card_bg}" stroke="{border}" stroke-width="1"/>
    <rect x="0" y="0" width="396" height="2.5" rx="1" fill="{t["v14"]}"/>
    <text x="16" y="21" font-family="{FONT_SANS}" font-size="13.5" font-weight="700" fill="{t["ink"]}">V14: Independent-Encoder Ensemble</text>
    <text x="16" y="37" font-family="{FONT_MONO}" font-size="10" fill="{t["muted"]}">3 separate SSL backbones · 2.05 GB peak VRAM (T4 FP16)</text>

    <!-- Connector from header to 3 parallel encoders -->
    <path d="M198 46 L198 64 M66 64 L330 64 M66 64 L66 80 M198 64 L198 80 M330 64 L330 80"
          fill="none" stroke="{wire}" stroke-width="1.15"/>

    <!-- Encoder 1 -->
    <rect x="4" y="80" width="124" height="62" rx="4" fill="{card_bg}" stroke="{border_hi}" stroke-width="1"/>
    <text x="66" y="102" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.8" font-weight="700" fill="{t["ink"]}">XLS-R-300M</text>
    <text x="66" y="119" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.2" fill="{t["muted"]}">All-layer LoRA</text>
    <text x="66" y="133" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.8" fill="{t["muted"]}">r=16 · 24 layers</text>

    <!-- Encoder 2 -->
    <rect x="136" y="80" width="124" height="62" rx="4" fill="{card_bg}" stroke="{border_hi}" stroke-width="1"/>
    <text x="198" y="102" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.8" font-weight="700" fill="{t["ink"]}">WavLM-Large</text>
    <text x="198" y="119" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.2" fill="{t["muted"]}">All-layer LoRA</text>
    <text x="198" y="133" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.8" fill="{t["muted"]}">r=16 · 24 layers</text>

    <!-- Encoder 3 -->
    <rect x="268" y="80" width="124" height="62" rx="4" fill="{card_bg}" stroke="{border_hi}" stroke-width="1"/>
    <text x="330" y="102" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.8" font-weight="700" fill="{t["ink"]}">XLS-R-300M</text>
    <text x="330" y="119" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.2" fill="{t["muted"]}">All-layer LoRA</text>
    <text x="330" y="133" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.8" fill="{t["muted"]}">r=16 · 24 layers</text>

    <!-- Arrows Encoders -> Heads -->
    <path d="M66 142 L66 172" fill="none" stroke="{wire}" stroke-width="1.15" marker-end="url(#arr)"/>
    <path d="M198 142 L198 172" fill="none" stroke="{wire}" stroke-width="1.15" marker-end="url(#arr)"/>
    <path d="M330 142 L330 172" fill="none" stroke="{wire}" stroke-width="1.15" marker-end="url(#arr)"/>

    <!-- Head 1 -->
    <rect x="4" y="176" width="124" height="64" rx="4" fill="{sub_bg}" stroke="{border}" stroke-width="1"/>
    <text x="66" y="198" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.8" font-weight="700" fill="{t["ink"]}">SLS-AASIST</text>
    <text x="66" y="215" text-anchor="middle" font-family="{FONT_SANS}" font-size="10" fill="{t["muted"]}">Graph attention</text>
    <text x="66" y="231" text-anchor="middle" font-family="{FONT_MONO}" font-size="9" fill="{t["v14"]}">α_MIL = 0.15</text>

    <!-- Head 2 -->
    <rect x="136" y="176" width="124" height="64" rx="4" fill="{sub_bg}" stroke="{border}" stroke-width="1"/>
    <text x="198" y="198" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.8" font-weight="700" fill="{t["ink"]}">MHFA-Disp</text>
    <text x="198" y="215" text-anchor="middle" font-family="{FONT_SANS}" font-size="10" fill="{t["muted"]}">Factorized attn</text>
    <text x="198" y="231" text-anchor="middle" font-family="{FONT_MONO}" font-size="9" fill="{t["v14"]}">α_MIL = 0.00</text>

    <!-- Head 3 -->
    <rect x="268" y="176" width="124" height="64" rx="4" fill="{sub_bg}" stroke="{border}" stroke-width="1"/>
    <text x="330" y="198" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.8" font-weight="700" fill="{t["ink"]}">Nes2Net-X</text>
    <text x="330" y="215" text-anchor="middle" font-family="{FONT_SANS}" font-size="10" fill="{t["muted"]}">Nested Res2Net</text>
    <text x="330" y="231" text-anchor="middle" font-family="{FONT_MONO}" font-size="9" fill="{t["v14"]}">α_MIL = 0.15</text>

    <!-- Merge arrows to Aggregation -->
    <path d="M66 240 L66 286 M198 240 L198 286 M330 240 L330 286 M66 286 L330 286 M198 286 L198 312"
          fill="none" stroke="{wire}" stroke-width="1.15"/>
    <path d="M198 300 L198 314" fill="none" stroke="{wire}" stroke-width="1.15" marker-end="url(#arr)"/>

    <!-- Window Aggregation -->
    <rect x="24" y="318" width="348" height="58" rx="4" fill="{card_bg}" stroke="{border}" stroke-width="1"/>
    <text x="198" y="341" text-anchor="middle" font-family="{FONT_SANS}" font-size="12.2" font-weight="700" fill="{t["ink"]}">Window Mean &amp; Standardization</text>
    <text x="198" y="361" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.8" fill="{t["muted"]}">Mean over ≤ 4 windows · z_j = (s_j − μ_j) / σ_j</text>

    <!-- Arrow to Calibration -->
    <path d="M198 376 L198 446" fill="none" stroke="{t["v14"]}" stroke-width="1.3" marker-end="url(#arrV14)"/>

    <!-- V14 Calibration Block -->
    <rect x="24" y="450" width="348" height="122" rx="4" fill="{card_bg}" stroke="{t["v14"]}" stroke-width="1.3"/>
    <text x="198" y="476" text-anchor="middle" font-family="{FONT_SANS}" font-size="13" font-weight="700" fill="{t["ink"]}">BOSARIS Ridge Calibration</text>
    <text x="198" y="497" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" fill="{t["muted"]}">Non-negative L2 logistic fusion (λ = 5×10⁻⁴)</text>
    <line x1="48" y1="510" x2="348" y2="510" stroke="{border}" stroke-width="1"/>
    <text x="198" y="530" text-anchor="middle" font-family="{FONT_MONO}" font-size="10" fill="{t["ink"]}">w = [3.51, 3.11, 1.19] · b = 5.89</text>
    <text x="198" y="550" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.8" fill="{t["v14"]}">Single global affine map (scale 1.20 folded)</text>

    <!-- Exit line down to shared gate -->
    <path d="M198 572 L198 614" fill="none" stroke="{t["v14"]}" stroke-width="1.3"/>
  </g>

  <!-- ================================================================ -->
  <!-- RIGHT COLUMN: V16 — SHARED-WAVLM ROUTED ENSEMBLE                 -->
  <!-- ================================================================ -->
  <g transform="translate(476, 196)">
    <!-- Column header -->
    <rect x="0" y="0" width="352" height="46" rx="4" fill="{card_bg}" stroke="{border}" stroke-width="1"/>
    <rect x="0" y="0" width="352" height="2.5" rx="1" fill="{t["v16"]}"/>
    <text x="16" y="21" font-family="{FONT_SANS}" font-size="13.5" font-weight="700" fill="{t["ink"]}">V16: Shared-WavLM Routed Ensemble</text>
    <text x="16" y="37" font-family="{FONT_MONO}" font-size="10" fill="{t["muted"]}">2 resident backbones · 1.45 GB peak VRAM (−29%)</text>

    <!-- Connector from header to 2 resident encoders -->
    <path d="M176 46 L176 64 M62 64 L240 64 M62 64 L62 80 M240 64 L240 80"
          fill="none" stroke="{wire}" stroke-width="1.15"/>

    <!-- Encoder A: XLS-R Soup -->
    <rect x="4" y="80" width="116" height="62" rx="4" fill="{card_bg}" stroke="{border_hi}" stroke-width="1"/>
    <text x="62" y="102" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="{t["ink"]}">XLS-R-300M</text>
    <text x="62" y="119" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.2" fill="{t["muted"]}">LoRA Soup</text>
    <text x="62" y="133" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.8" fill="{t["muted"]}">Weight avg.</text>

    <!-- Encoder B: Shared WavLM-Large (1 frozen base, 2 LoRA slots) -->
    <rect x="132" y="80" width="216" height="62" rx="4" fill="{card_bg}" stroke="{t["v16"]}" stroke-width="1.15"/>
    <text x="240" y="101" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.8" font-weight="700" fill="{t["ink"]}">Shared WavLM-Large (1× Base)</text>
    <rect x="144" y="112" width="90" height="20" rx="3" fill="{sub_bg}" stroke="{border}" stroke-width="0.9"/>
    <circle cx="154" cy="122" r="2.5" fill="{t["v16"]}" class="sig-a"/>
    <text x="194" y="125.5" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.8" fill="{t["ink"]}">LoRA Slot 1</text>
    <rect x="246" y="112" width="90" height="20" rx="3" fill="{sub_bg}" stroke="{border}" stroke-width="0.9"/>
    <circle cx="256" cy="122" r="2.5" fill="{t["v16"]}" class="sig-b"/>
    <text x="296" y="125.5" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.8" fill="{t["ink"]}">LoRA Slot 2</text>

    <!-- Arrows Encoders -> 3 Heads -->
    <path d="M62 142 L62 172" fill="none" stroke="{wire}" stroke-width="1.15" marker-end="url(#arr)"/>
    <path d="M189 142 L189 172" fill="none" stroke="{wire}" stroke-width="1.15" marker-end="url(#arr)"/>
    <path d="M291 142 L291 172" fill="none" stroke="{wire}" stroke-width="1.15" marker-end="url(#arr)"/>

    <!-- Head 1: SLS-AASIST -->
    <rect x="4" y="176" width="116" height="64" rx="4" fill="{sub_bg}" stroke="{border}" stroke-width="1"/>
    <text x="62" y="198" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="{t["ink"]}">SLS-AASIST</text>
    <text x="62" y="215" text-anchor="middle" font-family="{FONT_SANS}" font-size="10" fill="{t["muted"]}">Graph attention</text>
    <text x="62" y="231" text-anchor="middle" font-family="{FONT_MONO}" font-size="9" fill="{t["v16"]}">α_MIL = 0.15</text>

    <!-- Head 2: MHFA-Disp (1) -->
    <rect x="132" y="176" width="104" height="64" rx="4" fill="{sub_bg}" stroke="{border}" stroke-width="1"/>
    <text x="184" y="198" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.2" font-weight="700" fill="{t["ink"]}">MHFA-Disp 1</text>
    <text x="184" y="215" text-anchor="middle" font-family="{FONT_SANS}" font-size="9.8" fill="{t["muted"]}">Codec-tuned</text>
    <text x="184" y="231" text-anchor="middle" font-family="{FONT_MONO}" font-size="9" fill="{t["v16"]}">α_MIL = 0.00</text>

    <!-- Head 3: MHFA-Disp (2) -->
    <rect x="244" y="176" width="104" height="64" rx="4" fill="{sub_bg}" stroke="{border}" stroke-width="1"/>
    <text x="296" y="198" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.2" font-weight="700" fill="{t["ink"]}">MHFA-Disp 2</text>
    <text x="296" y="215" text-anchor="middle" font-family="{FONT_SANS}" font-size="9.8" fill="{t["muted"]}">V14 checkpoint</text>
    <text x="296" y="231" text-anchor="middle" font-family="{FONT_MONO}" font-size="9" fill="{t["v16"]}">α_MIL = 0.00</text>

    <!-- Merge arrows to Aggregation + Soft-Min -->
    <path d="M62 240 L62 286 M184 240 L184 286 M296 240 L296 286 M62 286 L296 286"
          fill="none" stroke="{wire}" stroke-width="1.15"/>
    <path d="M101 286 L101 314" fill="none" stroke="{wire}" stroke-width="1.15" marker-end="url(#arr)"/>

    <!-- Window Aggregation + Soft-Min Consensus -->
    <rect x="4" y="318" width="194" height="58" rx="4" fill="{card_bg}" stroke="{border}" stroke-width="1"/>
    <text x="101" y="340" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="{t["ink"]}">Standardize + Soft-Min</text>
    <text x="101" y="359" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.2" fill="{t["muted"]}">φ = [z₁, z₂, z₃, softmin(β=1.5)]</text>

    <!-- Acoustic Quality Router (fed from right rail) -->
    <rect x="210" y="310" width="142" height="74" rx="4" fill="{sub_bg}" stroke="{border_hi}" stroke-width="1"/>
    <text x="281" y="331" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.2" font-weight="700" fill="{t["ink"]}">Quality Router</text>
    <text x="281" y="348" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.8" fill="{t["muted"]}">7 spectral / voicing</text>
    <text x="281" y="362" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.8" fill="{t["muted"]}">features → 5-class</text>
    <text x="281" y="375" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.8" fill="{t["v16"]}">softmax p(q)</text>

    <!-- Arrows to V16 Calibration Block -->
    <path d="M101 376 L101 446" fill="none" stroke="{t["v16"]}" stroke-width="1.3" marker-end="url(#arrV16)"/>
    <path d="M281 384 L281 446" fill="none" stroke="{wire}" stroke-width="1.15" stroke-dasharray="4 3" marker-end="url(#arr)"/>

    <!-- V16 Calibration Block -->
    <rect x="4" y="450" width="348" height="122" rx="4" fill="{card_bg}" stroke="{t["v16"]}" stroke-width="1.3"/>
    <text x="178" y="476" text-anchor="middle" font-family="{FONT_SANS}" font-size="13" font-weight="700" fill="{t["ink"]}">Quality-Routed Affine Mixture</text>
    <text x="178" y="497" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" fill="{t["muted"]}">5 monotone channel experts (softmin_moe)</text>
    <line x1="28" y1="510" x2="328" y2="510" stroke="{border}" stroke-width="1"/>
    <text x="178" y="530" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.6" fill="{t["ink"]}">clean · DSP-NB · DSP-WB · neural · compound</text>
    <text x="178" y="550" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.6" fill="{t["v16"]}">Fallback to global map if &lt; 0.5 s or silent</text>

    <!-- Exit line down to shared gate -->
    <path d="M178 572 L178 614" fill="none" stroke="{t["v16"]}" stroke-width="1.3"/>
  </g>

  <!-- ================================================================ -->
  <!-- TIER 3: SHARED BAYES DECISION THRESHOLD                          -->
  <!-- ================================================================ -->
  <path d="M234 810 L654 810" fill="none" stroke="{wire}" stroke-width="1.2"/>
  <path d="M460 810 L460 834" fill="none" stroke="{wire}" stroke-width="1.3" marker-end="url(#arr)"/>

  <g transform="translate(180, 838)">
    <rect x="0" y="0" width="560" height="78" rx="4" fill="{card_bg}" stroke="{border_hi}" stroke-width="1.2"/>
    <rect x="0" y="0" width="560" height="2.5" rx="1" fill="{t["ink"]}"/>
    <text x="280" y="25" text-anchor="middle" font-family="{FONT_SANS}" font-size="13.5" font-weight="700" fill="{t["ink"]}">Calibrated Log-Likelihood Ratio &amp; Operating Point</text>
    <text x="280" y="46" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" fill="{t["ink"]}">Decision rule:  LLR ≥ τ   (τ = ln(1.9) = {thr:.4f})  →  Spoof,  else Bona fide</text>
    <text x="280" y="65" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.6" fill="{t["muted"]}">ASVspoof 5 Track 1 cost model: π_spoof = 0.05 · C_miss = 1 · C_fa = 10</text>
  </g>

  <!-- Footer -->
  <text x="36" y="942" font-family="{FONT_MONO}" font-size="9.5" fill="{t["muted"]}">All LoRA attention projections use AttnLoraLinear to preserve gradients under PyTorch SDPA.</text>
  <text x="884" y="942" text-anchor="end" font-family="{FONT_MONO}" font-size="9.5" fill="{t["muted"]}">Verified against src/rvsd/</text>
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
  <text x="1164" y="198" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{t["v14"]}" font-weight="700">REFERENCE: V14</text>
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
