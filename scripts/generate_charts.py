#!/usr/bin/env python3
"""Generate all GitHub-optimized charts for the Nanbeige 3B Tesla P100 study.

Reads measured data from results/*.json (plus llama-bench measurements recorded
in the study) and writes high-DPI PNGs to charts/ sized for comfortable inline
reading on GitHub (~1.7-1.9 aspect ratio, generous typography).
"""

from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CHARTS = ROOT / "charts"
CHARTS.mkdir(exist_ok=True)

# Clean, accessible editorial palette
C_BLUE = "#2563EB"
C_TEAL = "#0D9488"
C_GREEN = "#16A34A"
C_AMBER = "#D97706"
C_ORANGE = "#EA580C"
C_RED = "#DC2626"
C_PURPLE = "#7C3AED"
C_SLATE = "#64748B"
C_DARK = "#0F172A"
C_MUTED = "#475569"
C_GRID = "#E2E8F0"
C_BG = "#FFFFFF"
C_PANEL = "#F8FAFC"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.facecolor": C_BG,
    "figure.facecolor": C_BG,
    "text.color": C_DARK,
    "axes.labelcolor": C_DARK,
    "xtick.color": C_MUTED,
    "ytick.color": C_MUTED,
    "grid.color": C_GRID,
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "legend.framealpha": 0.95,
    "legend.edgecolor": "#CBD5E1",
})


def style_ax(ax, grid_axis="x"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(axis=grid_axis, alpha=0.85)


def make_chart_00_hero():
    """Hero chart: (Left) Fidelity vs Speed Pareto frontier, (Right) 16 GB VRAM budget."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 8.0), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(left=0.07, right=0.97, top=0.84, bottom=0.16, wspace=0.35)

    fig.suptitle(
        "Tesla P100 (16 GB) Decision Map: Fidelity vs. Speed & VRAM Fit",
        fontsize=17, fontweight="bold", y=0.96, color=C_DARK,
    )
    fig.text(
        0.5, 0.905,
        "Nanbeige4.3-3B on build-p100-fa  |  Fidelity = WikiText-2 Top-1 agreement vs. Q8_0 (f16/f16 KV)",
        ha="center", fontsize=11.5, color=C_MUTED,
    )

    # --- LEFT PANEL: Fidelity vs 4K Decode Speed (Pareto frontier) ---
    style_ax(ax1, grid_axis="both")
    ax1.set_title("Fidelity vs. Decode Speed (top-right is better)", fontsize=13.5, fontweight="bold", pad=12)

    # Sweet-spot shading
    rect = mpatches.FancyBboxPatch(
        (38.0, 87.8), 9.2, 9.7,
        boxstyle="round,pad=0.3", facecolor="#ECFDF5", edgecolor="#A7F3D0", linewidth=1.2, zorder=0
    )
    ax1.add_patch(rect)
    ax1.text(46.9, 96.7, "128K Sweet Spot", ha="right", va="top", fontsize=10, fontweight="bold", color="#047857")

    # Exact measured combined configs (from 128k_matrix.json, 256k_matrix.json, wikitext2_kld.json)
    # Format: (label, speed_4k, top1_pct, kld, color, marker, text_x, text_y, ha, use_arrow, is_winner)
    points = [
        ("Q8_0 + q8/q5_1\n(128K, slow pp)", 37.9, 96.37, 0.019, C_AMBER, "o", 37.3, 95.8, "right", False, False),
        ("Q8_0 + q8/q4\n(128K fidelity)", 38.7, 93.48, 0.049, C_BLUE, "D", 39.2, 95.3, "left", False, True),
        ("Q6_K + q8/q4\n(128K balanced)", 42.1, 91.77, 0.062, C_TEAL, "D", 41.8, 89.3, "center", True, True),
        ("Q4_K_M + q8/q8\n(128K fastest)", 46.2, 88.72, 0.084, C_GREEN, "D", 47.3, 91.3, "right", False, True),
        ("Q8_0 + q5_1/q5_1", 35.7, 92.28, 0.065, C_SLATE, "o", 35.7, 90.6, "center", False, False),
        ("Q8_0 + q4/q4", 38.9, 86.88, 0.144, C_SLATE, "o", 38.5, 86.6, "right", False, False),
        ("Q4_K_M + q4/q4\n(256K pure VRAM)", 45.6, 83.23, 0.191, C_PURPLE, "s", 45.3, 85.8, "center", True, True),
        # Weight-only KLD floor (+q8/q8 KV adds ~0.002 KLD)
        ("IQ4_XS + q8/q8*", 44.0, 83.14, 0.147, C_ORANGE, "^", 43.3, 82.0, "right", True, False),
        ("IQ3_M + q8/q8*", 40.8, 76.71, 0.290, C_RED, "^", 41.25, 76.7, "left", False, False),
        ("IQ3_S + q8/q8*", 41.0, 71.38, 0.420, C_RED, "^", 41.45, 71.5, "left", False, False),
    ]

    # Pareto frontier line across the 3 main fast-tier 128K winners
    pareto_x = [38.7, 42.1, 46.2]
    pareto_y = [93.48, 91.77, 88.72]
    ax1.plot(pareto_x, pareto_y, linestyle="-", color=C_TEAL, linewidth=2.2, alpha=0.65, zorder=2)

    for label, x, y, kld, col, mk, tx, ty, ha, use_arrow, winner in points:
        sz = 125 if winner else 78
        edge = C_DARK if winner else "white"
        lw = 1.4 if winner else 0.9
        ax1.scatter(x, y, s=sz, c=col, marker=mk, edgecolors=edge, linewidths=lw, zorder=4)
        fw = "bold" if winner else "normal"
        txt_col = col if winner or col == C_RED else C_MUTED
        txt = f"{label}\nKLD {kld:.3f}"
        if use_arrow:
            ax1.annotate(
                txt, xy=(x, y), xytext=(tx, ty),
                fontsize=8.8 if winner else 8.3,
                fontweight=fw, color=txt_col, ha=ha, va="center",
                linespacing=1.18,
                arrowprops=dict(arrowstyle="->", color=txt_col, lw=1.0, shrinkA=3, shrinkB=6),
                zorder=5,
            )
        else:
            ax1.text(
                tx, ty, txt,
                fontsize=8.8 if winner else 8.3,
                fontweight=fw, color=txt_col, ha=ha, va="center",
                linespacing=1.18,
                zorder=5,
            )

    ax1.set_xlim(33.8, 47.8)
    ax1.set_ylim(68.5, 98.5)
    ax1.set_xlabel("4K Decode Speed (tokens / sec)  →  faster", fontsize=11, fontweight="bold", labelpad=8)
    ax1.set_ylabel("Same Top-1 Token vs. Q8_0 f16 (%)  →  higher fidelity", fontsize=11, fontweight="bold", labelpad=8)
    ax1.tick_params(labelsize=10)

    ax1.text(
        0.02, 0.025,
        "* IQ4_XS / IQ3_M / IQ3_S plot weight-only KLD floor\n  (adding q8_0/q8_0 KV adds ~0.002 KLD). Diamonds = winners.",
        transform=ax1.transAxes, fontsize=8.3, color=C_MUTED,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=C_PANEL, edgecolor="#CBD5E1"),
    )

    # --- RIGHT PANEL: 16 GB VRAM Budget Stacked Bars ---
    style_ax(ax2, grid_axis="x")
    ax2.set_title("Why 16 GB Is Tight: VRAM Budget (44 Looped Layers)", fontsize=13.5, fontweight="bold", pad=12)

    # All values in GiB (1 GiB = 1024 MiB). Usable P100 VRAM = 16,269 MiB = 15.89 GiB.
    usable_gib = 16269 / 1024.0  # 15.89 GiB
    configs = [
        ("Q8_0 + f16 KV\n(128K — OOM!)", 4.13, 22.00, 0.45, True, "26.6 GiB\n(OOM!)"),
        ("Q8_0 + q8/q8 KV\n(128K — OOM)", 4.13, 11.69, 0.45, True, "16.3 GiB\n(OOM)"),
        ("Q4_K_M + q4/q4 KV\n(256K pure VRAM)", 2.60, 12.38, 0.23, False, "15.2 GiB\n(0.7 free)"),
        ("Q4_K_M + q8/q8 KV\n(128K fastest)", 2.60, 11.69, 0.57, False, "14.9 GiB\n(1.0 free)"),
        ("Q8_0 + q8/q4 KV\n(128K fidelity)", 4.13, 8.94, 0.45, False, "13.5 GiB\n(2.4 free)"),
        ("Q6_K + q8/q4 KV\n(128K balanced)", 3.47, 8.94, 0.45, False, "12.9 GiB\n(3.0 free)"),
    ]

    y_pos = np.arange(len(configs))
    bar_h = 0.56

    for i, (name, w_gib, kv_gib, oh_gib, is_oom, note) in enumerate(configs):
        w_col = "#94A3B8" if is_oom else C_BLUE
        kv_col = "#FCA5A5" if is_oom else C_TEAL
        oh_col = "#CBD5E1" if is_oom else C_AMBER

        ax2.barh(i, w_gib, height=bar_h, color=w_col, edgecolor="white", linewidth=0.7)
        # Cap visual bar for 26.6 GiB cleanly at 21.5 with jagged/arrow indicator
        total = w_gib + kv_gib + oh_gib
        if total > 21.0:
            ax2.barh(i, 20.8 - w_gib, left=w_gib, height=bar_h, color=kv_col, edgecolor="white", linewidth=0.7, hatch="//")
            ax2.text(21.1, i, note, va="center", ha="left", fontsize=9.2, fontweight="bold", color=C_RED)
        else:
            ax2.barh(i, kv_gib, left=w_gib, height=bar_h, color=kv_col, edgecolor="white", linewidth=0.7)
            ax2.barh(i, oh_gib, left=w_gib + kv_gib, height=bar_h, color=oh_col, edgecolor="white", linewidth=0.7)
            txt_col = C_RED if is_oom else C_DARK
            ax2.text(
                total + 0.35, i, note, va="center", ha="left", fontsize=9.2, fontweight="bold", color=txt_col,
                bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88),
                zorder=6,
            )

    ax2.axvline(usable_gib, color=C_RED, linestyle="--", linewidth=2.0, zorder=5)
    ax2.annotate(
        "15.9 GiB usable\nP100 VRAM ceiling",
        xy=(usable_gib, 4.55), xytext=(19.3, 4.85),
        ha="left", va="center", fontsize=9.3, fontweight="bold", color=C_RED,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#FECACA"),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3),
        zorder=6,
    )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([c[0] for c in configs], fontsize=9.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 26.8)
    ax2.set_xlabel("GPU VRAM Required (GiB, 1 GiB = 1,024 MiB)", fontsize=11, fontweight="bold", labelpad=8)
    ax2.tick_params(axis="x", labelsize=10)

    legend_handles = [
        mpatches.Patch(color=C_BLUE, label="Model weights"),
        mpatches.Patch(color=C_TEAL, label="Quantized KV cache"),
        mpatches.Patch(color=C_AMBER, label="CUDA / compute overhead"),
        mpatches.Patch(facecolor="#FCA5A5", hatch="//", edgecolor="white", label="Exceeds 16 GB (OOM)"),
    ]
    ax2.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.48, -0.125),
        fontsize=9.2, ncol=2, framealpha=0.95,
    )

    out = CHARTS / "00_hero_pareto_and_vram.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Wrote", out)


def make_chart_01_engine_kv():
    """Engine build speedup and 9-way KV cache throughput (taller, larger text)."""
    fig = plt.figure(figsize=(13.6, 7.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.28], hspace=0.44, wspace=0.36, left=0.07, right=0.96, top=0.84, bottom=0.14)

    fig.suptitle(
        "Engine Build Speedup & 9-Way KV Cache Throughput on Tesla P100",
        fontsize=17, fontweight="bold", y=0.96,
    )
    fig.text(
        0.5, 0.905,
        "Measured via llama-bench on Nanbeige4.3-3B-Q4_K_M (-fa 1 -ub 1024 -b 2048)",
        ha="center", fontsize=11.5, color=C_MUTED,
    )

    # Top-left: Prefill speed
    ax_pp = fig.add_subplot(gs[0, 0])
    style_ax(ax_pp, grid_axis="y")
    labels = ["0K ctx", "16K ctx", "32K ctx"]
    x = np.arange(len(labels))
    w = 0.36
    p100_pp = [862.5, 389.4, 241.7]
    up_pp = [767.2, 212.2, 120.4]
    mult_pp = ["1.12x", "1.84x", "2.01x"]

    b1 = ax_pp.bar(x - w / 2, p100_pp, w, color=C_BLUE, label="build-p100-fa (p100-moe)")
    b2 = ax_pp.bar(x + w / 2, up_pp, w, color="#94A3B8", label="llama-upstream (master)")
    for rect, v, m in zip(b1, p100_pp, mult_pp):
        ax_pp.text(rect.get_x() + rect.get_width() / 2, v + 22, f"{v:.0f}\n({m})", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=C_BLUE)
    for rect, v in zip(b2, up_pp):
        ax_pp.text(rect.get_x() + rect.get_width() / 2, v + 20, f"{v:.0f}", ha="center", va="bottom", fontsize=9.5, color=C_MUTED)
    ax_pp.set_title("Prefill Speed (pp1024, q4_0/q4_0 KV)", fontsize=12.5, fontweight="bold", pad=10)
    ax_pp.set_xticks(x)
    ax_pp.set_xticklabels(labels, fontsize=10.5)
    ax_pp.set_ylabel("Tokens / sec", fontsize=10.5, fontweight="bold")
    ax_pp.set_ylim(0, 1120)
    ax_pp.legend(loc="upper right", fontsize=9.2, frameon=True)

    # Bottom-left: Decode speed
    ax_tg = fig.add_subplot(gs[1, 0])
    style_ax(ax_tg, grid_axis="y")
    p100_tg = [61.7, 32.1, 21.7]
    up_tg = [39.7, 20.1, 13.8]
    mult_tg = ["1.55x", "1.60x", "1.57x"]

    b1 = ax_tg.bar(x - w / 2, p100_tg, w, color=C_BLUE)
    b2 = ax_tg.bar(x + w / 2, up_tg, w, color="#94A3B8")
    for rect, v, m in zip(b1, p100_tg, mult_tg):
        ax_tg.text(rect.get_x() + rect.get_width() / 2, v + 1.8, f"{v:.1f} ({m})", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=C_BLUE)
    for rect, v in zip(b2, up_tg):
        ax_tg.text(rect.get_x() + rect.get_width() / 2, v + 1.8, f"{v:.1f}", ha="center", va="bottom", fontsize=9.5, color=C_MUTED)
    ax_tg.set_title("Decode Speed (tg128, q4_0/q4_0 KV)", fontsize=12.5, fontweight="bold", pad=10)
    ax_tg.set_xticks(x)
    ax_tg.set_xticklabels(labels, fontsize=10.5)
    ax_tg.set_ylabel("Tokens / sec", fontsize=10.5, fontweight="bold")
    ax_tg.set_ylim(0, 76)

    # Right: All 9 KV cache formats at 16K depth
    ax_kv = fig.add_subplot(gs[:, 1])
    style_ax(ax_kv, grid_axis="x")
    kv_rows = [
        ("q8_0 / q8_0\n(11.7 GiB @ 128K)", 373.0, 31.6, C_TEAL),
        ("q4_0 / q4_0\n(6.2 GiB @ 128K)", 371.8, 32.0, C_TEAL),
        ("q8_0 / q4_0\n(8.9 GiB @ 128K)", 363.8, 31.9, C_TEAL),
        ("f16 / f16\n(22 GiB — OOM 128K)", 319.0, 46.8, C_SLATE),
        ("q8_0 / q5_1\n(10.0 GiB @ 128K)", 300.0, 30.7, C_AMBER),
        ("q5_0 / q4_0\n(7.2 GiB @ 128K)", 299.7, 30.1, C_AMBER),
        ("q5_1 / q5_1\n(8.3 GiB @ 128K)", 298.9, 25.9, C_AMBER),
        ("q5_0 / q5_0\n(8.3 GiB @ 128K)", 297.4, 28.7, C_AMBER),
        ("f8_e4m3 / f8_e4m3\n(upstream only)", 210.0, 23.0, C_RED),
    ]
    y = np.arange(len(kv_rows))
    ax_kv.barh(y, [r[1] for r in kv_rows], height=0.66, color=[r[3] for r in kv_rows], edgecolor="white", linewidth=0.7)
    for i, (_, pp, tg, _) in enumerate(kv_rows):
        ax_kv.text(pp + 8, i, f"{pp:.0f} pp  |  {tg:.1f} tg", va="center", ha="left", fontsize=10.0, fontweight="bold", color=C_DARK)

    ax_kv.set_yticks(y)
    ax_kv.set_yticklabels([r[0] for r in kv_rows], fontsize=9.8)
    ax_kv.invert_yaxis()
    ax_kv.set_xlim(0, 505)
    ax_kv.set_title("All 9 KV Cache Formats at 16K Depth", fontsize=13.0, fontweight="bold", pad=12)
    ax_kv.set_xlabel("Prefill speed at 16K context (tokens / sec)", fontsize=10.8, fontweight="bold", labelpad=8)
    ax_kv.tick_params(axis="x", labelsize=10)

    handles = [
        mpatches.Patch(color=C_TEAL, label="Pascal fast tier (q8_0 / q4_0)"),
        mpatches.Patch(color=C_SLATE, label="FP16 baseline (OOM at 128K)"),
        mpatches.Patch(color=C_AMBER, label="5-bit KV (-20% prefill on sm_60)"),
        mpatches.Patch(color=C_RED, label="Upstream-only f8_e4m3"),
    ]
    ax_kv.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, -0.105), ncol=2, fontsize=9.5, frameon=True)

    out = CHARTS / "01_engine_and_kv_speed.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Wrote", out)


def make_chart_02_context_dflash2():
    """Long-context scaling and dflash2 crossover (taller, readable callout)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 6.8), gridspec_kw={"width_ratios": [1.02, 1.0]})
    fig.subplots_adjust(left=0.07, right=0.97, top=0.83, bottom=0.13, wspace=0.25)

    fig.suptitle(
        "Long-Context Scaling (4K to 160K) & dflash2 Speculative Decoding Crossover",
        fontsize=16.5, fontweight="bold", y=0.96,
    )
    fig.text(
        0.5, 0.90,
        "End-to-end HTTP /v1/chat/completions on build-p100-fa (100% VRAM, passkey PASS verified)",
        ha="center", fontsize=11.5, color=C_MUTED,
    )

    # Left panel: context scaling
    style_ax(ax1, grid_axis="both")
    ax1.set_title("Decode Speed vs. Filled Context Depth", fontsize=13, fontweight="bold", pad=10)

    ax1.plot([4, 32, 105], [46.2, 22.2, 8.9], "-o", color=C_BLUE, lw=2.6, ms=8.5, label="NB4.3 Q4_K_M + q8/q8 (128K)")
    ax1.plot([4, 32, 105], [42.1, 21.3, 9.0], "--s", color=C_TEAL, lw=2.3, ms=7.5, label="NB4.3 Q6_K + q8/q4 (128K)")
    ax1.plot([4, 32, 160], [42.8, 22.0, 6.3], "-^", color=C_PURPLE, lw=2.3, ms=8.5, label="NB4.3 IQ4_XS + q4/q4 (256K)")

    # Clean annotations
    ax1.annotate("46.2 tok/s\n(~6s prefill)", xy=(4, 46.2), xytext=(18, 49.0),
                 fontsize=9.8, fontweight="bold", color=C_BLUE,
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2))
    ax1.annotate("22.2 tok/s\n(83s prefill)", xy=(32, 22.2), xytext=(48, 29.0),
                 fontsize=9.8, fontweight="bold", color=C_BLUE,
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2))
    ax1.annotate("8.9–9.0 tok/s\n(11.0m prefill)", xy=(105, 9.0), xytext=(82, 18.5),
                 fontsize=9.8, fontweight="bold", color=C_TEAL,
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2))
    ax1.annotate("6.3 tok/s @ 160K\n(24.6m prefill, PASS)", xy=(160, 6.3), xytext=(106, 2.2),
                 fontsize=9.6, fontweight="bold", color=C_PURPLE,
                 arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.2))

    ax1.set_xticks([4, 32, 64, 105, 160])
    ax1.set_xticklabels(["4K", "32K", "64K", "105K", "160K"], fontsize=10.5)
    ax1.set_xlim(-2, 172)
    ax1.set_ylim(0, 56)
    ax1.set_xlabel("Filled context length (tokens)", fontsize=11, fontweight="bold", labelpad=8)
    ax1.set_ylabel("Decode speed (tokens / sec)", fontsize=11, fontweight="bold", labelpad=8)
    ax1.legend(loc="upper right", fontsize=9.5, frameon=True)

    # Right panel: dflash2 crossover
    style_ax(ax2, grid_axis="y")
    ax2.set_title("dflash2 Speculative Decoding on Pascal sm_60", fontsize=13, fontweight="bold", pad=10)

    groups = ["4K context\n(short)", "32K context\n(medium)", "105K context\n(deep)"]
    x = np.arange(len(groups))
    w = 0.26

    base = [45.3, 22.3, 9.0]
    n2 = [59.5, 17.9, np.nan]
    n4 = [48.4, 14.9, 5.9]

    ax2.bar(x - w, base, w, color=C_BLUE, label="No drafter (baseline)")
    ax2.bar(x[:2], n2[:2], w, color=C_AMBER, label="dflash2-Q4 (n-max=2)")
    ax2.bar([x[0] + w, x[1] + w, x[2]], n4, w, color=C_RED, label="dflash2-Q4 (n-max=4)")

    # Labels
    ax2.text(x[0] - w, 45.3 + 1.2, "45.3", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=C_BLUE)
    ax2.text(x[0], 59.5 + 1.2, "59.5\n(+31%)", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=C_TEAL)
    ax2.text(x[0] + w, 48.4 + 1.2, "48.4\n(+7%)", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=C_RED)

    ax2.text(x[1] - w, 22.3 + 1.4, "22.3", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=C_BLUE)
    ax2.text(x[1] + 0.02, 17.9 + 1.4, "17.9\n(-20%)", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=C_AMBER)
    ax2.text(x[1] + w + 0.04, 14.9 + 1.4, "14.9\n(-33%)", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=C_RED)

    ax2.text(x[2] - w, 9.0 + 1.2, "9.0", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=C_BLUE)
    ax2.text(x[2], 5.9 + 1.2, "5.9\n(-34%)", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=C_RED)

    ax2.text(
        0.97, 0.56,
        "Why it slows past 4K on P100:\n"
        "ggml-cuda/fattn.cu drops out of\n"
        "the in-place quantized VEC kernel\n"
        "whenever Q->ne[1] > 2, dequantizing\n"
        "all 44 KV layers to FP16 per verify.",
        transform=ax2.transAxes, ha="right", va="center", fontsize=9.5, color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=1.1),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, fontsize=10.5)
    ax2.set_ylim(0, 72)
    ax2.set_ylabel("Decode speed (tokens / sec)", fontsize=11, fontweight="bold", labelpad=8)
    ax2.legend(loc="upper right", fontsize=9.5, frameon=True)

    out = CHARTS / "02_context_scaling_and_dflash2.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Wrote", out)


def make_chart_03_256k_offload():
    """256K pure VRAM vs System RAM offload (crisp, clean GiB numbers)."""
    fig, ax = plt.subplots(figsize=(13.2, 7.2))
    fig.subplots_adjust(left=0.27, right=0.96, top=0.84, bottom=0.12)

    fig.suptitle(
        "256K Context (-c 262144): Pure 16 GB VRAM vs. System RAM Offload",
        fontsize=16.5, fontweight="bold", y=0.96,
    )
    fig.text(
        0.5, 0.90,
        "Nanbeige4.3-3B decode speed at 32K filled context (16K for -nkvo) on Tesla P100 + 17 GiB RAM",
        ha="center", fontsize=11.3, color=C_MUTED,
    )

    style_ax(ax, grid_axis="x")
    rows = [
        ("Pure VRAM (-ngl 99)\nQ4_K_M + q4_0/q4_0", 22.3, "15.2 GiB VRAM  |  0.9 GiB RAM  (1.0x)", C_TEAL, True),
        ("Pure VRAM (-ngl 99)\nQ6_K + q4_0/q4_0 (4 MiB free)", 21.2, "15.9 GiB VRAM  |  1.0 GiB RAM  (0.95x)", C_BLUE, True),
        ("-nkvo (100% RAM KV)\nQ4_K_M + q4_0/q4_0 [16K]", 3.6, "3.1 GiB VRAM  |  13.3 GiB RAM  (6x slower)", C_RED, False),
        ("-ot (FFN L16-21 on CPU)\nQ6_K + q4_0/q4_0 (GPU KV)", 3.5, "15.4 GiB VRAM  |  4.0 GiB RAM  (6.4x slower)", C_RED, False),
        ("-ngl 40 (4 of 44 layers CPU)\nQ6_K + q4_0/q4_0", 3.1, "14.8 GiB VRAM  |  3.0 GiB RAM  (7.2x slower)", C_RED, False),
        ("-ngl 36 (8 layers CPU)\nQ6_K + q4_0/q4_0", 1.8, "13.6 GiB VRAM  |  4.6 GiB RAM  (12x slower)", C_RED, False),
        ("-ngl 34 (10 layers CPU)\nQ8_0 + q4_0/q4_0", 1.5, "13.7 GiB VRAM  |  5.6 GiB RAM  (15x slower)", C_RED, False),
        ("-ngl 30 (14 layers CPU)\nQ4_K_M + q5_1/q5_1", 0.8, "13.9 GiB VRAM  |  7.8 GiB RAM  (28x slower)", C_RED, False),
        ("-ngl 22 (22 layers CPU)\nQ4_K_M + q8_0/q8_0", 0.6, "14.5 GiB VRAM  |  14.9 GiB RAM  (37x slower)", C_RED, False),
    ]

    y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], height=0.62, color=[r[3] for r in rows], edgecolor="white", linewidth=0.8)

    for i, (_, spd, detail, col, bold) in enumerate(rows):
        ax.text(
            spd + 0.45, i,
            f"{spd:.1f} tok/s   [{detail}]",
            va="center", ha="left",
            fontsize=10.0,
            fontweight="bold" if bold else "normal",
            color=C_DARK if bold else "#7F1D1D",
        )

    ax.axhline(1.5, color="#94A3B8", linestyle=":", linewidth=1.6)
    ax.text(
        39.5, 2.05,
        "Any System RAM / CPU offload\ncollapses decode by 6x to 37x",
        ha="right", va="top", fontsize=10.5, fontweight="bold", color=C_RED,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FEF2F2", edgecolor="#FECACA"),
    )

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 40.5)
    ax.set_xlabel("Decode throughput (tokens / sec)", fontsize=11.2, fontweight="bold", labelpad=8)
    ax.tick_params(axis="x", labelsize=10.2)

    out = CHARTS / "03_256k_vram_vs_ram_offload.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Wrote", out)


def make_chart_04_kld():
    """WikiText-2 paired KLD across weight quants, KV formats, and combined configs."""
    kld_data = json.loads((RESULTS / "wikitext2_kld.json").read_text())
    w_map = {r["model"]: r for r in kld_data["weights"]}
    kv_map = {r["kv"]: r for r in kld_data["kv_formats"]}
    c_map = {(r["model"], r["kv"]): r for r in kld_data["combined"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 7.6), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(left=0.20, right=0.97, top=0.83, bottom=0.14, wspace=0.46)

    fig.suptitle(
        "WikiText-2 Paired KL-Divergence: Weight Quants & KV Cache Formats",
        fontsize=16.5, fontweight="bold", y=0.96,
    )
    fig.text(
        0.5, 0.90,
        "120 chunks of wiki.test.raw (-c 512, 30,720 predictions) vs. Nanbeige4.3-3B-Q8_0 (f16/f16 KV)  |  Lower = more faithful",
        ha="center", fontsize=11.0, color=C_MUTED,
    )

    # Left panel: weights & combined configs
    style_ax(ax1, grid_axis="x")
    ax1.set_title("Weights & Real 128K / 256K Combos", fontsize=13.0, fontweight="bold", pad=10)

    left_rows = [
        ("Q6_K  (f16 KV)", w_map["Nanbeige4.3-3B-Q6_K.gguf"], C_TEAL, False),
        ("Q5_K_M  (f16 KV)", w_map["Nanbeige4.3-3B-Q5_K_M.gguf"], C_TEAL, False),
        ("Q8_0 + q8/q4  [128K]", kv_map["q8_0/q4_0"], C_BLUE, True),
        ("Q6_K + q8/q4  [128K]", c_map[("Nanbeige4.3-3B-Q6_K.gguf", "q8_0/q4_0")], C_BLUE, True),
        ("Q4_K_M  (f16 KV, QAT)", w_map["Nanbeige4.3-3B-Q4_K_M.gguf"], C_TEAL, False),
        ("Q4_K_M + q8/q8  [128K]", c_map[("Nanbeige4.3-3B-Q4_K_M.gguf", "q8_0/q8_0")], C_BLUE, True),
        ("IQ4_XS  (f16 KV, comm.)", w_map["Nanbeige4.3-3B-IQ4_XS.gguf"], C_AMBER, False),
        ("Q4_K_M + q4/q4  [256K]", c_map[("Nanbeige4.3-3B-Q4_K_M.gguf", "q4_0/q4_0")], C_PURPLE, True),
        ("IQ3_M  (f16 KV, comm.)", w_map["Nanbeige4.3-3B-IQ3_M.gguf"], C_RED, False),
        ("IQ3_S  (f16 KV, comm.)", w_map["Nanbeige4.3-3B-IQ3_S.gguf"], C_RED, False),
    ]

    y1 = np.arange(len(left_rows))
    vals1 = [r[1]["mean_kld"] for r in left_rows]
    errs1 = [r[1]["mean_kld_err"] for r in left_rows]
    cols1 = [r[2] for r in left_rows]

    ax1.barh(y1, vals1, xerr=errs1, height=0.64, color=cols1, edgecolor="white", linewidth=0.7,
             error_kw=dict(ecolor=C_DARK, lw=1.1, capsize=2.5))
    for i, (_, rec, col, bold) in enumerate(left_rows):
        v = rec["mean_kld"]
        t1 = rec["same_top_p_pct"]
        ax1.text(v + 0.012, i, f"{v:.3f} ({t1:.1f}% top-1)", va="center", ha="left",
                 fontsize=9.5, fontweight="bold" if bold else "normal",
                 color=C_RED if col == C_RED else C_DARK)

    ax1.set_yticks(y1)
    ax1.set_yticklabels([r[0] for r in left_rows], fontsize=9.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 0.64)
    ax1.set_xlabel("Mean KL-Divergence vs. Q8_0 (f16/f16)", fontsize=10.8, fontweight="bold", labelpad=8)

    leg1 = [
        mpatches.Patch(color=C_TEAL, label="Weight-only (f16 KV)"),
        mpatches.Patch(color=C_BLUE, label="128K combo (weights + KV)"),
        mpatches.Patch(color=C_PURPLE, label="256K pure-VRAM combo"),
        mpatches.Patch(color=C_AMBER, label="Community IQ4_XS"),
        mpatches.Patch(color=C_RED, label="3-bit IQ (severe drift)"),
    ]
    ax1.legend(handles=leg1, loc="upper right", fontsize=8.8, frameon=True)

    # Right panel: all 8 quantized KV formats on Q8_0
    style_ax(ax2, grid_axis="x")
    ax2.set_title("All 8 Quantized KV Formats on Q8_0", fontsize=13.0, fontweight="bold", pad=10)

    kv_order = [
        ("q8_0 / q8_0\n(11.7 GiB)", "q8_0/q8_0", C_TEAL, True),
        ("q8_0 / q5_1\n(10.0 GiB)", "q8_0/q5_1", C_AMBER, False),
        ("q8_0 / q4_0\n(8.9 GiB)", "q8_0/q4_0", C_TEAL, True),
        ("f8_e4m3 / f8_e4m3\n(11.0 GiB, upstream)", "f8_e4m3/f8_e4m3", C_SLATE, False),
        ("q5_1 / q5_1\n(8.3 GiB)", "q5_1/q5_1", C_AMBER, False),
        ("q5_0 / q5_0\n(8.3 GiB)", "q5_0/q5_0", C_AMBER, False),
        ("q5_0 / q4_0\n(7.2 GiB)", "q5_0/q4_0", C_AMBER, False),
        ("q4_0 / q4_0\n(6.2 GiB)", "q4_0/q4_0", C_RED, True),
    ]

    y2 = np.arange(len(kv_order))
    vals2 = [kv_map[k]["mean_kld"] for _, k, _, _ in kv_order]
    errs2 = [kv_map[k]["mean_kld_err"] for _, k, _, _ in kv_order]
    cols2 = [c for _, _, c, _ in kv_order]

    ax2.barh(y2, vals2, xerr=errs2, height=0.64, color=cols2, edgecolor="white", linewidth=0.7,
             error_kw=dict(ecolor=C_DARK, lw=1.1, capsize=2.5))
    for i, (_, k, col, bold) in enumerate(kv_order):
        rec = kv_map[k]
        v = rec["mean_kld"]
        t1 = rec["same_top_p_pct"]
        ax2.text(v + 0.005, i, f"{v:.4f} ({t1:.1f}%)", va="center", ha="left",
                 fontsize=9.5, fontweight="bold" if bold else "normal",
                 color=C_RED if col == C_RED else C_DARK)

    ax2.set_yticks(y2)
    ax2.set_yticklabels([r[0] for r in kv_order], fontsize=9.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 0.225)
    ax2.set_xlabel("Mean KL-Divergence vs. f16/f16 KV", fontsize=10.8, fontweight="bold", labelpad=8)

    ax2.text(
        0.98, 0.84,
        "Takeaways on 44 layers:\n"
        "• q8_0/q4_0 beats FP8 (f8_e4m3)\n"
        "  on KLD, speed, AND VRAM.\n"
        "• K-cache is ~4x more sensitive\n"
        "  than V-cache (0.019 vs 0.065).",
        transform=ax2.transAxes, ha="right", va="center", fontsize=9.2, color="#065F46",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#ECFDF5", edgecolor="#A7F3D0", linewidth=1.1),
    )

    leg2 = [
        mpatches.Patch(color=C_TEAL, label="Pascal fast tier (q8_0 / q4_0)"),
        mpatches.Patch(color=C_AMBER, label="5-bit KV (-20% prefill)"),
        mpatches.Patch(color=C_SLATE, label="FP8 f8_e4m3 (upstream)"),
        mpatches.Patch(color=C_RED, label="4-bit Keys (3x KLD vs q8/q4)"),
    ]
    ax2.legend(handles=leg2, loc="upper center", bbox_to_anchor=(0.45, -0.105), ncol=2, fontsize=9.2, frameon=True)

    out = CHARTS / "04_wikitext2_kld_weights_and_kv.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Wrote", out)


def make_chart_05_verbosity():
    """Thinking-token verbosity & 16-prompt smoke test: why NB4.1 loses wall-clock."""
    eval_data = json.loads((RESULTS / "eval_16prompt_and_retests.json").read_text())["eval"]
    think_rows = [r for r in eval_data if r.get("mode") == "think"]

    # Map clean display labels
    order = [
        ("NB4.3 Q6_K (q8/q4)", "Nanbeige4.3-3B-Q6_K.gguf", "q8_0/q4_0", C_TEAL),
        ("NB4.3 Q5_K_M (q8/q4)", "Nanbeige4.3-3B-Q5_K_M.gguf", "q8_0/q4_0", C_TEAL),
        ("NB4.3 Q4_K_M (q4/q4)", "Nanbeige4.3-3B-Q4_K_M.gguf", "q4_0/q4_0", C_PURPLE),
        ("NB4.3 IQ4_XS (q8/q8)", "Nanbeige4.3-3B-IQ4_XS.gguf", "q8_0/q8_0", C_SLATE),
        ("NB4.3 Q4_K_M (q8/q8)", "Nanbeige4.3-3B-Q4_K_M.gguf", "q8_0/q8_0", C_BLUE),
        ("NB4.3 Q8_0 (q8/q4)", "Nanbeige4.3-3B-Q8_0.gguf", "q8_0/q4_0", C_BLUE),
        ("NB4.3 IQ3_M (q8/q8)", "Nanbeige4.3-3B-IQ3_M.gguf", "q8_0/q8_0", C_AMBER),
        ("NB4.3 IQ3_S (q8/q8)", "Nanbeige4.3-3B-IQ3_S.gguf", "q8_0/q8_0", C_ORANGE),
        ("NB4.1 Q6_K_M (q8/q8)", "Nanbeige4.1-3B-Q6_K_M.gguf", "q8_0/q8_0", C_RED),
    ]

    lookup = {(r["model"], r["kv"]): r for r in think_rows}

    fig, ax = plt.subplots(figsize=(13.0, 6.2))
    fig.subplots_adjust(left=0.22, right=0.95, top=0.82, bottom=0.14)

    fig.suptitle(
        "16-Prompt Thinking Smoke Test: Why Nanbeige4.1 Loses on Wall-Clock Time",
        fontsize=16.0, fontweight="bold", y=0.95,
    )
    fig.text(
        0.5, 0.885,
        "Total completion tokens across 16 deterministic prompts (temperature=0, max_tokens=4096)",
        ha="center", fontsize=11.2, color=C_MUTED,
    )

    style_ax(ax, grid_axis="x")
    y = np.arange(len(order))
    vals = [lookup[(m, kv)]["tot_gen"] for _, m, kv, _ in order]
    cols = [c for _, _, _, c in order]

    ax.barh(y, vals, height=0.62, color=cols, edgecolor="white", linewidth=0.8)

    base_tok = lookup[("Nanbeige4.3-3B-Q4_K_M.gguf", "q8_0/q8_0")]["tot_gen"]
    for i, (lbl, m, kv, col) in enumerate(order):
        r = lookup[(m, kv)]
        tok = r["tot_gen"]
        passed = r["passed"]
        trunc = r["truncated_empty"]
        extra = ""
        if "NB4.1" in lbl:
            extra = f", {tok / base_tok:.1f}x tokens, {trunc} trunc."
        elif "IQ3_S" in lbl:
            extra = f", +{(tok / base_tok - 1) * 100:.0f}% rambling"
        ax.text(
            tok + 350, i,
            f"{tok:,} tok   ({passed}/16 pass{extra})",
            va="center", ha="left",
            fontsize=9.8,
            fontweight="bold" if col in (C_RED, C_BLUE, C_ORANGE) else "normal",
            color=C_RED if col == C_RED else C_DARK,
        )

    ax.set_yticks(y)
    ax.set_yticklabels([o[0] for o in order], fontsize=10.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 36500)
    ax.set_xlabel("Total generated tokens across 16 prompts (lower = more concise)", fontsize=11.0, fontweight="bold", labelpad=8)
    ax.tick_params(axis="x", labelsize=10.2)

    ax.text(
        0.97, 0.42,
        "Nanbeige4.1-3B is 2x–3x faster per token,\n"
        "but burns 8.1x more tokens per answer\n"
        "(and ignores enable_thinking=False),\n"
        "making it 2.5x–4x slower in real wall time.",
        transform=ax.transAxes, ha="right", va="center", fontsize=10.0, color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#FEF2F2", edgecolor="#FECACA", linewidth=1.1),
    )

    out = CHARTS / "05_smoke_test_and_verbosity.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Wrote", out)


if __name__ == "__main__":
    make_chart_00_hero()
    make_chart_01_engine_kv()
    make_chart_02_context_dflash2()
    make_chart_03_256k_offload()
    make_chart_04_kld()
    make_chart_05_verbosity()
