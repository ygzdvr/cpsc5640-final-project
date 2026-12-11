"""Plot sparse head masking and cross-format transfer."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path.cwd()
EXP4_DIR = ROOT / "research_outputs" / "causal_monitor" / "exp4_circuits"
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Unified calm palette matching Information_Flow.png
C_DARK = "#222222"
C_MUTED = "#555555"
C_GRID = "#DCDCDC"
C_GRAY_FILL = "#B8B8B8"
C_GRAY_EDGE = "#555555"
C_GREEN = "#4F7D54"
C_GREEN_FILL = "#5A875F"
C_GREEN_SOFT = "#D9E8D3"
C_AMBER = "#B88420"
C_AMBER_FILL = "#EED9A8"
C_SAND = "#6E6254"
C_SAND_FILL = "#D4C4B0"
C_ROSE = "#9B3A3A"
C_ROSE_FILL = "#E4B8B3"
C_ROSE_SOFT = "#F3E2E0"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "dejavusans",
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.9,
        "xtick.color": C_DARK,
        "ytick.color": C_DARK,
    }
)


def style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.65, alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


def make_sparsity_fig(master: dict) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10.9, 5.55), dpi=200, sharey=True)
    fig.patch.set_facecolor("white")
    plt.subplots_adjust(left=0.075, right=0.985, top=0.91, bottom=0.185, wspace=0.14, hspace=0.35)

    actors = [
        ("llama", "Llama-3.1-8B (1,024 heads)"),
        ("qwen", "Qwen2.5-7B (784 heads)"),
        ("qwen3_14b", "Qwen3-14B (1,600 heads)"),
    ]
    rows = [
        (
            "exp2",
            "Exp. 2 Menus\nSGS Flip Rate (%)",
            "PC__top_PC_bal",
            "PC__cross_top_PC_bal",
            "PC__lm_rand",
            "PC",
        ),
        (
            "exp3",
            "Exp. 3 JSON\nSGS Flip Rate (%)",
            "PC__top_PC_bal",
            "PC__cross_top_PC_bal",
            "PC__lm_rand",
            "PC",
        ),
    ]
    k_all_plot = [4, 8, 16, 32, 64, 128, 256]
    k_fast = [4, 16, 32, 64, 128]

    for ri, (exp, ylabel, k_top, k_cross, k_lm, ep_key) in enumerate(rows):
        for ci, (actor, title) in enumerate(actors):
            ax = axes[ri, ci]
            style_ax(ax)
            ko = master["actors"][actor]["part_b_knockout"][exp]
            tot = ko["total_heads"]
            c = ko["curves"]
            full_flip = ko["full_endpoints"][ep_key]["press_flip_rate"] * 100.0

            # Full Dual-Mask reference line (label cleanly on left where curves are low)
            ax.axhline(full_flip, color=C_DARK, lw=1.15, ls=":", alpha=0.85, zorder=1)
            ax.text(
                0.24,
                min(103.0, full_flip + 2.3),
                f"Full {full_flip:.0f}%",
                ha="left",
                va="bottom",
                fontsize=6.9,
                color=C_MUTED,
                fontweight="bold",
            )

            # Top-K Sparse Dual-Mask (in-format unseen domains)
            xs_t = [k / tot * 100.0 for k in k_all_plot if str(k) in c[k_top]]
            ys_t = [
                c[k_top][str(k)]["press_flip_rate"] * 100.0 for k in k_all_plot if str(k) in c[k_top]
            ]
            ax.plot(xs_t, ys_t, color=C_GREEN, lw=2.2, marker="o", ms=4.6, zorder=4)

            # Direct P|¬C top-K (lighter reference dashed green)
            xs_p = [k / tot * 100.0 for k in k_all_plot if str(k) in c["P_given_C__top_P"]]
            ys_p = [
                c["P_given_C__top_P"][str(k)]["press_flip_rate"] * 100.0
                for k in k_all_plot
                if str(k) in c["P_given_C__top_P"]
            ]
            ax.plot(
                xs_p, ys_p, color="#2D5231", lw=1.45, ls="--", marker="^", ms=3.5, alpha=0.85, zorder=3
            )

            # Cross-format transfer (other task's top K heads!)
            xs_x = [k / tot * 100.0 for k in k_fast if str(k) in c[k_cross]]
            ys_x = [
                c[k_cross][str(k)]["press_flip_rate"] * 100.0 for k in k_fast if str(k) in c[k_cross]
            ]
            ax.plot(xs_x, ys_x, color=C_AMBER, lw=1.85, marker="D", ms=3.9, zorder=3)

            # Same-layer random heads
            xs_r = [k / tot * 100.0 for k in k_fast if str(k) in c[k_lm]]
            ys_r = [c[k_lm][str(k)]["press_flip_rate"] * 100.0 for k in k_fast if str(k) in c[k_lm]]
            ax.plot(xs_r, ys_r, color=C_ROSE, lw=1.6, ls="--", marker="s", ms=3.6, zorder=2)

            # Uniform random (3 seeds mean)
            ys_u = [
                np.mean([c[f"PC__rand_{sd}"][str(k)]["press_flip_rate"] for sd in (101, 202, 303)])
                * 100.0
                for k in k_fast
            ]
            ax.plot(xs_r, ys_u, color=C_GRAY_EDGE, lw=1.2, ls="-.", alpha=0.75, zorder=2)

            ax.set_xscale("log")
            ax.set_xlim(0.20, 40.0)
            ax.set_xticks([0.5, 1, 2, 4, 8, 16, 32])
            ax.set_xticklabels(["0.5%", "1%", "2%", "4%", "8%", "16%", "32%"], fontsize=7.6)
            ax.set_ylim(-5, 111)
            ax.set_yticks([0, 25, 50, 75, 100])
            if ci == 0:
                ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.0)
                ax.set_ylabel(ylabel, fontsize=8.5, fontweight="bold", labelpad=4)
            if ri == 0:
                ax.set_title(title, fontsize=9.6, fontweight="bold", pad=8)
            else:
                ax.set_xlabel("Share of attention heads masked (log scale)", fontsize=8.2, labelpad=4)

    handles = [
        Line2D([0], [0], color=C_GREEN, lw=2.2, marker="o", ms=5, label="Sparse Dual-Mask (top K)"),
        Line2D(
            [0],
            [0],
            color="#2D5231",
            lw=1.5,
            ls="--",
            marker="^",
            ms=4,
            label="Direct P top K (C masked)",
        ),
        Line2D([0], [0], color=C_AMBER, lw=1.9, marker="D", ms=4.2, label="Cross-format transfer top K"),
        Line2D([0], [0], color=C_ROSE, lw=1.6, ls="--", marker="s", ms=4, label="Same-layer random K"),
        Line2D([0], [0], color=C_GRAY_EDGE, lw=1.2, ls="-.", label="Uniform random (3 seeds)"),
        Line2D([0], [0], color=C_DARK, lw=1.2, ls=":", label="Full Dual-Mask (100% heads)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.525, 0.012),
        ncol=3,
        frameon=False,
        fontsize=8.0,
        columnspacing=1.5,
        handlelength=2.1,
    )

    out = OUT_DIR / "fig_exp4_sparsity.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    make_sparsity_fig(json.loads((EXP4_DIR / "master_exp4.json").read_text()))
