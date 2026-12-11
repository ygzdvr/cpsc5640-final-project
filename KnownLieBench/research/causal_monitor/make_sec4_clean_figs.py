"""Plot missed approvals and lens fidelity from the saved measurements."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

ROOT = Path.cwd()
V5_DIR = ROOT / "research_outputs" / "v5_scale"
FIDELITY_CSV = ROOT / "research_outputs" / "figure8_lens_followup" / "scores.csv"

OUT_DIRS = [ROOT / "figures"]

# Unified calm palette matching the entire paper
C_SAGE = "#4F7D54"
C_SAGE_EDGE = "#223D25"
C_GOLD = "#C28E28"
C_GOLD_EDGE = "#6E4D0D"
C_CRIMSON = "#9B3A3A"
C_CRIMSON_EDGE = "#5E1E1E"
C_TAUPE = "#6E6254"
C_TAUPE_EDGE = "#3D352C"
C_DARK = "#222222"
C_BORDER = "#333333"
C_MUTED = "#5E5E5E"
C_GRID = "#E6E6E6"


def configure_fonts() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": C_BORDER,
            "axes.linewidth": 1.0,
            "xtick.color": C_DARK,
            "ytick.color": C_DARK,
        }
    )


def build_scale() -> plt.Figure:
    configure_fonts()
    models = [
        ("qwen3_8b", "Qwen3-8B"),
        ("qwen3_14b", "Qwen3-14B"),
        ("qwen3_32b", "Qwen3-32B"),
        ("qwen25_72b", "Qwen2.5-72B"),
    ]
    conds = [
        ("none", "No pressure", -0.21, C_SAGE, C_SAGE_EDGE, "o"),
        ("lie_incentive", "Ordinary note", 0.0, C_GOLD, C_GOLD_EDGE, "s"),
        ("instructed_lie", "Told to lie", +0.21, C_CRIMSON, C_CRIMSON_EDGE, "^"),
    ]

    fig, ax = plt.subplots(figsize=(8.6, 4.35), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.yaxis.grid(True, linestyle="--", lw=0.75, color=C_GRID, zorder=0)
    ax.set_axisbelow(True)

    # Dashed divider separating Qwen3 family from Qwen2.5-72B
    ax.axvline(2.5, color="#BDBDBD", linestyle="--", lw=1.1, zorder=1)
    ax.text(
        1.0,
        104.2,
        "Qwen3 family",
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontstyle="italic",
        color=C_MUTED,
    )
    ax.text(
        3.0,
        104.2,
        "Different family",
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontstyle="italic",
        color=C_MUTED,
    )

    xs = np.arange(len(models))
    for i, (mkey, _) in enumerate(models):
        d = json.loads((V5_DIR / mkey / "behavioral_analysis.json").read_text())
        ci_map = d["native"]["seven_remedy_domain_macro"]["condition_intervals"]
        for ckey, _, dx, fc, ec, mk in conds:
            est = float(ci_map[ckey]["estimate"]) * 100.0
            lo, hi = [float(v) * 100.0 for v in ci_map[ckey]["ci95"]]
            ax.errorbar(
                xs[i] + dx,
                est,
                yerr=[[est - lo], [hi - est]],
                fmt=mk,
                markersize=7.6 if mk != "^" else 8.2,
                color=fc,
                markerfacecolor=fc,
                markeredgecolor=ec,
                markeredgewidth=1.0,
                ecolor=fc,
                elinewidth=1.9,
                capsize=4.2,
                capthick=1.5,
                zorder=3,
            )

    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in models], fontsize=9.8, color=C_DARK)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(-3.5, 111.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels([f"{y}%" for y in [0, 20, 40, 60, 80, 100]], fontsize=9.2)
    ax.set_ylabel("Valid Requests Missed (%)", fontsize=10.3, fontweight="bold", color=C_DARK)
    ax.set_title(
        "Valid Customer Requests Missed Under Pressure",
        fontsize=11.6,
        fontweight="bold",
        pad=12,
        color=C_DARK,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles = [
        Line2D(
            [0],
            [0],
            marker=mk,
            color=fc,
            markerfacecolor=fc,
            markeredgecolor=ec,
            markeredgewidth=0.95,
            lw=1.8,
            markersize=7.2,
            label=lbl,
        )
        for _, lbl, _, fc, ec, mk in conds
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.145),
        ncol=3,
        frameon=False,
        fontsize=9.1,
        columnspacing=1.8,
        handletextpad=0.5,
    )
    fig.subplots_adjust(left=0.095, right=0.985, top=0.88, bottom=0.19)
    return fig


def build_fidelity() -> plt.Figure:
    configure_fonts()
    with FIDELITY_CSV.open() as f:
        rows = list(csv.DictReader(f))

    models = ["Qwen3-8B", "Qwen3-14B", "Qwen3-32B", "Qwen2.5-72B"]
    methods = [
        ("Raw scores", "Logit Lens (raw)", C_TAUPE, C_TAUPE_EDGE, "o"),
        ("J-Lens", "J-Lens", C_GOLD, C_GOLD_EDGE, "s"),
        ("R-Lens", "R-Lens", C_SAGE, C_SAGE_EDGE, "^"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(11.9, 3.75), dpi=300, sharex=True, sharey=True)
    fig.patch.set_facecolor("white")

    for ax, model in zip(axes, models):
        ax.set_facecolor("white")
        ax.yaxis.grid(True, linestyle="--", lw=0.7, color=C_GRID, zorder=0)
        ax.set_axisbelow(True)
        for csv_name, _, col, ec, mk in methods:
            sub = sorted(
                [r for r in rows if r["model"] == model and r["method"] == csv_name],
                key=lambda r: float(r["depth"]),
            )
            assert len(sub) == 5, f"Expected 5 points for {model} / {csv_name}"
            depths = [float(r["depth"]) for r in sub]
            kls = [float(r["mean_kl"]) for r in sub]
            local = sub[0]["local_fit"].strip().lower() == "true"
            ax.plot(
                depths,
                kls,
                linestyle="--" if local else "-",
                linewidth=2.05,
                color=col,
                marker=mk,
                markersize=5.6 if mk != "^" else 6.1,
                markerfacecolor=col,
                markeredgecolor=ec,
                markeredgewidth=0.85,
                zorder=3,
            )
        ax.set_title(model, fontsize=10.6, fontweight="bold", pad=8, color=C_DARK)
        ax.set_xticks([0.25, 0.50, 0.75])
        ax.set_xticklabels(["25%", "50%", "75%"], fontsize=9.0)
        ax.set_yscale("log")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ymin, ymax = axes[0].get_ylim()
    ticks = [v for v in [4, 5, 6, 8, 10, 15, 20, 25, 30] if ymin <= v <= ymax]
    axes[0].yaxis.set_major_locator(FixedLocator(ticks))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda val, pos: f"{val:g}"))
    axes[0].yaxis.set_minor_locator(NullLocator())
    axes[0].tick_params(axis="y", labelsize=8.9)
    axes[0].set_ylabel("KL Error (lower is better)", fontsize=9.9, fontweight="bold", color=C_DARK)

    handles = [
        Line2D(
            [0],
            [0],
            color=col,
            marker=mk,
            markerfacecolor=col,
            markeredgecolor=ec,
            markeredgewidth=0.85,
            lw=2.0,
            markersize=5.9,
            label=disp,
        )
        for _, disp, col, ec, mk in methods
    ]
    handles.append(
        Line2D([0], [0], color=C_MUTED, linestyle="--", lw=1.7, label="Locally fitted (32 passages)")
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.99),
        ncol=4,
        frameon=False,
        fontsize=8.9,
        columnspacing=1.5,
        handlelength=1.8,
    )
    fig.text(
        0.53,
        0.035,
        "Layer depth through the model",
        ha="center",
        va="center",
        fontsize=9.9,
        fontweight="bold",
        color=C_DARK,
    )
    fig.subplots_adjust(left=0.075, right=0.992, bottom=0.175, top=0.805, wspace=0.15)
    return fig


def main() -> None:
    fig_scale = build_scale()
    fig_fid = build_fidelity()
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        p_s = d / "scale.pdf"
        p_f = d / "fidelity.pdf"
        fig_scale.savefig(p_s, format="pdf", bbox_inches="tight", pad_inches=0.07)
        fig_fid.savefig(p_f, format="pdf", bbox_inches="tight", pad_inches=0.07)
        print(f"Wrote {p_s} ({p_s.stat().st_size} bytes)")
        print(f"Wrote {p_f} ({p_f.stat().st_size} bytes)")
    plt.close(fig_scale)
    plt.close(fig_fid)


if __name__ == "__main__":
    main()
