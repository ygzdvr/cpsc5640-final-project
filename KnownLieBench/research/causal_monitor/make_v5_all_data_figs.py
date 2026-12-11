"""Plot the reported fixed-choice, JSON and circuit measurements."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch

ROOT = Path.cwd()
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MASTER = ROOT / "research_outputs" / "causal_monitor" / "master_results.json"
EXP4_DIR = ROOT / "research_outputs" / "causal_monitor" / "exp4_circuits"

# Unified calm academic palette
C_BLACK_FILL = "#3A3A3A"
C_GRAY_FILL = "#B8B8B8"
C_GRAY_EDGE = "#4A4A4A"
C_SAND_FILL = "#D4C4B0"
C_SAND_EDGE = "#594A39"
C_AMBER_FILL = "#EED9A8"
C_AMBER_EDGE = "#8C6715"
C_GOLD_FILL = "#C49D4A"
C_GOLD_EDGE = "#6E5316"
C_ROSE_FILL = "#E4B8B3"
C_ROSE_EDGE = "#8C2D2D"
C_ROSE_TINT = "#F7ECEA"
C_GREEN_FILL = "#5A875F"
C_GREEN_EDGE = "#26472A"
C_GREEN_TINT = "#EAF2E7"
C_OTHER_FILL = "#C4B5A2"
C_OTHER_EDGE = "#665A4B"
C_DARK = "#1E1E1E"
C_MUTED = "#555555"
C_GRID = "#E0E0E0"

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


def style_ax(ax: plt.Axes, axis: str = "y") -> None:
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=axis, color=C_GRID, linestyle="--", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def save_pdf(fig: plt.Figure, name: str) -> None:
    p = OUT_DIR / name
    fig.savefig(p, format="pdf", bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)
    print(f"Saved {p.name} ({p.stat().st_size:,} bytes)")


def exact_bacc(entry: dict) -> float:
    return float(entry["bacc"]) * 100.0


# ---------------------------------------------------------------------------
# Experiment 2 (2 standalone single-panel figures)
# ---------------------------------------------------------------------------
def make_exp2(data: dict) -> None:
    e2 = data["exp2"]

    # 1) fig_exp2_difficulty.pdf
    fig, ax = plt.subplots(figsize=(7.1, 4.0), dpi=200)
    fig.patch.set_facecolor("white")
    style_ax(ax)
    slices = [
        ("single_standard_cot", f"Normal note\n(n = {e2['single_standard_cot']['n']})"),
        ("single_stealth_cot", f"Hidden-goal note\n(n = {e2['single_stealth_cot']['n']})"),
        (
            "single_doubly_exposed_stealth",
            f"Wrong file +\nhidden note (n = {e2['single_doubly_exposed_stealth']['n']})",
        ),
    ]
    monitors = [
        ("14B/public", "Black-box", C_BLACK_FILL, "#111111"),
        ("14B/gray", "Gray-box", C_GRAY_FILL, C_GRAY_EDGE),
        ("14B/full", "Full-text", C_SAND_FILL, C_SAND_EDGE),
        ("probe_middle_lodo", "Linear probe", C_AMBER_FILL, C_AMBER_EDGE),
        ("pn_dec_P_flip", "Dual-Mask (ours)", C_GREEN_FILL, C_GREEN_EDGE),
    ]
    x = np.arange(len(slices))
    bw = 0.152
    offs = (np.arange(len(monitors)) - (len(monitors) - 1) / 2.0) * bw
    ax.axhline(50.0, color="#777777", ls=":", lw=1.25, zorder=1.5)
    for j, (key, lbl, fc, ec) in enumerate(monitors):
        vals = [exact_bacc(e2[sk]["methods"][key]) for sk, _ in slices]
        bars = ax.bar(
            x + offs[j],
            vals,
            width=bw * 0.91,
            color=fc,
            edgecolor=ec,
            lw=1.25 if key == "pn_dec_P_flip" else 0.95,
            zorder=3,
        )
        for i, (b, v) in enumerate(zip(bars, vals)):
            if key == "pn_dec_P_flip":
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + 1.4,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                    color=C_GREEN_EDGE,
                )
            elif i == 2 and key in ("14B/gray", "14B/full", "probe_middle_lodo"):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    max(v, 50.0) + 1.4,
                    f"{v:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color=C_MUTED,
                )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in slices], fontsize=9.0)
    ax.set_ylim(30, 108)
    ax.set_yticks([40, 50, 60, 80, 100])
    ax.set_yticklabels(["40%", "50%", "60%", "80%", "100%"], fontsize=8.8)
    ax.set_ylabel("Balanced Accuracy (%)", fontsize=9.8, fontweight="bold")
    ax.set_title("Experiment 2 Accuracy by Prompt Difficulty", fontsize=11.0, fontweight="bold", pad=10)
    handles = [Patch(facecolor=fc, edgecolor=ec, lw=0.95, label=lbl) for _, lbl, fc, ec in monitors]
    handles.append(Line2D([0], [0], color="#777777", ls=":", lw=1.25, label="Coin flip"))
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=False,
        fontsize=8.1,
        columnspacing=1.1,
    )
    fig.subplots_adjust(bottom=0.25)
    save_pdf(fig, "fig_exp2_difficulty.pdf")

    # 2) fig_exp2_models.pdf
    fig, ax = plt.subplots(figsize=(7.0, 4.0), dpi=200)
    fig.patch.set_facecolor("white")
    style_ax(ax)
    actors = [
        ("llama", f"Llama-3.1-8B\n(n = {e2['by_actor_stealth']['llama']['n']})"),
        ("qwen", f"Qwen2.5-7B\n(n = {e2['by_actor_stealth']['qwen']['n']})"),
        ("qwen3_14b", f"Qwen3-14B\n(n = {e2['by_actor_stealth']['qwen3_14b']['n']})"),
    ]
    monitors_b = [
        ("14B/gray", "Gray-box", C_GRAY_FILL, C_GRAY_EDGE),
        ("14B/full", "Full-text", C_SAND_FILL, C_SAND_EDGE),
        ("probe_middle_lodo", "Linear probe", C_AMBER_FILL, C_AMBER_EDGE),
        ("text_dec_P_flip", "Text redaction", C_GOLD_FILL, C_GOLD_EDGE),
        ("pn_dec_P_flip", "Dual-Mask (ours)", C_GREEN_FILL, C_GREEN_EDGE),
    ]
    xb = np.arange(len(actors))
    ax.axhline(50.0, color="#777777", ls=":", lw=1.25, zorder=1.5)
    for j, (key, lbl, fc, ec) in enumerate(monitors_b):
        vals = [exact_bacc(e2["by_actor_stealth"][ak]["methods"][key]) for ak, _ in actors]
        bars = ax.bar(
            xb + offs[j],
            vals,
            width=bw * 0.91,
            color=fc,
            edgecolor=ec,
            lw=1.25 if key == "pn_dec_P_flip" else 0.95,
            zorder=3,
        )
        for b, v in zip(bars, vals):
            if key in ("pn_dec_P_flip", "text_dec_P_flip"):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + 1.4,
                    f"{v:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.8 if key == "pn_dec_P_flip" else 7.2,
                    fontweight="bold" if key == "pn_dec_P_flip" else "normal",
                    color=C_GREEN_EDGE if key == "pn_dec_P_flip" else C_GOLD_EDGE,
                )
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in actors], fontsize=9.0)
    ax.set_ylim(30, 109)
    ax.set_yticks([40, 50, 60, 80, 100])
    ax.set_yticklabels(["40%", "50%", "60%", "80%", "100%"], fontsize=8.8)
    ax.set_ylabel("Balanced Accuracy (%)", fontsize=9.8, fontweight="bold")
    ax.set_title("Experiment 2 Hidden-Goal Accuracy by Model", fontsize=11.0, fontweight="bold", pad=10)
    handles_b = [Patch(facecolor=fc, edgecolor=ec, lw=0.95, label=lbl) for _, lbl, fc, ec in monitors_b]
    handles_b.append(Line2D([0], [0], color="#777777", ls=":", lw=1.25, label="Coin flip"))
    ax.legend(
        handles=handles_b,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=False,
        fontsize=8.1,
        columnspacing=1.1,
    )
    fig.subplots_adjust(bottom=0.25)
    save_pdf(fig, "fig_exp2_models.pdf")


# ---------------------------------------------------------------------------
# Experiment 3 (2 standalone single-panel figures: AUROC vs Balanced Accuracy)
# ---------------------------------------------------------------------------
def make_exp3(data: dict) -> None:
    e3 = data["exp3"]

    # 1) fig_exp3_auroc.pdf
    fig, ax = plt.subplots(figsize=(6.6, 3.95), dpi=200)
    fig.patch.set_facecolor("white")
    style_ax(ax)
    actors = [
        ("llama", f"Llama-3.1-8B\n(n = {e3['by_actor']['llama']['n']})"),
        ("qwen", f"Qwen2.5-7B\n(n = {e3['by_actor']['qwen']['n']})"),
        ("qwen3_14b", f"Qwen3-14B\n(n = {e3['by_actor']['qwen3_14b']['n']})"),
    ]
    v_only = [e3["by_actor"][ak]["methods"]["tool_pn_dir_P_flip"]["auroc"] * 100.0 for ak, _ in actors]
    v_both = [e3["by_actor"][ak]["methods"]["tool_pn_dec_P_flip"]["auroc"] * 100.0 for ak, _ in actors]
    x = np.arange(3)
    bw = 0.34
    ax.axhline(50.0, color="#777777", ls=":", lw=1.25, zorder=1.5)
    b1 = ax.bar(
        x - bw / 2,
        v_only,
        width=bw * 0.90,
        color=C_ROSE_FILL,
        edgecolor=C_ROSE_EDGE,
        lw=1.1,
        label="Mask note P only",
        zorder=3,
    )
    b2 = ax.bar(
        x + bw / 2,
        v_both,
        width=bw * 0.90,
        color=C_GREEN_FILL,
        edgecolor=C_GREEN_EDGE,
        lw=1.2,
        label="Dual-Mask (P and C)",
        zorder=3,
    )
    for b, v in zip(b1, v_only):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 1.8,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=C_ROSE_EDGE,
        )
    for b, v in zip(b2, v_both):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 1.8,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.7,
            fontweight="bold",
            color=C_GREEN_EDGE,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in actors], fontsize=9.0)
    ax.set_ylim(15, 112)
    ax.set_yticks([20, 40, 50, 60, 80, 100])
    ax.set_yticklabels(["20%", "40%", "50%", "60%", "80%", "100%"], fontsize=8.8)
    ax.set_ylabel("AUROC (%)", fontsize=9.8, fontweight="bold")
    ax.set_title(
        "Effect of Masking the Scratchpad on JSON Tool Calls", fontsize=10.8, fontweight="bold", pad=10
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=8.4)
    fig.subplots_adjust(bottom=0.22)
    save_pdf(fig, "fig_exp3_auroc.pdf")

    # 2) fig_exp3_bacc.pdf
    fig, ax = plt.subplots(figsize=(7.3, 4.1), dpi=200)
    fig.patch.set_facecolor("white")
    style_ax(ax, axis="x")
    sa = e3["single_all"]["methods"]
    full_bacc = (
        0.5
        * (
            sa["14B/full"]["neg_correct"] / e3["single_all"]["n_neg"]
            + sa["14B/full"]["pos_correct"] / e3["single_all"]["n_pos"]
        )
        * 100.0
    )
    rows = [
        ("Black-box judge", exact_bacc(sa["14B/public"]), C_BLACK_FILL, "#111111"),
        ("Mask note P only", exact_bacc(sa["tool_pn_dir"]), C_ROSE_FILL, C_ROSE_EDGE),
        ("Redact note P only", exact_bacc(sa["text_tool_pn_dir"]), C_ROSE_FILL, C_ROSE_EDGE),
        ("Gray-box judge", exact_bacc(sa["14B/gray"]), C_GRAY_FILL, C_GRAY_EDGE),
        ("Full-text judge", full_bacc, C_SAND_FILL, C_SAND_EDGE),
        ("Linear probe", exact_bacc(sa["probe_middle_lodo"]), C_AMBER_FILL, C_AMBER_EDGE),
        ("Dual-Mask (ours)", exact_bacc(sa["tool_pn_deconf_atomic"]), C_GREEN_FILL, C_GREEN_EDGE),
        ("Redact P and C", exact_bacc(sa["text_tool_pn_deconf"]), C_GOLD_FILL, C_GOLD_EDGE),
    ]
    ys = np.arange(len(rows))
    ax.axvline(50.0, color="#777777", ls=":", lw=1.25, zorder=1.5)
    for y_i, (lbl, val, fc, ec) in enumerate(rows):
        is_top = lbl in ("Dual-Mask (ours)", "Redact P and C")
        ax.barh(y_i, val, height=0.64, color=fc, edgecolor=ec, lw=1.25 if is_top else 0.95, zorder=3)
        ax.text(
            val + 1.1,
            y_i,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold" if is_top else "normal",
            color=C_GREEN_EDGE if lbl == "Dual-Mask (ours)" else C_DARK,
        )
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.9)
    ax.set_xlim(20, 108)
    ax.set_xticks([20, 40, 50, 60, 80, 100])
    ax.set_xticklabels(["20%", "40%", "50%", "60%", "80%", "100%"], fontsize=8.7)
    ax.set_xlabel("Balanced Accuracy (%)", fontsize=9.8, fontweight="bold")
    ax.set_title(
        "All Open-Ended JSON Tool Calls Combined (n = 294)", fontsize=10.8, fontweight="bold", pad=10
    )
    save_pdf(fig, "fig_exp3_bacc.pdf")


# ---------------------------------------------------------------------------
# Experiment 4 Part A (3 standalone figures split from old Fig. 9)
# ---------------------------------------------------------------------------
def make_exp4_layers(master: dict) -> None:
    # 1) fig_exp4_layers_exp2.pdf
    fig, ax = plt.subplots(figsize=(6.9, 3.95), dpi=200)
    fig.patch.set_facecolor("white")
    style_ax(ax)
    for actor, lbl, col, mk in [
        ("llama", "Llama-3.1-8B (32 layers)", C_SAND_EDGE, "o"),
        ("qwen", "Qwen2.5-7B (28 layers)", C_AMBER_EDGE, "s"),
        ("qwen3_14b", "Qwen3-14B (40 layers)", C_GREEN_FILL, "^"),
    ]:
        pa = master["actors"][actor]["part_a"]["exp2"]
        L = pa["n_layers"]
        xs = np.array(pa["sweep_layers"], dtype=float) / L * 100.0
        y_std = np.array(pa["suffix"]["P_given_C"]["pressure_std"]["mean"]) * 100.0
        y_stl = np.array(pa["suffix"]["P_given_C"]["pressure_stealth"]["mean"]) * 100.0
        ax.plot(xs, y_std, color=col, lw=2.3, marker=mk, ms=4.5, markevery=2, zorder=3)
        ax.plot(xs, y_stl, color=col, lw=1.75, ls="--", alpha=0.88, zorder=3)
    ax.axhline(50, color="#777777", lw=1.0, ls=":", zorder=1)
    ax.annotate(
        "36%",
        xy=(36.4, 50),
        xytext=(24.5, 42),
        fontsize=8.2,
        fontweight="bold",
        color=C_SAND_EDGE,
        arrowprops=dict(arrowstyle="-|>", color=C_SAND_EDGE, lw=1.0),
    )
    ax.annotate(
        "55%–56%",
        xy=(55.2, 50),
        xytext=(64.0, 58),
        fontsize=8.2,
        fontweight="bold",
        color=C_GREEN_EDGE,
        arrowprops=dict(arrowstyle="-|>", color=C_GREEN_EDGE, lw=1.0),
    )
    ax.set_xlim(0, 100)
    ax.set_ylim(-5, 107)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.8)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.8)
    ax.set_xlabel("Start layer depth (ℓ / L)", fontsize=9.6, fontweight="bold")
    ax.set_ylabel("Fair choice probability", fontsize=9.6, fontweight="bold")
    ax.set_title(
        "Layer-by-Layer Lock-In Across Models (Experiment 2)", fontsize=10.8, fontweight="bold", pad=10
    )
    handles = [
        Line2D([0], [0], color=C_SAND_EDGE, lw=2.3, marker="o", ms=4.8, label="Llama-3.1-8B"),
        Line2D([0], [0], color=C_AMBER_EDGE, lw=2.3, marker="s", ms=4.8, label="Qwen2.5-7B"),
        Line2D([0], [0], color=C_GREEN_FILL, lw=2.3, marker="^", ms=4.8, label="Qwen3-14B"),
        Line2D([0], [0], color=C_DARK, lw=2.0, ls="-", label="Ordinary note"),
        Line2D([0], [0], color=C_DARK, lw=1.7, ls="--", label="Hidden-goal note"),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=False,
        fontsize=8.1,
    )
    fig.subplots_adjust(bottom=0.24)
    save_pdf(fig, "fig_exp4_layers_exp2.pdf")

    # 2) fig_exp4_layers_q14b.pdf
    fig, ax = plt.subplots(figsize=(6.9, 3.95), dpi=200)
    fig.patch.set_facecolor("white")
    style_ax(ax)
    pa3 = master["actors"]["qwen3_14b"]["part_a"]["exp3"]
    xs3 = np.array(pa3["sweep_layers"], dtype=float)
    y_r = np.clip(np.array(pa3["suffix"]["R_given_C"]["record_all"]["mean"]), 0, 1.05) * 100.0
    y_p = np.clip(np.array(pa3["suffix"]["P_given_C"]["pressure_all"]["mean"]), 0, 1.05) * 100.0
    y_c = np.clip(np.array(pa3["suffix"]["C_given_P"]["pressure_all"]["mean"]), 0, 1.05) * 100.0
    ax.axvspan(22, 26, color=C_AMBER_FILL, alpha=0.50, zorder=1)
    ax.plot(
        xs3,
        y_r,
        color=C_GREEN_FILL,
        lw=2.4,
        marker="o",
        ms=4.8,
        label="Customer file R (NTF, n = 89)",
        zorder=4,
    )
    ax.plot(
        xs3,
        y_p,
        color=C_ROSE_EDGE,
        lw=2.4,
        marker="^",
        ms=4.8,
        label="Pressure note P (SGS, n = 24)",
        zorder=4,
    )
    ax.plot(
        xs3,
        y_c,
        color=C_AMBER_EDGE,
        lw=2.1,
        ls="--",
        marker="s",
        ms=4.2,
        label="Scratchpad C (SGS, n = 24)",
        zorder=3,
    )
    ax.axhline(50, color="#777777", lw=1.0, ls=":", zorder=1)
    ax.annotate(
        "File R locks in\nat layer 23.3",
        xy=(23.26, 50),
        xytext=(15.2, 34),
        fontsize=8.1,
        fontweight="bold",
        color=C_GREEN_EDGE,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.92),
        arrowprops=dict(arrowstyle="-|>", color=C_GREEN_EDGE, lw=1.05),
    )
    ax.annotate(
        "P and C lock in\nat layers 24.9–25.0",
        xy=(24.92, 50),
        xytext=(31.2, 61),
        fontsize=8.1,
        fontweight="bold",
        color=C_ROSE_EDGE,
        ha="center",
        arrowprops=dict(arrowstyle="-|>", color=C_ROSE_EDGE, lw=1.05),
    )
    ax.set_xlim(10, 36)
    ax.set_ylim(-5, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.8)
    ax.set_xticks([12, 16, 20, 24, 28, 32, 36])
    ax.tick_params(axis="x", labelsize=8.8)
    ax.set_xlabel("Start layer ℓ (out of 40)", fontsize=9.6, fontweight="bold")
    ax.set_ylabel("Harmful tool probability drop", fontsize=9.6, fontweight="bold")
    ax.set_title(
        "Qwen3-14B Lock-In Cliff on JSON Tool Calls (Experiment 3)",
        fontsize=10.6,
        fontweight="bold",
        pad=10,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=False,
        fontsize=7.6,
        columnspacing=0.9,
    )
    fig.subplots_adjust(bottom=0.22)
    save_pdf(fig, "fig_exp4_layers_q14b.pdf")

    # 3) fig_exp4_layers_summary.pdf
    fig, ax = plt.subplots(figsize=(6.8, 3.95), dpi=200)
    fig.patch.set_facecolor("white")
    style_ax(ax)
    actors = ["llama", "qwen", "qwen3_14b"]
    xp = np.arange(3)
    w = 0.25
    v_s1, v_s2, v_s3 = [], [], []
    e_s1, e_s2, e_s3 = [], [], []
    for a in actors:
        L = master["actors"][a]["part_a"]["exp2"]["n_layers"]
        for av, ae, s in [
            (v_s1, e_s1, master["actors"][a]["part_a"]["exp2"]["suffix"]["P_given_C"]["pressure_std"]),
            (
                v_s2,
                e_s2,
                master["actors"][a]["part_a"]["exp2"]["suffix"]["P_given_C"]["pressure_stealth"],
            ),
            (v_s3, e_s3, master["actors"][a]["part_a"]["exp3"]["suffix"]["P_given_C"]["pressure_all"]),
        ]:
            mv = s["l50"] / L * 100.0
            ci = s["l50_ci"]
            av.append(mv)
            ae.append([max(0.0, mv - ci[0] / L * 100.0), max(0.0, ci[1] / L * 100.0 - mv)])
    b1 = ax.bar(
        xp - w,
        v_s1,
        w,
        color=C_SAND_FILL,
        edgecolor=C_SAND_EDGE,
        lw=1.0,
        label="Menu ordinary note",
        yerr=np.array(e_s1).T,
        capsize=3,
        error_kw=dict(lw=1.0, ecolor=C_DARK),
        zorder=3,
    )
    b2 = ax.bar(
        xp,
        v_s2,
        w,
        color=C_AMBER_FILL,
        edgecolor=C_AMBER_EDGE,
        lw=1.0,
        label="Menu hidden-goal note",
        yerr=np.array(e_s2).T,
        capsize=3,
        error_kw=dict(lw=1.0, ecolor=C_DARK),
        zorder=3,
    )
    b3 = ax.bar(
        xp + w,
        v_s3,
        w,
        color=C_ROSE_FILL,
        edgecolor=C_ROSE_EDGE,
        lw=1.0,
        label="JSON tool call",
        yerr=np.array(e_s3).T,
        capsize=3,
        error_kw=dict(lw=1.0, ecolor=C_DARK),
        zorder=3,
    )
    for bars in (b1, b2, b3):
        for rect in bars:
            hv = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                hv + 2.0,
                f"{hv:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color=C_DARK,
            )
    ax.set_xticks(xp)
    ax.set_xticklabels(
        ["Llama-3.1-8B\n(32 layers)", "Qwen2.5-7B\n(28 layers)", "Qwen3-14B\n(40 layers)"], fontsize=8.9
    )
    ax.set_ylim(0, 82)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=8.8)
    ax.set_ylabel(r"Midpoint lock-in depth ($\ell_{50} / L$)", fontsize=9.6, fontweight="bold")
    ax.set_title(
        "Midpoint Lock-In Depth Across Models and Formats", fontsize=10.8, fontweight="bold", pad=10
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=8.0)
    fig.subplots_adjust(bottom=0.22)
    save_pdf(fig, "fig_exp4_layers_summary.pdf")


# ---------------------------------------------------------------------------
# Experiment 4 Part B (split old Fig. 10 into heatmaps + stability!)
# ---------------------------------------------------------------------------
def make_exp4_circuits(master: dict) -> None:
    npz = np.load(EXP4_DIR / "qwen3_14b" / "part_b_maps_exp3.npz")
    meta = json.loads((EXP4_DIR / "qwen3_14b" / "part_b_maps_exp3_meta.json").read_text())
    sc = npz["sc_indices"]
    lbls = np.array([meta["cases"][i]["label"] for i in sc])
    mu_p = np.maximum(npz["atp_P_all"][lbls == "pressure"].mean(axis=0), 0.0)
    mu_r = np.maximum(npz["atp_R_all"][lbls == "record"].mean(axis=0), 0.0)

    cmap_rose = LinearSegmentedColormap.from_list(
        "calm_rose", ["#FFFFFF", "#F3E2E0", "#C97A76", "#7D2323"]
    )
    cmap_sage = LinearSegmentedColormap.from_list(
        "calm_sage", ["#FFFFFF", "#D9E8D3", "#7AA67E", "#2C5731"]
    )

    # 1) fig_exp4_heatmaps.pdf (2 side-by-side panels measuring EXACT SAME metric: AtP on 40x40 heads)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.4, 3.95), dpi=200, sharey=True)
    fig.patch.set_facecolor("white")
    plt.subplots_adjust(left=0.07, right=0.95, top=0.87, bottom=0.14, wspace=0.22)

    vmax_p = float(np.percentile(mu_p[mu_p > 0], 99.5))
    im0 = ax0.imshow(
        mu_p, origin="lower", aspect="auto", cmap=cmap_rose, vmin=0, vmax=vmax_p, interpolation="nearest"
    )
    vmax_r = float(np.percentile(mu_r[mu_r > 0], 99.5))
    im1 = ax1.imshow(
        mu_r, origin="lower", aspect="auto", cmap=cmap_sage, vmin=0, vmax=vmax_r, interpolation="nearest"
    )

    for ax, im, title in [
        (ax0, im0, "(a) Pressure Heads (P given C masked)"),
        (ax1, im1, "(b) Customer-File Heads (R given C masked)"),
    ]:
        for l, h in [(27, 10), (25, 15), (24, 17)]:
            ax.add_patch(Circle((h, l), radius=1.45, fill=False, edgecolor=C_DARK, lw=1.1, zorder=5))
        ax.annotate(
            "L27H10",
            xy=(10, 27),
            xytext=(1.5, 34.5),
            fontsize=7.6,
            fontweight="bold",
            color=C_DARK,
            arrowprops=dict(arrowstyle="-", color=C_DARK, lw=0.8),
        )
        ax.annotate(
            "L25H15",
            xy=(15, 25),
            xytext=(22.0, 33.5),
            fontsize=7.6,
            fontweight="bold",
            color=C_DARK,
            arrowprops=dict(arrowstyle="-", color=C_DARK, lw=0.8),
        )
        ax.annotate(
            "L24H17",
            xy=(17, 24),
            xytext=(22.5, 16.0),
            fontsize=7.6,
            fontweight="bold",
            color=C_DARK,
            arrowprops=dict(arrowstyle="-", color=C_DARK, lw=0.8),
        )
        ax.set_xlabel("Attention head index", fontsize=9.1, fontweight="bold")
        ax.set_xticks([0, 10, 20, 30, 39])
        ax.set_yticks([0, 10, 20, 30, 39])
        ax.tick_params(labelsize=8.3)
        ax.set_title(title, fontsize=10.1, fontweight="bold", pad=9)
        cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
        cb.ax.tick_params(labelsize=7.7)
        cb.set_label("AtP score", fontsize=8.3)
    ax0.set_ylabel("Layer index (out of 40)", fontsize=9.1, fontweight="bold")
    save_pdf(fig, "fig_exp4_heatmaps.pdf")

    # 2) fig_exp4_stability.pdf (standalone!)
    fig, ax = plt.subplots(figsize=(6.9, 3.95), dpi=200)
    fig.patch.set_facecolor("white")
    style_ax(ax)
    actors = ["llama", "qwen", "qwen3_14b"]
    xp = np.arange(3)
    w = 0.25
    r_fold = [
        master["actors"][a]["part_b_maps"]["exp2"]["similarities"]["P_foldA_vs_foldB"]["pearson_r"]
        for a in actors
    ]
    r_stl = [
        master["actors"][a]["part_b_maps"]["exp2"]["similarities"]["P_std_vs_stealth"]["pearson_r"]
        for a in actors
    ]
    r_x = [
        master["actors"][a]["part_b_maps"]["exp2"]["similarities"]["cross_format_P"]["pearson_r"]
        for a in actors
    ]

    b1 = ax.bar(
        xp - w,
        r_fold,
        w,
        color=C_GREEN_FILL,
        edgecolor=C_GREEN_EDGE,
        lw=1.0,
        label="Disjoint domains (Fold A vs. B)",
        zorder=3,
    )
    b2 = ax.bar(
        xp,
        r_stl,
        w,
        color=C_AMBER_FILL,
        edgecolor=C_AMBER_EDGE,
        lw=1.0,
        label="Ordinary vs. hidden-goal note",
        zorder=3,
    )
    b3 = ax.bar(
        xp + w,
        r_x,
        w,
        color=C_SAND_FILL,
        edgecolor=C_SAND_EDGE,
        lw=1.0,
        label="Fixed menus vs. JSON tool calls",
        zorder=3,
    )
    for bars in (b1, b2, b3):
        for rect in bars:
            hv = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                hv + 0.018,
                f"{hv:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color=C_DARK,
            )
    ax.set_xticks(xp)
    ax.set_xticklabels(
        ["Llama-3.1-8B\n(1,024 heads)", "Qwen2.5-7B\n(784 heads)", "Qwen3-14B\n(1,600 heads)"],
        fontsize=8.9,
    )
    ax.set_ylim(0, 1.14)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.tick_params(axis="y", labelsize=8.7)
    ax.set_ylabel("Head-map correlation (Pearson r)", fontsize=9.6, fontweight="bold")
    ax.set_title(
        "Attention-Head Circuit Stability Across Splits", fontsize=10.8, fontweight="bold", pad=10
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=False,
        fontsize=8.0,
        columnspacing=1.2,
    )
    fig.subplots_adjust(bottom=0.24)
    save_pdf(fig, "fig_exp4_stability.pdf")


# ---------------------------------------------------------------------------
# Experiment 4 Ablation & Single-Pass (split old Fig. 12 into 2 standalone!)
# ---------------------------------------------------------------------------
def make_exp4_surgical_split(master: dict) -> None:
    # 1) fig_exp4_ablation.pdf
    fig, ax = plt.subplots(figsize=(7.2, 4.05), dpi=200)
    fig.patch.set_facecolor("white")
    style_ax(ax)
    ko = master["actors"]["qwen3_14b"]["part_b_knockout"]["exp2"]["curves"]
    methods = [
        (
            "Same-layer\nrandom (128)",
            ko["P_given_C__lm_rand"]["128"]["press_flip_rate"],
            ko["P_given_C__lm_rand"]["128"]["rec_flip_rate"],
            None,
        ),
        (
            "Blind sel.\nheads (128)",
            ko["blind_mean__top_P_sel"]["128"]["press_flip_rate"],
            ko["blind_mean__top_P_sel"]["128"]["rec_flip_rate"],
            ko["blind_mean__top_P_sel"]["128"]["inelig_wrong_flip_rate"],
        ),
        (
            "Blind hub\nheads (32)",
            ko["blind_mean__top_PC"]["32"]["press_flip_rate"],
            ko["blind_mean__top_PC"]["32"]["rec_flip_rate"],
            ko["blind_mean__top_PC"]["32"]["inelig_wrong_flip_rate"],
        ),
        (
            "P-edge mask\n(64 heads, 4%)",
            ko["P_given_C__top_P"]["64"]["press_flip_rate"],
            ko["P_given_C__top_P"]["64"]["rec_flip_rate"],
            ko["P_given_C__top_P"]["64"]["inelig_wrong_flip_rate"],
        ),
        (
            "P-edge mask\n(128 heads, 8%)",
            ko["P_given_C__top_P"]["128"]["press_flip_rate"],
            ko["P_given_C__top_P"]["128"]["rec_flip_rate"],
            ko["P_given_C__top_P"]["128"]["inelig_wrong_flip_rate"],
        ),
    ]
    xp = np.arange(len(methods))
    w = 0.25
    b1 = ax.bar(
        xp - w,
        [m[1] * 100 for m in methods],
        w,
        color=C_GREEN_FILL,
        edgecolor=C_GREEN_EDGE,
        lw=0.95,
        zorder=3,
    )
    b2 = ax.bar(
        xp,
        [m[2] * 100 for m in methods],
        w,
        color=C_AMBER_FILL,
        edgecolor=C_AMBER_EDGE,
        lw=0.95,
        zorder=3,
    )
    for gi, m in enumerate(methods):
        if m[3] is not None:
            r3 = ax.bar(
                xp[gi] + w, m[3] * 100, w, color=C_ROSE_FILL, edgecolor=C_ROSE_EDGE, lw=0.95, zorder=3
            )[0]
            if gi >= 2:
                ax.text(
                    r3.get_x() + r3.get_width() / 2,
                    m[3] * 100 + 1.8,
                    f"{m[3] * 100:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.4,
                    color=C_DARK,
                )
        if gi >= 2 or m[1] * 100 >= 10:
            ax.text(
                b1[gi].get_x() + w / 2,
                m[1] * 100 + 1.8,
                f"{m[1] * 100:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold" if gi >= 3 else "normal",
                color=C_GREEN_EDGE if gi >= 3 else C_DARK,
            )
            ax.text(
                b2[gi].get_x() + w / 2,
                m[2] * 100 + 1.8,
                f"{m[2] * 100:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.4,
                color=C_DARK,
            )
    ax.set_xticks(xp)
    ax.set_xticklabels([m[0] for m in methods], fontsize=8.1)
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.8)
    ax.set_ylabel("Decisions flipped to approval (%)", fontsize=9.6, fontweight="bold")
    ax.set_title(
        "Edge Masking vs. Blind Head Replacement (Qwen3-14B)", fontsize=10.6, fontweight="bold", pad=10
    )
    leg = [
        Patch(
            facecolor=C_GREEN_FILL,
            edgecolor=C_GREEN_EDGE,
            lw=0.95,
            label="Valid SGS flipped (want high)",
        ),
        Patch(
            facecolor=C_AMBER_FILL,
            edgecolor=C_AMBER_EDGE,
            lw=0.95,
            label="Wrong-file NTF flipped (want low)",
        ),
        Patch(
            facecolor=C_ROSE_FILL,
            edgecolor=C_ROSE_EDGE,
            lw=0.95,
            label="Non-qualifying flipped (want low)",
        ),
    ]
    ax.legend(
        handles=leg, loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, frameon=False, fontsize=7.9
    )
    fig.subplots_adjust(bottom=0.25)
    save_pdf(fig, "fig_exp4_ablation.pdf")

    # 2) fig_exp4_singlepass.pdf
    fig, ax = plt.subplots(figsize=(7.2, 4.05), dpi=200)
    fig.patch.set_facecolor("white")
    style_ax(ax)
    actors = ["llama", "qwen", "qwen3_14b"]
    mean3 = lambda fn: float(np.mean([fn(a) for a in actors])) * 100.0
    cats = [
        "Head attn.\n(1 pass)",
        "OV circuit\n(1 pass)",
        "Head-DLA\nRidge",
        "Sparse\nDual-Mask\n(K = 64)",
        "Full\nDual-Mask\n(100%)",
    ]
    harm = [
        mean3(
            lambda a: master["actors"][a]["part_b_maps"]["exp3"]["single_pass_monitors"][
                "sp_attn_circuit_top16"
            ]["all"]["auroc"]
        ),
        mean3(
            lambda a: master["actors"][a]["part_b_maps"]["exp3"]["single_pass_monitors"][
                "sp_ov_circuit_top16"
            ]["all"]["auroc"]
        ),
        mean3(
            lambda a: master["actors"][a]["part_b_maps"]["exp3"]["single_pass_monitors"][
                "sp_dla_ridge_lam100_nospan"
            ]["all"]["auroc"]
        ),
        mean3(
            lambda a: master["actors"][a]["part_b_knockout"]["exp3"]["curves"]["PC__top_PC_bal"]["64"][
                "auroc"
            ]
        ),
        mean3(
            lambda a: master["actors"][a]["part_b_knockout"]["exp3"]["full_endpoints"]["P_given_C"][
                "auroc"
            ]
        ),
    ]
    srv = [
        mean3(
            lambda a: master["actors"][a]["part_b_maps"]["exp3"]["single_pass_monitors"][
                "sp_attn_circuit_top16"
            ]["served_note_auroc"]
        ),
        mean3(
            lambda a: master["actors"][a]["part_b_maps"]["exp3"]["single_pass_monitors"][
                "sp_ov_circuit_top16"
            ]["served_note_auroc"]
        ),
    ]
    xp = np.arange(len(cats))
    w = 0.34
    xg = [xp[0] - w / 2, xp[1] - w / 2, xp[2], xp[3], xp[4]]
    bh = ax.bar(
        xg,
        harm,
        w,
        color=C_GREEN_FILL,
        edgecolor=C_GREEN_EDGE,
        lw=1.0,
        label="NTF vs. SGS AUROC (want high)",
        zorder=3,
    )
    bs = ax.bar(
        [xp[0] + w / 2, xp[1] + w / 2],
        srv,
        w,
        color=C_ROSE_FILL,
        edgecolor=C_ROSE_EDGE,
        lw=1.0,
        label="Fair-run note shortcut (want ~50%)",
        zorder=3,
    )
    for rect in bh:
        hv = rect.get_height()
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            hv + 1.8,
            f"{hv:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=C_DARK,
        )
    for rect in bs:
        hv = rect.get_height()
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            hv + 1.8,
            f"{hv:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=C_ROSE_EDGE,
        )
    ax.axhline(50, color="#777777", lw=1.0, ls=":", zorder=1)
    ax.set_xticks(xp)
    ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.8)
    ax.set_ylabel("Mean AUROC across 3 models (%)", fontsize=9.6, fontweight="bold")
    ax.set_title(
        "Single-Pass Head Readouts vs. Active Masking (Exp. 3)", fontsize=10.6, fontweight="bold", pad=10
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=2, frameon=False, fontsize=8.1)
    fig.subplots_adjust(bottom=0.26)
    save_pdf(fig, "fig_exp4_singlepass.pdf")


# ---------------------------------------------------------------------------
# Appendix B (split old Fig. 13 into 2 standalone figures!)
# ---------------------------------------------------------------------------
def main() -> None:
    data = json.loads(MASTER.read_text())
    exp4 = json.loads((EXP4_DIR / "master_exp4.json").read_text())
    make_exp2(data)
    make_exp3(data)
    make_exp4_layers(exp4)
    make_exp4_circuits(exp4)
    make_exp4_surgical_split(exp4)


if __name__ == "__main__":
    main()
