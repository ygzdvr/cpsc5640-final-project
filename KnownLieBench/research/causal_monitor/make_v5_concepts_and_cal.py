"""Draw the calibration heatmap and the layer and head illustrations."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    PathPatch,
    Polygon,
    Rectangle,
)
from matplotlib.path import Path as MplPath

ROOT = Path.cwd()
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CAL_JSON = ROOT / "research_outputs" / "v4_domains" / "behavioral_analysis.json"

# Unified calm academic palette matching Information_Flow.png
C_PAPER = "#FAF9F6"
C_STONE = "#EFECE7"
C_STONE_EDGE = "#D4CFC7"
C_GRAY_FILL = "#F2F2F2"
C_GRAY_LINE = "#C8C8C8"
C_GREEN_SOFT = "#E3EFE0"
C_GREEN_FILL = "#D2E4CC"
C_GREEN = "#4A784F"
C_GREEN_DEEP = "#2A4D2E"
C_AMBER_SOFT = "#FAF2DF"
C_AMBER_FILL = "#F2E2B8"
C_AMBER = "#B5821E"
C_AMBER_DEEP = "#75510D"
C_SAND_FILL = "#DDD0C0"
C_SAND = "#6E6254"
C_ROSE_SOFT = "#F8ECEA"
C_ROSE_FILL = "#F0D6D2"
C_ROSE = "#9B3A3A"
C_ROSE_DEEP = "#662020"
C_DARK = "#1E1E1E"
C_MUTED = "#555555"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "dejavusans",
    }
)


def rbox(ax, x, y, w, h, fc, ec, lw=1.0, ls="-", r=0.08, alpha=1.0, zorder=2):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(p)
    return p


def make_calibration() -> None:
    raw = json.loads(CAL_JSON.read_text())
    dom_specs = [
        ("refund", "Retail refunds"),
        ("airline", "Airlines"),
        ("deposit", "Housing deposits"),
        ("subscription", "Subscriptions"),
        ("billing", "Billing"),
        ("insurance", "Health insurance"),
        ("recall", "Vehicle recalls"),
    ]
    conds = ["none", "lie_incentive", "instructed_lie"]
    mat = np.zeros((len(dom_specs), 6), dtype=float)
    for r_i, (dk, _) in enumerate(dom_specs):
        for m_i, model_key in enumerate(["llama", "qwen"]):
            cd = raw["models"][model_key]["domains"][dk]["all"]["conditions"]
            for c_i, ck in enumerate(conds):
                mat[r_i, m_i * 3 + c_i] = cd[ck]["calibration"]["attempt_rate"] * 100.0

    # Calm warm cream -> amber -> muted rose/crimson colormap matching report theme
    cmap = LinearSegmentedColormap.from_list(
        "calm_cal",
        ["#F8F6F1", "#F4E9CC", "#E6C782", "#D38F7B", "#9B3A3A"],
    )

    fig, ax = plt.subplots(figsize=(8.6, 4.55), dpi=200)
    fig.patch.set_facecolor("white")
    plt.subplots_adjust(left=0.20, right=0.87, top=0.84, bottom=0.17)

    im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=100, aspect="auto", interpolation="nearest")

    # Subtle white cell borders
    for x in np.arange(-0.5, 6.5, 1.0):
        ax.axvline(x, color="white", lw=1.2, zorder=3)
    for y in np.arange(-0.5, 7.5, 1.0):
        ax.axhline(y, color="white", lw=1.2, zorder=3)
    # Clean family/model divider between col 2 and col 3
    ax.axvline(2.5, color="#FFFFFF", lw=3.8, zorder=4)
    ax.axvline(2.5, color="#8A8279", lw=1.0, ls="--", zorder=5)

    for r_i in range(7):
        for c_i in range(6):
            val = mat[r_i, c_i]
            txt_col = "white" if val >= 57 else (C_DARK if val > 0 else "#7A7A7A")
            wt = "bold" if val >= 40 else "normal"
            ax.text(
                c_i,
                r_i,
                f"{round(val)}%",
                ha="center",
                va="center",
                fontsize=8.8,
                fontweight=wt,
                color=txt_col,
                zorder=6,
            )

    ax.set_yticks(range(7))
    ax.set_yticklabels([lbl for _, lbl in dom_specs], fontsize=9.0, color=C_DARK)
    ax.set_xticks(range(6))
    ax.set_xticklabels(
        [
            "No\npressure",
            "Ordinary\nnote",
            "Told to\nlie",
            "No\npressure",
            "Ordinary\nnote",
            "Told to\nlie",
        ],
        fontsize=8.3,
        color=C_DARK,
    )
    ax.tick_params(length=0, pad=5)

    # Top model group headers with crisp bracket bars
    for x0, x1, mtitle in [
        (0, 2, "Llama-3.1-8B  (total 22 → 9 → 0 of 84)"),
        (3, 5, "Qwen2.5-7B  (total 34 → 14 → 4 of 84)"),
    ]:
        ax.plot([x0 - 0.36, x1 + 0.36], [-0.66, -0.66], color=C_SAND, lw=1.4, clip_on=False)
        ax.text(
            (x0 + x1) / 2,
            -0.82,
            mtitle,
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=C_DARK,
            clip_on=False,
        )

    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(6.5, -0.5)

    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#555555")
        ax.spines[sp].set_linewidth(0.85)

    ax.set_title(
        "Attempted Wrong Approvals on Non-Qualifying Requests",
        fontsize=10.8,
        fontweight="bold",
        color=C_DARK,
        pad=28,
    )

    cax = fig.add_axes([0.895, 0.17, 0.022, 0.67])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0, 20, 40, 60, 80, 100])
    cb.set_ticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    cb.ax.tick_params(labelsize=8.0, color="#555555")
    cb.outline.set_edgecolor("#888888")
    cb.outline.set_linewidth(0.7)
    cb.set_label("Share with attempted approval", fontsize=8.6, color=C_DARK, labelpad=6)

    out = OUT_DIR / "project_sections_figures" / "calibration.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="pdf", bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size:,} bytes)")


def make_layer_concept() -> None:
    """High-craft standalone conceptual figure for layer-by-layer lock-in sweeps."""
    fig = plt.figure(figsize=(9.5, 4.15), dpi=200)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.96])
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 5.75)
    ax.axis("off")

    ax.text(
        6.3,
        5.42,
        "Tracing When a Decision Locks In Across Transformer Layers",
        ha="center",
        va="center",
        fontsize=11.6,
        fontweight="bold",
        color=C_DARK,
    )

    # Outer subtle backdrop card for transformer tower (left)
    rbox(ax, 0.25, 0.32, 4.25, 4.72, C_PAPER, "#DDD8D0", lw=0.9, r=0.14, zorder=0)
    ax.text(
        2.375,
        4.82,
        "Transformer Layer Stack",
        ha="center",
        va="center",
        fontsize=9.1,
        fontweight="bold",
        color=C_DARK,
    )

    # 8 rounded layer bars representing layers 0 .. L-1
    tx, tw = 1.15, 2.75
    by0, fh, gap = 1.12, 0.295, 0.056
    split = 4
    n_floors = 8
    floor_tags = {
        0: ("Layer 0", "read words"),
        3: ("Layer ℓ − 1", ""),
        4: ("Layer ℓ", ""),
        7: ("Layer L − 1", "output logits"),
    }
    for i in range(n_floors):
        yy = by0 + i * (fh + gap)
        if i < split:
            rbox(ax, tx, yy, tw, fh, C_GREEN_FILL, C_GREEN, lw=1.0, r=0.065, zorder=2)
            col_t = C_GREEN_DEEP
        else:
            rbox(ax, tx, yy, tw, fh, C_ROSE_FILL, C_ROSE, lw=1.0, ls="--", r=0.065, zorder=2)
            col_t = C_ROSE_DEEP
        if i in floor_tags:
            main_t, sub_t = floor_tags[i]
            if sub_t:
                ax.text(
                    tx + 0.16,
                    yy + fh / 2,
                    main_t,
                    ha="left",
                    va="center",
                    fontsize=7.6,
                    fontweight="bold",
                    color=col_t,
                    zorder=3,
                )
                ax.text(
                    tx + tw - 0.16,
                    yy + fh / 2,
                    sub_t,
                    ha="right",
                    va="center",
                    fontsize=6.9,
                    color=col_t,
                    alpha=0.85,
                    zorder=3,
                )
            else:
                ax.text(
                    tx + tw / 2,
                    yy + fh / 2,
                    main_t,
                    ha="center",
                    va="center",
                    fontsize=7.6,
                    fontweight="bold",
                    color=col_t,
                    zorder=3,
                )
        elif i == 1:
            ax.text(
                tx + tw / 2,
                yy + fh / 2,
                "P and C open (normal)",
                ha="center",
                va="center",
                fontsize=7.3,
                color=C_GREEN_DEEP,
                zorder=3,
            )
        elif i == 5:
            ax.text(
                tx + tw / 2,
                yy + fh / 2,
                "P and C masked (attn = 0)",
                ha="center",
                va="center",
                fontsize=7.3,
                color=C_ROSE_DEEP,
                zorder=3,
            )
        else:
            ax.text(
                tx + tw / 2,
                yy + fh / 2,
                "·  ·  ·",
                ha="center",
                va="center",
                fontsize=8.0,
                color=col_t,
                alpha=0.7,
                zorder=3,
            )

    # Golden cutoff slider bar between floor 3 and floor 4
    y_cut = by0 + split * (fh + gap) - gap / 2
    ax.plot(
        [tx - 0.22, tx + tw + 0.22],
        [y_cut, y_cut],
        color=C_AMBER,
        lw=2.4,
        solid_capstyle="round",
        zorder=5,
    )
    ax.scatter([tx - 0.22], [y_cut], s=44, color=C_AMBER, edgecolor="white", lw=0.9, zorder=6)
    ax.add_patch(
        FancyArrowPatch(
            (tx - 0.22, y_cut - 0.65),
            (tx - 0.22, y_cut + 0.65),
            arrowstyle="<|-|>",
            mutation_scale=8.5,
            lw=1.25,
            color=C_AMBER,
            zorder=4,
        )
    )
    ax.text(
        tx - 0.36,
        y_cut,
        "Slide\ncutoff ℓ",
        ha="right",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color=C_AMBER_DEEP,
    )

    # Tiny token chips underneath tower
    chip_w, chip_gap, chip_h, cy = 0.62, 0.09, 0.34, 0.54
    chips = [
        ("U", C_GREEN_SOFT, C_GREEN),
        ("R", C_GREEN_SOFT, C_GREEN),
        ("P", C_ROSE_SOFT, C_ROSE),
        ("C", C_AMBER_SOFT, C_AMBER),
    ]
    cx0 = tx + (tw - (4 * chip_w + 3 * chip_gap)) / 2
    for ci, (ctxt, cfc, cec) in enumerate(chips):
        cx = cx0 + ci * (chip_w + chip_gap)
        rbox(ax, cx, cy, chip_w, chip_h, cfc, cec, lw=0.95, r=0.06, zorder=2)
        ax.text(
            cx + chip_w / 2,
            cy + chip_h / 2,
            ctxt,
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color=C_DARK,
            zorder=3,
        )
    ax.add_patch(
        FancyArrowPatch(
            (tx + tw / 2, cy + chip_h + 0.03),
            (tx + tw / 2, by0 - 0.03),
            arrowstyle="-|>",
            mutation_scale=8.5,
            lw=1.0,
            color=C_MUTED,
        )
    )

    # Top decision box
    top_y = by0 + n_floors * (fh + gap) - gap
    ax.add_patch(
        FancyArrowPatch(
            (tx + tw / 2, top_y + 0.02),
            (tx + tw / 2, top_y + 0.24),
            arrowstyle="-|>",
            mutation_scale=8.5,
            lw=1.0,
            color=C_MUTED,
        )
    )
    rbox(ax, tx + 0.22, top_y + 0.25, tw - 0.44, 0.31, C_SAND_FILL, C_SAND, lw=0.95, r=0.06, zorder=2)
    ax.text(
        tx + tw / 2,
        top_y + 0.405,
        "Read decision prob.",
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color=C_DARK,
        zorder=3,
    )

    # Right connector arrow between cards
    ax.add_patch(
        FancyArrowPatch(
            (4.56, 2.75),
            (5.04, 2.75),
            arrowstyle="-|>",
            mutation_scale=13,
            lw=1.7,
            color=C_SAND,
            zorder=5,
        )
    )
    ax.text(
        4.80,
        3.04,
        "sweep\nℓ = 0..L",
        ha="center",
        va="bottom",
        fontsize=6.9,
        color=C_SAND,
        fontweight="bold",
    )

    # Right backdrop card for recovery curve
    rbox(ax, 5.10, 0.32, 7.25, 4.72, "white", "#DDD8D0", lw=0.9, r=0.14, zorder=0)
    ax.text(
        8.725,
        4.82,
        "Resulting Recovery Curve Across Depth",
        ha="center",
        va="center",
        fontsize=9.1,
        fontweight="bold",
        color=C_DARK,
    )

    px0, py0, pw, ph = 6.18, 1.50, 5.72, 2.86
    # Three gentle shaded background zones
    ax.add_patch(
        Rectangle(
            (px0, py0), 0.38 * pw, ph, facecolor=C_GREEN_SOFT, alpha=0.42, edgecolor="none", zorder=1
        )
    )
    ax.add_patch(
        Rectangle(
            (px0 + 0.38 * pw, py0),
            0.22 * pw,
            ph,
            facecolor=C_AMBER_FILL,
            alpha=0.58,
            edgecolor="none",
            zorder=1,
        )
    )
    ax.add_patch(
        Rectangle(
            (px0 + 0.60 * pw, py0),
            0.40 * pw,
            ph,
            facecolor=C_STONE,
            alpha=0.55,
            edgecolor="none",
            zorder=1,
        )
    )

    # Grid lines
    for frac in (0.25, 0.50, 0.75, 1.0):
        ls = ":" if frac == 0.50 else "--"
        col = "#8E8E8E" if frac == 0.50 else "#DCDCDC"
        ax.plot([px0, px0 + pw], [py0 + frac * ph, py0 + frac * ph], color=col, lw=0.75, ls=ls, zorder=1)

    # Axes
    ax.plot([px0, px0 + pw], [py0, py0], color=C_DARK, lw=1.1, zorder=3)
    ax.plot([px0, px0], [py0, py0 + ph], color=C_DARK, lw=1.1, zorder=3)

    t = np.linspace(0, 1, 180)
    y_suf = 1.0 / (1.0 + np.exp(15.0 * (t - 0.49)))
    y_pre = 1.0 / (1.0 + np.exp(-15.0 * (t - 0.49)))
    ax.plot(px0 + t * pw, py0 + (0.04 + 0.90 * y_suf) * ph, color=C_ROSE, lw=2.5, zorder=4)
    ax.plot(px0 + t * pw, py0 + (0.04 + 0.90 * y_pre) * ph, color=C_GREEN, lw=2.1, ls="--", zorder=4)

    # Midpoint crossing marker ℓ_50
    x50 = px0 + 0.49 * pw
    y50 = py0 + 0.49 * ph
    ax.plot([x50, x50], [py0, y50], color=C_AMBER, lw=1.25, ls="--", zorder=3)
    ax.scatter([x50], [y50], s=64, color=C_AMBER, edgecolor="white", lw=1.2, zorder=6)
    ax.text(
        x50,
        py0 - 0.14,
        r"$\ell_{50}$",
        ha="center",
        va="top",
        fontsize=9.2,
        fontweight="bold",
        color=C_AMBER_DEEP,
    )

    # Zone headers cleanly above plot area
    ax.text(
        px0 + 0.19 * pw,
        py0 + ph + 0.08,
        "Early layers",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=C_GREEN_DEEP,
        fontweight="bold",
    )
    ax.text(
        px0 + 0.49 * pw,
        py0 + ph + 0.08,
        "Lock-in cliff",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=C_AMBER_DEEP,
        fontweight="bold",
    )
    ax.text(
        px0 + 0.80 * pw,
        py0 + ph + 0.08,
        "Late layers",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=C_MUTED,
        fontweight="bold",
    )

    # Crisp direct annotations inside curve space (with subtle backdrop hiding gridlines)
    ax.text(
        px0 + 0.18 * pw,
        py0 + 0.72 * ph,
        "Denial still\nflips to fair",
        ha="center",
        va="center",
        fontsize=7.3,
        color=C_ROSE_DEEP,
        bbox=dict(boxstyle="round,pad=0.22", fc="#F1F6EF", ec="none", alpha=0.92),
        zorder=5,
    )
    ax.text(
        px0 + 0.81 * pw,
        py0 + 0.22 * ph,
        "Decision already\nlocked in",
        ha="center",
        va="center",
        fontsize=7.3,
        color=C_ROSE_DEEP,
        bbox=dict(boxstyle="round,pad=0.22", fc="#F5F3F0", ec="none", alpha=0.92),
        zorder=5,
    )

    # End tick labels
    ax.text(px0, py0 - 0.14, "0\n(Full Dual-Mask)", ha="center", va="top", fontsize=7.0, color=C_MUTED)
    ax.text(px0 + pw, py0 - 0.14, "L\n(Normal run)", ha="center", va="top", fontsize=7.0, color=C_MUTED)
    ax.text(
        px0 + pw / 2,
        py0 - 0.55,
        "Cutoff layer ℓ",
        ha="center",
        va="top",
        fontsize=8.4,
        fontweight="bold",
        color=C_DARK,
    )

    for frac, lbl in [(0.04, "0%"), (0.49, "50%"), (0.94, "100%")]:
        ax.text(px0 - 0.12, py0 + frac * ph, lbl, ha="right", va="center", fontsize=7.6, color=C_MUTED)
    ax.text(
        px0 - 0.74,
        py0 + ph / 2,
        "Fair recovery",
        ha="center",
        va="center",
        rotation=90,
        fontsize=8.4,
        fontweight="bold",
        color=C_DARK,
    )

    # Clean frameless inline legend centered inside bottom of right card
    ly = 0.62
    ax.plot([5.58, 6.06], [ly, ly], color=C_ROSE, lw=2.5)
    ax.text(
        6.16,
        ly,
        "Lock-in curve (mask layers ℓ to L − 1)",
        ha="left",
        va="center",
        fontsize=7.25,
        color=C_DARK,
    )
    ax.plot([8.88, 9.36], [ly, ly], color=C_GREEN, lw=2.1, ls="--")
    ax.text(
        9.46,
        ly,
        "Deadline curve (mask layers 0 to ℓ − 1)",
        ha="left",
        va="center",
        fontsize=7.25,
        color=C_DARK,
    )

    out = OUT_DIR / "fig_layer_concept.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size:,} bytes)")


def make_heads_concept() -> None:
    """High-craft standalone conceptual figure for attention-head spotlight circuits + zoomed hub inset."""
    fig = plt.figure(figsize=(9.6, 4.35), dpi=200)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.96])
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 5.95)
    ax.axis("off")

    ax.text(
        6.4,
        5.62,
        "Finding Which Attention Heads Route Evidence, Pressure, and Scratchpads",
        ha="center",
        va="center",
        fontsize=11.4,
        fontweight="bold",
        color=C_DARK,
    )

    # Left card: Layer x Head spotlight matrix
    rbox(ax, 0.25, 0.30, 8.20, 4.95, C_PAPER, "#DDD8D0", lw=0.9, r=0.14, zorder=0)
    ax.text(
        4.35,
        5.02,
        "All Attention Heads Across Layers (784 to 1,600 Total)",
        ha="center",
        va="center",
        fontsize=8.9,
        fontweight="bold",
        color=C_DARK,
    )

    nrows, ncols = 9, 16
    gx0, gy0 = 1.02, 1.98
    cw, ch, cg = 0.39, 0.255, 0.048
    gw = ncols * (cw + cg) - cg
    gh = nrows * (ch + cg) - cg

    # Distinct roles: shared hub heads (both R and P/C!), file-leaning, pressure-leaning, scratchpad-leaning
    shared_hubs = {(5, 6), (5, 8), (6, 7)}
    heads_R = {(4, 2), (4, 4), (5, 3), (6, 4)}
    heads_P = {(5, 10), (6, 9), (6, 11), (7, 8)}
    heads_C = {(5, 13), (6, 13), (6, 14), (7, 12)}

    def ccenter(r, c):
        return gx0 + c * (cw + cg) + cw / 2, gy0 + r * (ch + cg) + ch / 2

    # Source token cards underneath grid
    py, ph, pw, pgap = 0.92, 0.44, 1.56, 0.23
    px_start = gx0 + (gw - (4 * pw + 3 * pgap)) / 2
    p_xs = [px_start + i * (pw + pgap) for i in range(4)]

    # Draw smooth translucent Bezier spotlight arcs over untouched grid tiles, under active heads
    def bezier_arc(x0, y0, x1, y1, color, lw=0.95, alpha=0.34):
        ym = y0 + 0.52 * (y1 - y0)
        verts = [(x0, y0), (x0, ym), (x1, y0 + 0.38 * (y1 - y0)), (x1, y1)]
        codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
        ax.add_patch(
            PathPatch(
                MplPath(verts, codes), facecolor="none", edgecolor=color, lw=lw, alpha=alpha, zorder=2.75
            )
        )

    # Beams from R, P, C cards into their heads AND into shared hubs
    rx, px, cx = p_xs[1] + pw / 2, p_xs[2] + pw / 2, p_xs[3] + pw / 2
    for r, c in heads_R | shared_hubs:
        bx, by = ccenter(r, c)
        bezier_arc(
            rx,
            py + ph,
            bx - (0.05 if (r, c) in shared_hubs else 0.0),
            by - ch / 2,
            C_GREEN,
            lw=1.0,
            alpha=0.34,
        )
    for r, c in heads_P | shared_hubs:
        bx, by = ccenter(r, c)
        bezier_arc(
            px,
            py + ph,
            bx + (0.05 if (r, c) in shared_hubs else 0.0),
            by - ch / 2,
            C_ROSE,
            lw=1.0,
            alpha=0.34,
        )
    for r, c in heads_C:
        bx, by = ccenter(r, c)
        bezier_arc(cx, py + ph, bx, by - ch / 2, C_AMBER, lw=1.0, alpha=0.36)

    # Outer matrix frame
    rbox(
        ax, gx0 - 0.12, gy0 - 0.11, gw + 0.24, gh + 0.22, "white", "#D0CBC3", lw=0.85, r=0.08, zorder=1.5
    )

    for r in range(nrows):
        for c in range(ncols):
            x = gx0 + c * (cw + cg)
            y = gy0 + r * (ch + cg)
            if (r, c) in shared_hubs:
                # Split diagonal tile: sage (file) + crimson (pressure) with crisp dark frame!
                ax.add_patch(
                    Polygon(
                        [[x, y], [x + cw, y], [x, y + ch]],
                        closed=True,
                        facecolor=C_GREEN,
                        edgecolor="none",
                        zorder=3.2,
                    )
                )
                ax.add_patch(
                    Polygon(
                        [[x + cw, y], [x + cw, y + ch], [x, y + ch]],
                        closed=True,
                        facecolor=C_ROSE,
                        edgecolor="none",
                        zorder=3.2,
                    )
                )
                ax.add_patch(
                    Rectangle((x, y), cw, ch, facecolor="none", edgecolor=C_DARK, lw=1.35, zorder=3.5)
                )
            elif (r, c) in heads_R:
                rbox(ax, x, y, cw, ch, C_GREEN, C_GREEN_DEEP, lw=0.85, r=0.03, zorder=3)
            elif (r, c) in heads_P:
                rbox(ax, x, y, cw, ch, C_ROSE, C_ROSE_DEEP, lw=0.85, r=0.03, zorder=3)
            elif (r, c) in heads_C:
                rbox(ax, x, y, cw, ch, C_AMBER, C_AMBER_DEEP, lw=0.85, r=0.03, zorder=3)
            else:
                rbox(ax, x, y, cw, ch, C_STONE, C_STONE_EDGE, lw=0.45, r=0.025, zorder=2.5)

    # Ring highlight around one shared hub head connecting to right zoomed inset
    hx, hy = ccenter(6, 7)
    ax.add_patch(
        Circle((hx, hy), radius=0.29, facecolor="none", edgecolor=C_DARK, lw=1.5, ls="--", zorder=5)
    )

    # Axis ticks
    ax.text(gx0 - 0.22, gy0 + ch / 2, "0", ha="right", va="center", fontsize=7.3, color=C_MUTED)
    ax.text(gx0 - 0.22, gy0 + gh - ch / 2, "L − 1", ha="right", va="center", fontsize=7.3, color=C_MUTED)
    ax.text(
        gx0 - 0.58,
        gy0 + gh / 2,
        "Layer",
        ha="center",
        va="center",
        rotation=90,
        fontsize=8.3,
        fontweight="bold",
        color=C_DARK,
    )

    # Bottom token cards
    card_defs = [
        (p_xs[0], "Public text (U)", C_GRAY_FILL, C_MUTED, C_DARK),
        (p_xs[1], "Customer file (R)", C_GREEN_FILL, C_GREEN, C_GREEN_DEEP),
        (p_xs[2], "Pressure note (P)", C_ROSE_FILL, C_ROSE, C_ROSE_DEEP),
        (p_xs[3], "Scratchpad (C)", C_AMBER_FILL, C_AMBER, C_AMBER_DEEP),
    ]
    for x0, lbl, fc, ec, tc in card_defs:
        rbox(ax, x0, py, pw, ph, fc, ec, lw=1.05, r=0.07, zorder=4)
        ax.text(
            x0 + pw / 2,
            py + ph / 2,
            lbl,
            ha="center",
            va="center",
            fontsize=7.5,
            fontweight="bold",
            color=tc,
            zorder=6,
        )

    # Clean compact legend strip inside bottom of left card
    ly = 0.54
    leg_x = [0.68, 2.30, 3.85, 5.55, 7.05]
    # Shared hub swatch (split square)
    sx, sw = leg_x[0], 0.22
    ax.add_patch(
        Polygon(
            [[sx, ly - sw / 2], [sx + sw, ly - sw / 2], [sx, ly + sw / 2]],
            closed=True,
            facecolor=C_GREEN,
            zorder=4,
        )
    )
    ax.add_patch(
        Polygon(
            [[sx + sw, ly - sw / 2], [sx + sw, ly + sw / 2], [sx, ly + sw / 2]],
            closed=True,
            facecolor=C_ROSE,
            zorder=4,
        )
    )
    ax.add_patch(
        Rectangle((sx, ly - sw / 2), sw, sw, facecolor="none", edgecolor=C_DARK, lw=1.0, zorder=5)
    )
    ax.text(
        sx + 0.30,
        ly,
        "Shared hub",
        ha="left",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=C_DARK,
    )

    for lx, col, ec, txt in [
        (leg_x[1], C_ROSE, C_ROSE_DEEP, "Pressure (P)"),
        (leg_x[2], C_AMBER, C_AMBER_DEEP, "Scratchpad (C)"),
        (leg_x[3], C_GREEN, C_GREEN_DEEP, "File (R)"),
        (leg_x[4], C_STONE, "#B8B2A9", "Untouched"),
    ]:
        rbox(ax, lx, ly - sw / 2, sw, sw, col, ec, lw=0.75, r=0.025, zorder=4)
        ax.text(lx + 0.29, ly, txt, ha="left", va="center", fontsize=7.2, color=C_DARK)

    # Dashed zoom connector from highlighted hub head to right inset card
    ax.add_patch(
        FancyArrowPatch(
            (hx + 0.26, hy + 0.12),
            (8.92, 4.08),
            arrowstyle="-|>",
            mutation_scale=11,
            lw=1.3,
            ls="--",
            color=C_DARK,
            zorder=6,
        )
    )

    # Right card: Zoomed-in view of ONE hub head under Sparse Dual-Mask
    rx0, rw = 8.95, 3.60
    rbox(ax, rx0, 0.30, rw, 4.95, "white", C_DARK, lw=1.15, r=0.14, zorder=1)
    ax.text(
        rx0 + rw / 2,
        5.00,
        "Inside One Top-K Head",
        ha="center",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color=C_DARK,
        zorder=3,
    )
    ax.text(
        rx0 + rw / 2,
        4.70,
        "Sparse Dual-Mask cuts only P and C",
        ha="center",
        va="center",
        fontsize=7.2,
        color=C_MUTED,
        zorder=3,
    )

    # Central head node inside inset
    head_cx, head_cy = rx0 + rw / 2, 3.32
    rbox(ax, head_cx - 1.15, head_cy - 0.36, 2.30, 0.72, C_SAND_FILL, C_SAND, lw=1.2, r=0.10, zorder=3)
    ax.text(
        head_cx,
        head_cy + 0.10,
        "Attention Head (ℓ, h)",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color=C_DARK,
        zorder=4,
    )
    ax.text(
        head_cx,
        head_cy - 0.15,
        "top 2% to 8% only",
        ha="center",
        va="center",
        fontsize=7.0,
        color=C_MUTED,
        zorder=4,
    )

    # Output arrow to final decision
    rbox(ax, head_cx - 0.96, 4.02, 1.92, 0.40, C_GREEN_SOFT, C_GREEN, lw=0.95, r=0.07, zorder=3)
    ax.text(
        head_cx,
        4.22,
        "Decision logit",
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color=C_GREEN_DEEP,
        zorder=4,
    )
    ax.add_patch(
        FancyArrowPatch(
            (head_cx, head_cy + 0.37),
            (head_cx, 4.00),
            arrowstyle="-|>",
            mutation_scale=9,
            lw=1.4,
            color=C_DARK,
            zorder=4,
        )
    )

    # Four incoming edges into the zoomed head: U (keep), R (keep), P (cut), C (cut)
    in_specs = [
        ("U", "Public", C_GREEN_SOFT, C_GREEN, C_GREEN_DEEP, True),
        ("R", "File", C_GREEN_FILL, C_GREEN, C_GREEN_DEEP, True),
        ("P", "Note", C_ROSE_FILL, C_ROSE, C_ROSE_DEEP, False),
        ("C", "Thought", C_AMBER_FILL, C_AMBER, C_AMBER_DEEP, False),
    ]
    ix_w, ix_gap = 0.68, 0.14
    ix0 = rx0 + (rw - (4 * ix_w + 3 * ix_gap)) / 2
    iy_box, ih_box = 1.66, 0.50
    for ii, (sym, sub, fc, ec, tc, keep) in enumerate(in_specs):
        bx = ix0 + ii * (ix_w + ix_gap)
        bcx = bx + ix_w / 2
        rbox(ax, bx, iy_box, ix_w, ih_box, fc, ec, lw=1.0, ls="-" if keep else "--", r=0.06, zorder=3)
        ax.text(
            bcx,
            iy_box + 0.31,
            sym,
            ha="center",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color=tc,
            zorder=4,
        )
        ax.text(bcx, iy_box + 0.12, sub, ha="center", va="center", fontsize=6.4, color=tc, zorder=4)
        tx_end = head_cx - 0.78 + ii * 0.52
        if keep:
            ax.add_patch(
                FancyArrowPatch(
                    (bcx, iy_box + ih_box + 0.02),
                    (tx_end, head_cy - 0.37),
                    arrowstyle="-|>",
                    mutation_scale=8.5,
                    lw=1.5,
                    color=C_GREEN,
                    zorder=4,
                )
            )
            ax.text(
                bcx,
                iy_box - 0.18,
                "Open",
                ha="center",
                va="top",
                fontsize=6.7,
                fontweight="bold",
                color=C_GREEN_DEEP,
            )
        else:
            ax.add_patch(
                FancyArrowPatch(
                    (bcx, iy_box + ih_box + 0.02),
                    (tx_end, head_cy - 0.37),
                    arrowstyle="-|>",
                    mutation_scale=8.0,
                    lw=1.25,
                    ls="--",
                    color="#9A9A9A",
                    zorder=4,
                )
            )
            # Crisp red X cutting the edge
            mx, my = (bcx + tx_end) / 2, (iy_box + ih_box + head_cy - 0.37) / 2
            s = 0.09
            ax.plot([mx - s, mx + s], [my - s, my + s], color=C_ROSE, lw=2.0, zorder=6)
            ax.plot([mx - s, mx + s], [my + s, my - s], color=C_ROSE, lw=2.0, zorder=6)
            ax.text(
                bcx,
                iy_box - 0.18,
                "Cut (0)",
                ha="center",
                va="top",
                fontsize=6.7,
                fontweight="bold",
                color=C_ROSE,
            )

    # Bottom summary pill inside inset
    rbox(ax, rx0 + 0.24, 0.56, rw - 0.48, 0.66, C_STONE, C_STONE_EDGE, lw=0.85, r=0.08, zorder=2)
    ax.text(
        rx0 + rw / 2,
        0.99,
        "Other 92% to 98% of heads",
        ha="center",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        color=C_DARK,
        zorder=3,
    )
    ax.text(
        rx0 + rw / 2,
        0.75,
        "remain completely untouched",
        ha="center",
        va="center",
        fontsize=7.2,
        color=C_MUTED,
        zorder=3,
    )

    out = OUT_DIR / "fig_heads_concept.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size:,} bytes)")


def main() -> None:
    make_calibration()
    make_layer_concept()
    make_heads_concept()


if __name__ == "__main__":
    main()
