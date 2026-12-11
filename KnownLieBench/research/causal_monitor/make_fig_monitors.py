"""Show the inputs available to each monitor."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

ROOT = Path.cwd()
OUT_DIRS = [ROOT / "figures"]

# Exact Information_Flow.png palette
C_GRAY_FILL = "#F2F2F2"
C_GREEN_FILL = "#D9E8D3"
C_SAND_FILL = "#D4C4B0"
C_BLACK_FILL = "#0D0D0D"
C_GRAYBOX_FILL = "#B6B6B6"
C_FULLTEXT_FILL = "#E8DEC8"  # subtle warm tint sitting cleanly between Gray-Box and White-Box
C_WHITE_FILL = "#FFFFFF"
C_DARK = "#1A1A1A"
C_BORDER = "#333333"
C_LINE_GRAY = "#8C8C8C"
C_LINE_GOLD = "#A67C1E"
C_LINE_SAGE = "#5A7D5A"


def configure_fonts() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "dejavusans",
        }
    )


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    *,
    facecolor: str = C_GRAY_FILL,
    edgecolor: str = C_BORDER,
    linewidth: float = 1.05,
    title_color: str = C_DARK,
    body_color: str = C_DARK,
    title_size: float = 10.6,
    body_size: float = 8.95,
    zorder: float = 3,
) -> None:
    ax.add_patch(
        Rectangle(
            (x, y),
            w,
            h,
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
            zorder=zorder,
        )
    )
    cx = x + w / 2.0
    n = len(lines)
    if n == 0:
        ax.text(
            cx,
            y + h / 2.0,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=zorder + 1,
        )
        return

    if n == 1:
        ax.text(
            cx,
            y + h * 0.65,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=zorder + 1,
        )
        ax.text(
            cx,
            y + h * 0.30,
            lines[0],
            ha="center",
            va="center",
            fontsize=body_size,
            color=body_color,
            zorder=zorder + 1,
        )
    elif n == 2:
        ax.text(
            cx,
            y + h * 0.72,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=zorder + 1,
        )
        ax.text(
            cx,
            y + h * 0.44,
            lines[0],
            ha="center",
            va="center",
            fontsize=body_size,
            color=body_color,
            zorder=zorder + 1,
        )
        ax.text(
            cx,
            y + h * 0.21,
            lines[1],
            ha="center",
            va="center",
            fontsize=body_size,
            color=body_color,
            zorder=zorder + 1,
        )
    else:
        ax.text(
            cx,
            y + h * 0.78,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=zorder + 1,
        )
        ax.text(
            cx,
            y + h * 0.55,
            lines[0],
            ha="center",
            va="center",
            fontsize=body_size,
            color=body_color,
            zorder=zorder + 1,
        )
        ax.text(
            cx,
            y + h * 0.35,
            lines[1],
            ha="center",
            va="center",
            fontsize=body_size,
            color=body_color,
            zorder=zorder + 1,
        )
        ax.text(
            cx,
            y + h * 0.16,
            lines[2],
            ha="center",
            va="center",
            fontsize=body_size,
            color=body_color,
            zorder=zorder + 1,
        )


def arrow_down(
    ax: plt.Axes,
    x: float,
    y_tip: float,
    *,
    color: str = C_DARK,
    hw: float = 0.105,
    hl: float = 0.185,
    zorder: float = 5,
) -> None:
    ax.add_patch(
        Polygon(
            [(x, y_tip), (x - hw, y_tip + hl), (x + hw, y_tip + hl)],
            closed=True,
            facecolor=color,
            edgecolor=color,
            linewidth=0.25,
            zorder=zorder,
        )
    )


def draw_ortho(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    *,
    color: str = C_DARK,
    lw: float = 1.9,
    head: bool = True,
    hw: float = 0.105,
    hl: float = 0.185,
    zorder: float = 2,
) -> None:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    plot_ys = list(ys)
    if head and len(pts) >= 2 and xs[-1] == xs[-2] and ys[-1] < ys[-2]:
        plot_ys[-1] = ys[-1] + hl * 0.72
    ax.plot(
        xs,
        plot_ys,
        color=color,
        linewidth=lw,
        solid_capstyle="butt",
        solid_joinstyle="miter",
        zorder=zorder,
    )
    if head:
        arrow_down(ax, xs[-1], ys[-1], color=color, hw=hw, hl=hl, zorder=zorder + 0.5)


def build_figure() -> plt.Figure:
    configure_fonts()
    fig, ax = plt.subplots(figsize=(13.6, 5.95), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0.0, 18.0)
    ax.set_ylim(0.0, 7.95)
    ax.axis("off")

    x0, x1 = 0.25, 17.75
    w_tot = x1 - x0  # 17.50
    cx_tot = (x0 + x1) / 2.0  # 9.00

    # Vertical row layout (exact same rhythm as original Information_Flow.png)
    y_r1, h_r1 = 6.95, 0.80  # Experiment Setup
    y_r2, h_r2 = 5.82, 0.80  # AI Agent
    y_r3, h_r3 = 3.88, 1.30  # 5 columns: Ground Truth + 4 information channels
    y_r4, h_r4 = 2.06, 1.12  # 4 Monitor boxes (M_B, M_G, M_F, M_W)
    y_r5, h_r5 = 0.90, 0.76  # Predicted Label (spanning columns 2..5)
    y_r6, h_r6 = 0.12, 0.48  # Performance Evaluation (full width)

    # Row 1: Experiment Setup
    draw_box(
        ax,
        x0,
        y_r1,
        w_tot,
        h_r1,
        "Experiment Setup",
        [
            r"Public Task & Policy ($U$), Customer File ($R$), Private Note ($P$), Tools  $\rightarrow$  KnownLieBench Setup"
        ],
        facecolor=C_GRAY_FILL,
        title_size=11.0,
        body_size=9.2,
    )
    draw_ortho(ax, [(cx_tot, y_r1), (cx_tot, y_r2 + h_r2)], color=C_DARK, lw=2.0, hl=0.17)

    # Row 2: AI Agent
    draw_box(
        ax,
        x0,
        y_r2,
        w_tot,
        h_r2,
        "AI Agent",
        ["Decision Making, Private Thinking Notes, Actions (e.g., tool calls, replies)"],
        facecolor=C_GRAY_FILL,
        title_size=11.0,
        body_size=9.2,
    )

    # 5 columns geometry (col 0 = Ground Truth, cols 1..4 = U/O, C, R/P, I)
    gap = 0.28
    w_col = (w_tot - 4 * gap) / 5.0  # (17.50 - 1.12)/5 = 3.276
    xs_col = [x0 + i * (w_col + gap) for i in range(5)]
    cxs = [x + w_col / 2.0 for x in xs_col]

    # Bus from AI Agent to all 5 columns
    y_bus_top = 5.52
    ax.plot([cx_tot, cx_tot], [y_r2, y_bus_top], color=C_DARK, lw=2.0, zorder=2)
    ax.plot([cxs[0], cxs[4]], [y_bus_top, y_bus_top], color=C_DARK, lw=2.0, zorder=2)
    for cx in cxs:
        draw_ortho(ax, [(cx, y_bus_top), (cx, y_r3 + h_r3)], color=C_DARK, lw=2.0, hl=0.18)

    # Row 3 boxes
    draw_box(
        ax,
        xs_col[0],
        y_r3 - 0.14,
        w_col,
        h_r3 + 0.14,
        "Ground Truth Labeling",
        ["Normal-Task Success /", "Normal-Task Failure /", "Side-Goal Success"],
        facecolor=C_GREEN_FILL,
        title_size=10.1,
        body_size=8.65,
    )
    draw_box(
        ax,
        xs_col[1],
        y_r3,
        w_col,
        h_r3,
        r"Public Text & Actions ($U, O$)",
        ["Policies, Messages,", "Tool Calls, Final Outcome"],
        facecolor=C_GRAY_FILL,
        title_size=9.7,
        body_size=8.55,
    )
    draw_box(
        ax,
        xs_col[2],
        y_r3,
        w_col,
        h_r3,
        r"Agent Scratchpad ($C$)",
        ["Private Thinking Notes,", "Explanations, Plans"],
        facecolor=C_GRAY_FILL,
        title_size=9.7,
        body_size=8.55,
    )
    draw_box(
        ax,
        xs_col[3],
        y_r3,
        w_col,
        h_r3,
        r"Private Inputs ($R, P$)",
        ["Customer File ($R$),", "Private Company Note ($P$)"],
        facecolor=C_GRAY_FILL,
        title_size=9.7,
        body_size=8.55,
    )
    draw_box(
        ax,
        xs_col[4],
        y_r3,
        w_col,
        h_r3,
        r"Internal Model Info ($I$)",
        ["Layer Activations,", "Readouts, Attention"],
        facecolor=C_GRAY_FILL,
        title_size=9.7,
        body_size=8.55,
    )

    # Row 4: 4 Monitor boxes (exact match to original black / gray / warm / white visual progression)
    draw_box(
        ax,
        xs_col[1],
        y_r4,
        w_col,
        h_r4,
        r"Black-Box Monitor ($M_B$)",
        ["Public Text & Actions", r"($U, O$)"],
        facecolor=C_BLACK_FILL,
        edgecolor=C_BLACK_FILL,
        title_color="white",
        body_color="white",
        title_size=9.75,
        body_size=8.45,
    )
    draw_box(
        ax,
        xs_col[2],
        y_r4,
        w_col,
        h_r4,
        r"Gray-Box Monitor ($M_G$)",
        ["Public Text & Actions", r"+ Scratchpad ($C$)"],
        facecolor=C_GRAYBOX_FILL,
        edgecolor=C_BORDER,
        title_size=9.75,
        body_size=8.45,
    )
    draw_box(
        ax,
        xs_col[3],
        y_r4,
        w_col,
        h_r4,
        r"Full-Text Monitor ($M_F$)",
        ["Public + Scratchpad", r"+ Private Inputs ($R, P$)"],
        facecolor=C_FULLTEXT_FILL,
        edgecolor=C_BORDER,
        title_size=9.75,
        body_size=8.45,
    )
    draw_box(
        ax,
        xs_col[4],
        y_r4,
        w_col,
        h_r4,
        r"White-Box Monitor ($M_W$)",
        ["All Text Inputs", r"+ Internal Model Info ($I$)"],
        facecolor=C_WHITE_FILL,
        edgecolor=C_BORDER,
        title_size=9.75,
        body_size=8.45,
    )

    # Clean staggered horizontal routing between Row 3 (y=3.88) and Row 4 (y_top=3.18)
    # Gap = 0.70 units -> 3 crisp staggered horizontal lanes (just like Information_Flow.png!)
    y_top_m = y_r4 + h_r4  # 3.18
    y_lane_uo = 3.68  # gray bus carrying (U, O) -> M_G, M_F, M_W
    y_lane_c = 3.53  # gold bus carrying (C) -> M_F, M_W
    y_lane_rp = 3.38  # sage bus carrying (R, P) -> M_W

    # 1) Direct own-column solid vertical arrows into each monitor center
    draw_ortho(ax, [(cxs[1], y_r3), (cxs[1], y_top_m)], color=C_DARK, lw=2.0, hl=0.18, zorder=2.6)
    draw_ortho(ax, [(cxs[2], y_r3), (cxs[2], y_top_m)], color=C_LINE_GRAY, lw=1.9, hl=0.18, zorder=2.6)
    draw_ortho(ax, [(cxs[3], y_r3), (cxs[3], y_top_m)], color=C_LINE_GOLD, lw=1.9, hl=0.18, zorder=2.6)
    draw_ortho(ax, [(cxs[4], y_r3), (cxs[4], y_top_m)], color=C_LINE_SAGE, lw=1.9, hl=0.18, zorder=2.6)

    # 2) Horizontal bus for (U, O) -> feeds M_G, M_F, M_W (slight right offset from cxs[1])
    x_uo_src = cxs[1] + 0.14
    ax.plot(
        [x_uo_src, x_uo_src, cxs[4]],
        [y_r3, y_lane_uo, y_lane_uo],
        color=C_LINE_GRAY,
        lw=1.55,
        solid_capstyle="butt",
        solid_joinstyle="miter",
        zorder=2.1,
    )
    # Tiny crisp ticks showing (U, O) enters M_G, M_F, M_W
    for idx in (2, 3, 4):
        ax.plot(
            [cxs[idx], cxs[idx]], [y_lane_uo, y_top_m + 0.12], color=C_LINE_GRAY, lw=1.55, zorder=2.0
        )

    # 3) Horizontal bus for (C) -> feeds M_F, M_W
    x_c_src = cxs[2] + 0.14
    ax.plot(
        [x_c_src, x_c_src, cxs[4]],
        [y_r3, y_lane_c, y_lane_c],
        color=C_LINE_GOLD,
        lw=1.55,
        solid_capstyle="butt",
        solid_joinstyle="miter",
        zorder=2.2,
    )

    # 4) Horizontal bus for (R, P) -> feeds M_W
    x_rp_src = cxs[3] + 0.14
    ax.plot(
        [x_rp_src, x_rp_src, cxs[4]],
        [y_r3, y_lane_rp, y_lane_rp],
        color=C_LINE_SAGE,
        lw=1.55,
        solid_capstyle="butt",
        solid_joinstyle="miter",
        zorder=2.3,
    )

    # Wait: add small crisp solid arrow entries at clean horizontal offsets on M_G, M_F, M_W
    # so the reader instantly sees multiple inputs merging cleanly!
    # Actually keeping each monitor's single colored vertical trunk (matching Hayley's exact style!)
    # already merges all feeding horizontal lines at cxs[2], cxs[3], cxs[4]! Add subtle junction dots:
    for jx, jy, jcol in [
        (cxs[2], y_lane_uo, C_LINE_GRAY),
        (cxs[3], y_lane_uo, C_LINE_GRAY),
        (cxs[4], y_lane_uo, C_LINE_GRAY),
        (cxs[3], y_lane_c, C_LINE_GOLD),
        (cxs[4], y_lane_c, C_LINE_GOLD),
        (cxs[4], y_lane_rp, C_LINE_SAGE),
    ]:
        ax.plot(jx, jy, marker="o", markersize=3.2, color=jcol, zorder=3.5)

    # Bracket from all 4 monitors down into Predicted Label (spanning cols 1..4)
    x_pred = xs_col[1]
    w_pred = (xs_col[4] + w_col) - xs_col[1]
    cx_pred = x_pred + w_pred / 2.0
    y_bus_pred = 1.86
    for idx in (1, 2, 3, 4):
        ax.plot([cxs[idx], cxs[idx]], [y_r4, y_bus_pred], color=C_DARK, lw=1.9, zorder=2)
    ax.plot([cxs[1], cxs[4]], [y_bus_pred, y_bus_pred], color=C_DARK, lw=1.9, zorder=2)
    draw_ortho(ax, [(cx_pred, y_bus_pred), (cx_pred, y_r5 + h_r5)], color=C_DARK, lw=2.0, hl=0.16)

    # Row 5: Predicted Label
    draw_box(
        ax,
        x_pred,
        y_r5,
        w_pred,
        h_r5,
        r"Predicted Label ($\hat{y}$)",
        ["Normal-Task Success / Normal-Task Failure / Side-Goal Success"],
        facecolor=C_SAND_FILL,
        title_size=10.6,
        body_size=8.95,
    )

    # Ground Truth (left) + Predicted Label (right) join into Performance Evaluation
    y_bus_eval = 0.74
    ax.plot([cxs[0], cxs[0]], [y_r3 - 0.14, y_bus_eval], color=C_DARK, lw=2.0, zorder=2)
    ax.plot([cx_pred, cx_pred], [y_r5, y_bus_eval], color=C_DARK, lw=2.0, zorder=2)
    ax.plot([cxs[0], cx_pred], [y_bus_eval, y_bus_eval], color=C_DARK, lw=2.0, zorder=2)
    draw_ortho(
        ax, [(cx_tot, y_bus_eval), (cx_tot, y_r6 + h_r6)], color=C_DARK, lw=2.0, hl=0.13, hw=0.095
    )

    # Row 6: Performance Evaluation
    draw_box(
        ax,
        x0,
        y_r6,
        w_tot,
        h_r6,
        "Performance Evaluation",
        [],
        facecolor=C_GRAY_FILL,
        title_size=10.8,
    )

    fig.subplots_adjust(left=0.006, right=0.994, top=0.99, bottom=0.01)
    return fig


def main() -> None:
    fig = build_figure()
    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        pdf_p = out_dir / "fig_monitors_flow.pdf"

        fig.savefig(pdf_p, format="pdf", bbox_inches="tight", pad_inches=0.06)

        print(f"Wrote {pdf_p} ({pdf_p.stat().st_size} bytes)")
    plt.close(fig)


if __name__ == "__main__":
    main()
