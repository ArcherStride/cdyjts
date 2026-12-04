import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import ScalarFormatter
from torchoptics.profiles import gaussian

from core import style
from core.io import load_json

from . import OUTPUT, states

LW, DASH = 0.9, (2.6, 1.6)
PANEL_BLURS, THUMB_DIM = (1.0, 5.0, 10.0, 15.0), 100


def _thumbs():
    grid = []
    for img in states.load_digits():
        row = []
        xs, ys, w = states.source_points(img)
        for sb in PANEL_BLURS:
            scale = (THUMB_DIM / 2) / (states.BOX_HALF + states.SIGMA_MARGIN * sb)
            centers = zip((xs * scale).tolist(), (ys * scale).tolist())
            modes = torch.stack(
                [
                    gaussian(THUMB_DIM, waist_radius=2 * sb * scale, wavelength=1.0, spacing=1.0, offset=(y, x))
                    for x, y in centers
                ]
            ).to(torch.complex64)
            row.append((w[:, None, None] * modes.abs().square()).sum(0).numpy())
        grid.append(row)
    return grid


def main():
    style.use_house_style()
    palette, column_width, golden_ratio = style.PALETTE, style.COLW, style.GOLD

    bounds = load_json(OUTPUT / "results/bounds.json")
    learned = load_json(OUTPUT / "results/learned.json")
    curves = {k: {s: bounds[k][str(s)] for s in states.SIGMAS} for k in ("xi_q", "di", "hg")}
    direct, hg, quantum = (curves[k] for k in ("di", "hg", "xi_q"))

    main_curve = {s: learned[f"L{states.LAYERS}_sb{int(s):02d}"] for s in states.SIGMAS}
    depths = (*states.INSET_LAYERS, states.LAYERS)
    depth_results = {d: learned[f"L{d}_sb{int(states.INSET_SIGMA):02d}"] for d in depths}

    thumbs = _thumbs()
    row_count, column_count = len(PANEL_BLURS), len(thumbs)

    left_padding, tile_gap, title_space, panel_gap = 0.06, 0.03, 0.12, 0.68
    right_margin, bottom_margin, top_margin = 0.06, 0.40, 0.06
    tile_size = (column_width - left_padding - panel_gap - right_margin - golden_ratio * (row_count - 1) * tile_gap) / (
        row_count * golden_ratio + column_count
    )
    grid_width = column_count * tile_size + (column_count - 1) * tile_gap
    left_margin = left_padding + grid_width + panel_gap
    panel_width = column_width - left_margin - right_margin
    panel_height = panel_width / golden_ratio
    figure_height = bottom_margin + panel_height + title_space + top_margin

    fig = plt.figure(figsize=(column_width, figure_height))

    def rect(x, y, w, h):
        return [x / column_width, y / figure_height, w / column_width, h / figure_height]

    ytop = bottom_margin + panel_height
    xgrid = left_padding
    for r in range(row_count):
        yrow = ytop - (r + 1) * tile_size - r * tile_gap
        for c in range(column_count):
            axi = fig.add_axes(rect(xgrid + c * (tile_size + tile_gap), yrow, tile_size, tile_size))
            axi.imshow(thumbs[c][r], origin="upper", cmap="magma")
            axi.set_xticks([])
            axi.set_yticks([])
            if c == 0:
                axi.text(
                    0.06,
                    0.94,
                    rf"$\sigma={PANEL_BLURS[r]:g}$",
                    transform=axi.transAxes,
                    ha="left",
                    va="top",
                    fontsize=3.6,
                    color="black",
                    bbox={
                        "boxstyle": "round,pad=0.15",
                        "facecolor": "white",
                        "edgecolor": "0.4",
                        "linewidth": 0.4,
                        "alpha": 0.85,
                    },
                )

    ax = fig.add_axes(rect(left_margin, bottom_margin, panel_width, panel_height))
    h_q = ax.plot(
        states.SIGMAS,
        [quantum[s] for s in states.SIGMAS],
        ":",
        color=palette["bound"],
        lw=LW,
        zorder=2.4,
        label=r"$\xi_Q$",
    )[0]
    h_di = ax.plot(
        states.SIGMAS,
        [direct[s] for s in states.SIGMAS],
        "-",
        color=palette["di"],
        lw=LW,
        dashes=DASH,
        zorder=2.4,
        label="DI",
    )[0]
    h_hg = ax.plot(
        states.SIGMAS,
        [hg[s] for s in states.SIGMAS],
        "-",
        color=palette["hg"],
        lw=LW,
        dashes=DASH,
        zorder=2.4,
        label="HG",
    )[0]
    xs = sorted(main_curve)
    h_le = ax.plot(xs, [main_curve[s]["xi"] for s in xs], "-o", color=palette["learned"], lw=LW, ms=2.0, label="DONN")[
        0
    ]

    ax.set_yscale("log")
    ax.set_xlabel(r"PSF width $\sigma$ (px)", fontsize=9)
    ax.set_ylabel(r"$\xi$", fontsize=9)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlim(1, 20)
    ax.tick_params(labelsize=7.5)
    for spine in ax.spines.values():
        spine.set_zorder(20)
    leg = ax.legend(
        handles=[h_q, h_le, h_di, h_hg],
        fontsize=4.6,
        ncol=1,
        loc="lower left",
        framealpha=0.8,
        handlelength=1.5,
        handletextpad=0.4,
        labelspacing=0.22,
    )
    leg.set_zorder(20)

    axin = ax.inset_axes([0.68, 0.67, 0.30, 0.30])
    axin.axhline(
        quantum[states.INSET_SIGMA] / direct[states.INSET_SIGMA] - 1, color=palette["di"], lw=0.7, dashes=DASH, zorder=1
    )
    axin.axhline(
        quantum[states.INSET_SIGMA] / hg[states.INSET_SIGMA] - 1, color=palette["hg"], lw=0.7, dashes=DASH, zorder=1
    )
    axin.plot(
        depths,
        [1.0 / depth_results[d]["xi_over_xiQ"] - 1.0 for d in depths],
        "s-",
        color=palette["inset"],
        ms=1.4,
        lw=LW,
        zorder=3,
    )
    axin.set_xscale("log")
    axin.set_yscale("log")
    axin.set_xticks([1, 2, 4, 8])
    axin.xaxis.set_major_formatter(ScalarFormatter())
    axin.set_xlim(0.85, 9.5)
    axin.set_xlabel("Plates $L$", fontsize=4.6, labelpad=1)
    axin.set_ylabel(rf"$\delta_{{\sigma={states.INSET_SIGMA:g}}}$", fontsize=4.6, labelpad=1)
    axin.tick_params(labelsize=4.6, pad=1)
    axin.minorticks_off()
    axin.set_box_aspect(1 / golden_ratio)
    axin.set_anchor("SW")
    for spine in axin.spines.values():
        spine.set_zorder(20)

    style.label_panels(ax)

    fig.savefig(OUTPUT / "fig4.pdf", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
