import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = {
    "di": "#7f7f7f",
    "fourier": "#8c564b",
    "hg": "#9467bd",
    "n1": "#2ca02c",
    "asymp": "#17609a",
    "learned": "#d62728",
    "bound": "k",
    "inset": "navy",
}

COLW = 246.0 / 72.27
GOLD = (1 + 5**0.5) / 2
PHASE_CMAP = plt.get_cmap("twilight_shifted")


def use_house_style():
    tex = bool(shutil.which("latex") and shutil.which("dvipng"))
    plt.rcParams.update(
        {
            "text.usetex": tex,
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman", "DejaVu Serif"],
            "mathtext.fontset": "cm",
        }
    )
    if tex:
        plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath,amssymb}\usepackage{bm}"


def label_panels(panel):
    fig = panel.figure
    fig.canvas.draw()
    inverse = fig.transFigure.inverted()
    label_x = inverse.transform(panel.yaxis.label.get_window_extent().p0)[0]
    top = inverse.transform(panel.get_window_extent().p1)[1]
    fig.text(0.015, top + 0.02, "(a)", ha="left", va="bottom", fontsize=9, fontweight="bold")
    fig.text(label_x, top + 0.02, "(b)", ha="left", va="bottom", fontsize=9, fontweight="bold")


def tiled_figure(n_tiles, *, colorbar=False, right_margin=0.06):
    left_padding, tile_gap, title_space, panel_gap = 0.06, 0.03, 0.12, 0.62
    bottom_margin, top_margin = 0.40, 0.06
    colorbar_padding, colorbar_height = 0.05, 0.055

    extra = GOLD * ((n_tiles - 1) * tile_gap + (colorbar_padding + colorbar_height if colorbar else 0.0))
    tile_size = (COLW - left_padding - panel_gap - right_margin - extra) / (1 + GOLD * n_tiles)
    left_margin = left_padding + tile_size + panel_gap
    panel_width = COLW - left_margin - right_margin
    panel_height = panel_width / GOLD
    figure_height = bottom_margin + panel_height + title_space + top_margin

    fig = plt.figure(figsize=(COLW, figure_height))

    def rect(x, y, w, h):
        return [x / COLW, y / figure_height, w / COLW, h / figure_height]

    tiles = []
    for r in range(n_tiles):
        y = bottom_margin + panel_height - (r + 1) * tile_size - r * tile_gap
        ax = fig.add_axes(rect(left_padding, y, tile_size, tile_size))
        ax.set_xticks([])
        ax.set_yticks([])
        tiles.append(ax)

    cbar = fig.add_axes(rect(left_padding, bottom_margin, tile_size, colorbar_height)) if colorbar else None
    return fig, tiles, fig.add_axes(rect(left_margin, bottom_margin, panel_width, panel_height)), cbar
