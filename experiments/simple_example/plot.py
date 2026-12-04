# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
import matplotlib.pyplot as plt
import numpy as np

from core import style
from core.io import load_json, load_jsonl

from . import OUTPUT


def main():
    style.use_house_style()
    with np.load(OUTPUT / "results/detector.npz") as detector:
        inp, out = detector["di"], detector["donn"]

    row_in = [inp[0], inp[1], np.minimum(inp[0], inp[1])]
    row_out = [out[0], out[1], np.minimum(out[0], out[1])]
    v_row = [max(t.max() for t in row_in), max(t.max() for t in row_out)]
    # Sigma includes no-click; the Bayes error is Sigma/2.
    sig_in = row_in[2].sum() + min(max(0.0, 1 - inp[0].sum()), max(0.0, 1 - inp[1].sum()))
    sig_out = row_out[2].sum() + min(max(0.0, 1 - out[0].sum()), max(0.0, 1 - out[1].sum()))
    sigmas = [sig_in, sig_out]

    bounds = load_json(OUTPUT / "results/bounds.json")
    hel = bounds["helstrom"]
    history = load_jsonl(OUTPUT / "results/history.jsonl")

    column_width = style.COLW
    left_margin, tile_gap, title_space = 0.12, 0.025, 0.13
    panel_gap, right_margin, tile_size = 0.46, 0.12, 0.48
    grid_width, grid_height = 3 * tile_size + 2 * tile_gap, 2 * tile_size + tile_gap
    bottom_margin, top_margin = 0.06, 0.15
    figure_height = bottom_margin + grid_height + title_space + top_margin
    fig = plt.figure(figsize=(column_width, figure_height))

    def rect(x, y, w, h):
        return [x / column_width, y / figure_height, w / column_width, h / figure_height]

    titles = [r"$p_1$", r"$p_2$", r"$\min(p_1,p_2)$"]
    lab_a = None
    for r, row in enumerate([row_in, row_out]):
        for c, img in enumerate(row):
            a = fig.add_axes(
                rect(
                    left_margin + c * (tile_size + tile_gap),
                    bottom_margin + (1 - r) * (tile_size + tile_gap),
                    tile_size,
                    tile_size,
                )
            )
            a.imshow(img, cmap="magma", vmin=0, vmax=v_row[r], origin="lower", rasterized=True)
            if c == 2:
                a.text(
                    0.95,
                    0.05,
                    rf"$\Sigma={sigmas[r]:.2f}$",
                    color="w",
                    fontsize=5,
                    ha="right",
                    va="bottom",
                    transform=a.transAxes,
                )
            a.set_xticks([])
            a.set_yticks([])
            for spine in a.spines.values():
                spine.set_linewidth(0.4)
            if r == 0:
                a.set_title(titles[c], fontsize=6, pad=2)
            if c == 0:
                a.set_ylabel("DI" if r == 0 else "DONN", fontsize=6, labelpad=2)
                if r == 0:
                    lab_a = a.yaxis.label

    panel_left = left_margin + grid_width + panel_gap
    panel_width = column_width - panel_left - right_margin
    panel_height = panel_width / style.GOLD
    axc = fig.add_axes(rect(panel_left, bottom_margin + grid_height - panel_height, panel_width, panel_height))
    h_learned = axc.plot(
        [d["step"] + 1 for d in history],
        [d["obj"] * hel for d in history],
        color=style.PALETTE["learned"],
        lw=0.9,
        label="DONN",
    )[0]
    h_bound = axc.axhline(hel, color="k", ls=":", lw=0.9, label="Helstrom")
    h_direct = axc.axhline(sig_in / 2, color=style.PALETTE["di"], lw=0.9, dashes=(2.6, 1.6), label="DI")
    axc.set_xlabel("Iteration", fontsize=9, labelpad=1.5)
    axc.set_ylabel(r"$P_{\mathrm{err}}^{(1)}$", fontsize=9, labelpad=1.5)
    axc.set_xscale("log")
    axc.set_xlim(1, max(d["step"] for d in history) + 1)
    axc.set_ylim(0, 0.27)
    axc.set_xticks([1, 10, 100, 1000, 10000])
    axc.tick_params(labelsize=7.5, width=0.5, pad=2)
    for spine in axc.spines.values():
        spine.set_linewidth(0.5)
    leg = axc.legend(
        handles=[h_direct, h_learned, h_bound],
        fontsize=4.6,
        ncol=1,
        loc="center right",
        framealpha=0.8,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=0.8,
        labelspacing=0.22,
    )
    leg.set_zorder(20)

    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    for lab, s, dx in ((lab_a, "(a)", 0.012), (axc.yaxis.label, "(b)", 0.0)):
        x = lab.get_window_extent().transformed(inv).x0
        fig.text(x + dx, 1.0 - 0.060, s, ha="left", va="top", fontsize=9, fontweight="bold")

    fig.savefig(OUTPUT / "fig2.pdf", dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    main()
