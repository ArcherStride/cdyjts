# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
import math

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import ScalarFormatter

from core import style
from core.io import load_json

from . import OUTPUT, states

LW, DASH = 0.9, (2.6, 1.6)


def main():
    style.use_house_style()
    palette, phase_cmap = style.PALETTE, style.PHASE_CMAP

    bounds = load_json(OUTPUT / "results/bounds.json")
    learned = load_json(OUTPUT / "results/learned.json")
    photon_counts = list(range(1, states.N_MAX + 1))
    hel = [bounds["helstrom"][str(n)] for n in photon_counts]
    ind = [bounds["individual"][str(n)] for n in photon_counts]
    di = [bounds["di"][str(n)] for n in photon_counts]
    fou = [bounds["fourier"][str(n)] for n in photon_counts]

    main_curve = {n: learned[f"L{states.LAYERS}_N{n:02d}"]["p_err"] for n in photon_counts}
    depths = (*states.INSET_DEPTHS, states.LAYERS)
    depth_errors = {d: learned[f"L{d}_N01"]["p_err"] for d in depths}
    cross = {}
    for tag, key in (("n1", f"L{states.LAYERS}_N01_crossN"), ("asymp", f"L{states.LAYERS}_chernoff_crossN")):
        curve = learned[key]
        errors = dict(zip(curve["N"], curve["p_err"], strict=True))
        cross[tag] = [errors[n] for n in photon_counts]

    fig, tiles, ax, cax = style.tiled_figure(2, colorbar=True)

    with torch.no_grad():
        phases = [np.angle(f.numpy()) for f in states.input_fields()]
    for tile, phase in zip(tiles, phases):
        ph = (np.clip(phase, 0.0, states.PEAK_PHASE) + math.pi) / (2 * math.pi)
        h, w = ph.shape
        tile.imshow(phase_cmap(ph[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4])[..., :3], origin="lower", aspect="auto")

    bar = mcolors.ListedColormap(phase_cmap(np.linspace(0.5, (states.PEAK_PHASE + math.pi) / (2 * math.pi), 256)))
    sm = plt.cm.ScalarMappable(cmap=bar, norm=plt.Normalize(0, states.PEAK_PHASE))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([0, states.PEAK_PHASE])
    cb.set_ticklabels([r"$0$", r"$\pi/2$"])
    cb.ax.tick_params(labelsize=7)
    cb.solids.set_edgecolor("face")
    cb.solids.set_rasterized(True)

    h_hel = ax.plot(photon_counts, hel, "k-", lw=LW, zorder=1.8, label="Collective bound")[0]
    h_ind = ax.plot(photon_counts, ind, "k:", lw=LW, zorder=12, label="Separable bound")[0]
    h_n1 = ax.plot(
        photon_counts,
        cross["n1"],
        color=palette["n1"],
        lw=LW,
        dashes=DASH,
        zorder=1.8,
        label=r"DONN (fixed $N{=}1$)",
    )[0]
    h_ch = ax.plot(
        photon_counts,
        cross["asymp"],
        color=palette["asymp"],
        lw=LW,
        dashes=DASH,
        zorder=3,
        label=r"DONN (fixed $N\!\!\to\!\!\infty$)",
    )[0]
    h_di = ax.plot(photon_counts, di, color=palette["di"], lw=LW, dashes=DASH, zorder=1.5, label="DI")[0]
    h_fo = ax.plot(photon_counts, fou, color=palette["fourier"], lw=LW, dashes=DASH, zorder=1.5, label="Fourier")[0]
    h_le = ax.plot(
        photon_counts,
        [main_curve[n] for n in photon_counts],
        "-o",
        color=palette["learned"],
        lw=LW,
        ms=2.0,
        label="DONN (variable $N$)",
    )[0]

    ax.set_yscale("log")
    ax.set_xlabel(r"Photon number $N$", fontsize=9)
    ax.set_ylabel(r"$P_{\mathrm{err}}^{(N)}$", fontsize=9)
    ax.set_xticks([1, 5, 10, 15])
    ax.set_xlim(1, max(photon_counts))
    ax.tick_params(labelsize=7.5)
    for spine in ax.spines.values():
        spine.set_zorder(20)
    leg = ax.legend(
        handles=[h_di, h_fo, h_n1, h_ch, h_le, h_ind, h_hel],
        fontsize=4.6,
        ncol=1,
        loc="upper right",
        framealpha=0.8,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=0.8,
        labelspacing=0.22,
    )
    leg.set_zorder(20)

    axin = ax.inset_axes([0.16, 0.155, 0.28, 0.28])
    for v, col in ((di[0], palette["di"]), (fou[0], palette["fourier"])):
        axin.axhline(v / hel[0] - 1, color=col, lw=0.7, dashes=DASH, zorder=1)
    axin.plot(
        depths, [depth_errors[d] / hel[0] - 1 for d in depths], "s-", color=palette["inset"], ms=1.4, lw=LW, zorder=3
    )
    axin.set_xscale("log")
    axin.set_yscale("log")
    axin.set_xticks([1, 2, 4, 8])
    axin.xaxis.set_major_formatter(ScalarFormatter())
    axin.set_xlim(0.85, 9.5)
    axin.set_xlabel("Plates $L$", fontsize=4.6, labelpad=1)
    axin.set_ylabel(r"$\delta_{N=1}$", fontsize=4.6, labelpad=1)
    axin.tick_params(labelsize=4.6, pad=1)
    axin.minorticks_off()
    axin.set_box_aspect(1 / style.GOLD)
    axin.set_anchor("SW")
    for spine in axin.spines.values():
        spine.set_zorder(20)

    style.label_panels(ax)

    fig.savefig(OUTPUT / "fig3.pdf", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
