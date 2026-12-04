# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
import math

import matplotlib.pyplot as plt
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
    photon_counts = states.NS
    collective = [bounds["collective"][str(n)] for n in photon_counts]
    individual = [bounds["individual"][str(n)] for n in photon_counts]
    fourier = [bounds["fourier"][str(n)] for n in photon_counts]
    direct_mse = bounds["di"]["1"]

    main_curve = [learned[f"L{states.LAYERS}_N{n:02d}"]["mc_mse"] for n in photon_counts]
    depths = states.DEPTHS
    depth_mse = {d: learned[f"L{d}_N01"]["mc_mse"] for d in depths}
    cross = {}
    for tag, key in (("n1", f"L{states.LAYERS}_N01_crossN"), ("asymp", f"L{states.LAYERS}_fisher_crossN")):
        curve = learned[key]
        errors = dict(zip(curve["N"], curve["mc_mse"], strict=True))
        cross[tag] = [errors[n] for n in photon_counts]

    tile_thetas = (2 * math.pi, 4 * math.pi, 6 * math.pi)
    fig, tiles, ax, cax = style.tiled_figure(len(tile_thetas), colorbar=True, right_margin=0.12)

    with torch.no_grad():
        fields = states.input_fields(torch.tensor(tile_thetas, dtype=torch.float32))
    for tile, phase, theta in zip(tiles, fields.angle(), tile_thetas):
        center, half_width = phase.shape[-1] // 2, int(0.42 * phase.shape[-1])
        crop = slice(center - half_width, center + half_width)
        tile.imshow(
            phase_cmap((phase[crop, crop] + math.pi) / (2 * math.pi))[..., :3], origin="upper", interpolation="bilinear"
        )
        tile.text(
            0.06,
            0.94,
            rf"$\theta={theta / math.pi:g}\pi$",
            transform=tile.transAxes,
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

    phase_scale = plt.cm.ScalarMappable(cmap=phase_cmap, norm=plt.Normalize(-math.pi, math.pi))
    colorbar = fig.colorbar(phase_scale, cax=cax, orientation="horizontal")
    colorbar.set_ticks([-math.pi, math.pi])
    colorbar.set_ticklabels([r"$-\pi$", r"$\pi$"])
    colorbar.ax.tick_params(labelsize=7)
    colorbar.solids.set_edgecolor("face")
    colorbar.solids.set_rasterized(True)

    collective_handle = ax.plot(
        photon_counts, collective, "-", color=palette["bound"], lw=LW, zorder=3, label="Collective bound"
    )[0]
    individual_handle = ax.plot(
        photon_counts,
        individual,
        ":",
        color=palette["bound"],
        lw=LW,
        zorder=6,
        label="Separable bound",
    )[0]
    direct_handle = ax.axhline(direct_mse, color=palette["di"], lw=LW, dashes=DASH, label="DI")
    fourier_handle = ax.plot(
        photon_counts, fourier, color=palette["fourier"], lw=LW, dashes=DASH, zorder=1.5, label="Fourier"
    )[0]
    single_photon_handle = ax.plot(
        photon_counts,
        cross["n1"],
        color=palette["n1"],
        lw=LW,
        dashes=DASH,
        zorder=5,
        label=r"DONN (fixed $N{=}1$)",
    )[0]
    fisher_handle = ax.plot(
        photon_counts,
        cross["asymp"],
        color=palette["asymp"],
        lw=LW,
        dashes=DASH,
        zorder=2,
        label=r"DONN (fixed $N\!\!\to\!\!\infty$)",
    )[0]
    learned_handle = ax.plot(
        photon_counts,
        main_curve,
        "-o",
        color=palette["learned"],
        lw=LW,
        ms=2.0,
        zorder=1,
        label=r"DONN (variable $N$)",
    )[0]

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Photon number $N$", fontsize=9)
    ax.set_ylabel(r"MSE", fontsize=9, labelpad=0.5)
    ax.set_xticks([1, 10, 100, 1000])
    ax.set_xticklabels(["1", "10", "100", "1000"])
    ax.set_xlim(1, max(photon_counts))
    ax.tick_params(labelsize=7.5)
    for spine in ax.spines.values():
        spine.set_zorder(20)
    legend = ax.legend(
        handles=[
            direct_handle,
            fourier_handle,
            single_photon_handle,
            fisher_handle,
            learned_handle,
            individual_handle,
            collective_handle,
        ],
        fontsize=4.6,
        ncol=1,
        loc="upper right",
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=0.8,
        labelspacing=0.22,
    )
    legend.set_zorder(20)

    collective_mse, fourier_mse = bounds["collective"]["1"], bounds["fourier"]["1"]
    inset = ax.inset_axes([0.16, 0.155, 0.24, 0.24])
    for mse, color in ((direct_mse, palette["di"]), (fourier_mse, palette["fourier"])):
        inset.axhline(mse / collective_mse - 1, color=color, lw=0.7, dashes=DASH)
    inset.plot(
        depths,
        [depth_mse[d] / collective_mse - 1 for d in depths],
        "s-",
        color=palette["inset"],
        ms=1.4,
        lw=LW,
        zorder=3,
    )
    inset.set_xscale("log")
    inset.set_yscale("log")
    inset.set_xticks(list(states.DEPTHS))
    inset.xaxis.set_major_formatter(ScalarFormatter())
    inset.set_xlim(0.85, 9.5)
    inset.set_xlabel("Plates $L$", fontsize=4.6, labelpad=1)
    inset.set_ylabel(r"$\delta_{N=1}$", fontsize=4.6, labelpad=1)
    inset.tick_params(labelsize=4.6, pad=1)
    inset.minorticks_off()
    inset.set_box_aspect(1 / style.GOLD)
    inset.set_anchor("SW")
    for spine in inset.spines.values():
        spine.set_zorder(20)

    style.label_panels(ax)

    fig.savefig(OUTPUT / "fig5.pdf", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
