import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import ScalarFormatter

from core import style
from core.io import load_json

from . import OUTPUT, states

LW, DASH = 0.9, (2.6, 1.6)
TILE_RATIOS = (0.0, 1.5, 3.0)
CROP = 0.22  # crop half-width as a fraction of the simulation grid


def mean_gap(ratios, fisher, qfi):
    """Mean fractional QFI gap over saved points with s/sigma >= RATIO_EPS."""
    keep = torch.as_tensor(ratios, dtype=torch.float64) >= states.RATIO_EPS
    fisher = torch.as_tensor(fisher, dtype=torch.float64)
    return float((1.0 - fisher[keep] / qfi).mean())


def main():
    style.use_house_style()
    palette = style.PALETTE

    bounds = load_json(OUTPUT / "results/bounds.json")
    learned = load_json(OUTPUT / "results/learned.json")
    direct_ratios = [d["ratio"] for d in bounds["di"]]
    direct_fisher = torch.tensor([d["fisher"] for d in bounds["di"]], dtype=torch.float64)
    quantum_ratios = [d["ratio"] for d in bounds["qfi"]]
    quantum_fisher = torch.tensor([d["fisher"] for d in bounds["qfi"]], dtype=torch.float64)
    qfi = float(quantum_fisher[0])

    by_depth = {d: learned[f"optics/L{d:02d}"] for d in states.LAYERS}
    sorters = [(size, learned[f"sorters/M{size}"]) for size in states.SORTER_SIZES]

    fig, tiles, ax, _ = style.tiled_figure(len(TILE_RATIOS))

    fields, _ = states.source_fields(torch.tensor(TILE_RATIOS) * states.SIGMA)
    intensity = fields.abs().square().mean(1)
    half_width, center = int(CROP * intensity.shape[-1]), intensity.shape[-1] // 2
    crop = intensity[:, center - half_width : center + half_width, center - half_width : center + half_width]
    vmax = float(crop.max())
    for tile, ratio, image in zip(tiles, TILE_RATIOS, crop):
        tile.imshow(image, origin="lower", cmap="magma", vmin=0, vmax=vmax, aspect="auto")
        label = rf"$s={ratio:g}$" if ratio == 0 else rf"$s={ratio:g}\sigma$"
        tile.text(
            0.06,
            0.94,
            label,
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

    quantum_handle = ax.plot(
        quantum_ratios, quantum_fisher / qfi, ":", color=palette["bound"], lw=LW, zorder=19, label=r"$\mathcal{J}_Q$"
    )[0]
    direct_handle = ax.plot(
        direct_ratios, direct_fisher / qfi, "-", color=palette["di"], lw=LW, dashes=DASH, zorder=12, label="DI"
    )[0]
    main_curve = by_depth[states.MAIN_LAYERS]
    learned_handle = ax.plot(
        main_curve["ratios"],
        torch.tensor(main_curve["fisher"], dtype=torch.float64) / qfi,
        "-",
        color=palette["learned"],
        lw=LW,
        zorder=25,
        label="DONN",
    )[0]

    sorter_cmap = plt.get_cmap("BuPu")
    colors = [sorter_cmap(t) for t in torch.linspace(0.32, 0.86, len(sorters), dtype=torch.float64).tolist()]
    sorter_handles = []
    for index, (size, sorter) in enumerate(sorters):
        handle = ax.plot(
            sorter["ratios"],
            torch.tensor(sorter["fisher"], dtype=torch.float64) / qfi,
            "-",
            lw=LW,
            color=colors[index],
            zorder=24 - index,
            label=rf"$M{{=}}{size}$",
        )[0]
        sorter_handles.append(handle)

    ax.set_xlabel(r"Separation $s$ ($\sigma$)", fontsize=9)
    ax.set_ylabel(r"$\mathcal{J}/\mathcal{J}_Q$", fontsize=9)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlim(0.0, max(direct_ratios))
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1"])
    ax.tick_params(labelsize=7.5)
    for side in ("top", "bottom", "right"):
        ax.spines[side].set_zorder(100)
    ax.spines["left"].set_zorder(1)
    legend = ax.legend(
        handles=[quantum_handle, learned_handle, *sorter_handles, direct_handle],
        fontsize=4.6,
        ncol=1,
        loc="lower right",
        bbox_to_anchor=(1.0, 0.02),
        handlelength=1.5,
        handletextpad=0.4,
        labelspacing=0.22,
        framealpha=0.92,
    )
    legend.set_zorder(20)

    depths = sorted(by_depth)
    inset_right, inset_bottom, inset_size = 0.74, 0.15, 0.237
    inset = ax.inset_axes([inset_right - inset_size, inset_bottom, inset_size, inset_size])
    inset.axhline(mean_gap(direct_ratios, direct_fisher, qfi), color=palette["di"], lw=0.7, dashes=DASH, zorder=1)
    gap = [mean_gap(by_depth[d]["ratios"], by_depth[d]["fisher"], qfi) for d in depths]
    inset.plot(depths, gap, "s-", color=palette["inset"], ms=1.4, lw=LW, zorder=3)
    inset.set_xscale("log")
    inset.set_yscale("log")
    inset.set_xticks([1, 2, 4, 8])
    inset.xaxis.set_major_formatter(ScalarFormatter())
    inset.set_xlim(0.85, 9.5)
    inset.set_yticks([0.01, 0.1, 1])
    inset.set_ylim(8e-3, 1.3)
    inset.set_xlabel("Plates $L$", fontsize=4.6, labelpad=1)
    inset.set_ylabel(r"$\delta_s$", fontsize=4.6, labelpad=1)
    inset.tick_params(labelsize=4.6, pad=1)
    inset.minorticks_off()
    inset.set_box_aspect(1 / style.GOLD)
    inset.set_anchor("SW")
    for side in ("top", "bottom", "right"):
        inset.spines[side].set_zorder(100)
    inset.spines["left"].set_zorder(1)

    style.label_panels(ax)

    fig.savefig(OUTPUT / "fig6.pdf", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
