# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Two equally bright incoherent sources at x = +/-s/2."""

import torch
from torchoptics.profiles import hermite_gaussian

from core.optic import SAMPLE_SPACING, SAMPLES, SAMPLES_PER_PIXEL, WAVELENGTH

SIGMA = 12.0  # intensity std, device pixels
QFI = 1.0 / (4.0 * SIGMA**2)  # per photon
FRESNEL = 1.0
PLATE_SPACING = (2 * SIGMA) ** 2 / (WAVELENGTH * FRESNEL)
SYMMETRY = "d2"

RATIO_MAX = 3.0
N_EVAL = 1000  # Shared by learned-optic evaluation and reference curves.
N_TRAIN = 100
RATIO_EPS = 0.02  # Training floor and inset cutoff; at s = 0, J and its training gradient vanish.

LAYERS = (1, 2, 4, 8)
SORTER_SIZES = (2, 3, 4)  # M x M modes: HG_nm with n, m < M
MAIN_LAYERS = 8


def ratios(count: int) -> torch.Tensor:
    return torch.linspace(0.0, RATIO_MAX, count)


def source_fields(separations: torch.Tensor):
    """Unit-power fields and separation derivatives, shaped (nodes, 2, y, x)."""
    axis = (
        torch.arange(SAMPLES, dtype=torch.float32, device=separations.device) - (SAMPLES - 1) / 2
    ) / SAMPLES_PER_PIXEL
    x, y = torch.meshgrid(axis, axis, indexing="xy")
    signs = torch.tensor([1.0, -1.0], device=separations.device)[None, :, None, None]
    centers = separations.float()[:, None, None, None] / 2 * signs
    fields = torch.exp(-((x - centers).square() + y.square()) / (4 * SIGMA**2)).cfloat()
    derivatives = 0.5 * signs * (fields * ((x - centers) / (2 * SIGMA**2)))
    norm = (fields.abs().square().sum((-2, -1), keepdim=True) * SAMPLE_SPACING**2).sqrt()
    return fields / norm, derivatives / norm


def hg_modes(orders) -> torch.Tensor:
    """Unit-power HG modes, with orders given as (x, y)."""
    fields = torch.stack(
        [hermite_gaussian(SAMPLES, y_order, x_order, 2 * SIGMA, spacing=SAMPLE_SPACING) for x_order, y_order in orders]
    )
    return fields / (fields.abs().square().sum((-2, -1), keepdim=True) * SAMPLE_SPACING**2).sqrt()
