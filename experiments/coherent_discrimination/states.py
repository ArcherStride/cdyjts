# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""BloodMNIST erythroblast and eosinophil encoded as phase objects."""

import math

import torch
import torch.nn.functional as F
from torchoptics import profiles

from core.optic import SAMPLE_SPACING, SAMPLES, SAMPLES_PER_PIXEL, WAVELENGTH, field

from . import DATA

PEAK_PHASE = math.pi / 2
SIGMA = 25.0  # intensity std, device pixels
FRESNEL = 10.0
PLATE_SPACING = (2 * SIGMA) ** 2 / (WAVELENGTH * FRESNEL)
LAYERS = 8
INSET_DEPTHS = (1, 2, 4)
N_MAX = 15


def input_fields(device="cpu"):
    phi = torch.stack([torch.load(DATA / "cell1.pt"), torch.load(DATA / "cell2.pt")]).float()
    cells = F.interpolate(phi[:, None], scale_factor=SAMPLES_PER_PIXEL, mode="bilinear")[:, 0]
    lo = (SAMPLES - cells.shape[-1]) // 2
    pad = (lo, SAMPLES - cells.shape[-1] - lo) * 2
    envelope = profiles.gaussian(SAMPLES, waist_radius=2 * SIGMA, wavelength=WAVELENGTH, spacing=SAMPLE_SPACING)
    psi = [field((envelope * torch.exp(1j * PEAK_PHASE * F.pad(c, pad))).to(torch.complex64)).to(device) for c in cells]
    return tuple(f.normalize().data for f in psi)


def overlap(psi0, psi1) -> float:
    """Magnitude |<psi_0|psi_1>|."""
    return float(field(psi0).inner(field(psi1)).abs())
