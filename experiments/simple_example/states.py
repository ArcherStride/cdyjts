# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""|psi_1> = |HG_00>, |psi_2> = (1/2)|HG_00> + (sqrt(3)/2)|HG_11>."""

import math

from torchoptics.profiles import hermite_gaussian

from core.optic import SAMPLE_SPACING, SAMPLES, WAVELENGTH

SIGMA = 20.0
FRESNEL = 1.0
PLATE_SPACING = (2 * SIGMA) ** 2 / (WAVELENGTH * FRESNEL)
LAYERS = 8


def input_fields():
    hg00 = hermite_gaussian(SAMPLES, 0, 0, waist_radius=2 * SIGMA, spacing=SAMPLE_SPACING)
    hg11 = hermite_gaussian(SAMPLES, 1, 1, waist_radius=2 * SIGMA, spacing=SAMPLE_SPACING)

    psi1 = hg00
    psi2 = 0.5 * hg00 + (math.sqrt(3) / 2) * hg11
    for psi in (psi1, psi2):
        psi /= (psi.abs().square().sum() * SAMPLE_SPACING**2).sqrt()
    return psi1, psi2


def overlap(psi1, psi2) -> float:
    return float((psi1.conj() * psi2).sum().abs() * SAMPLE_SPACING**2)
