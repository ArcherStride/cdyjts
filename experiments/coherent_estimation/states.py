# free signals: https://194-242-56-10.sslip.io/m/gh
"""Defocus family: psi_theta ~ exp(-(1 + i theta) r^2 / (4 sigma^2))."""

import math

import torch

from core.optic import SAMPLE_SPACING, SAMPLES, SAMPLES_PER_PIXEL, WAVELENGTH

SIGMA = 25.0  # intensity std, device pixels
FRESNEL = 30.0
PLATE_SPACING = (2 * SIGMA) ** 2 / (WAVELENGTH * FRESNEL)
THETA_MIN, THETA_MAX = 0.0, 6 * math.pi
LAYERS = 8
SYMMETRY = "d4"

NS = (1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300, 500, 1000)  # photon counts
DEPTHS = (1, 2, 4, 8)


def thetas(dtype=torch.float64) -> torch.Tensor:
    """Uniform prior nodes."""
    return torch.linspace(THETA_MIN, THETA_MAX, 1000, dtype=dtype)


def radius_squared() -> torch.Tensor:
    axis = (torch.arange(SAMPLES, dtype=torch.float64) - (SAMPLES - 1) / 2) / SAMPLES_PER_PIXEL
    return axis[:, None].square() + axis[None, :].square()


def input_fields(nodes: torch.Tensor):
    """Unit-power fields for the supplied theta nodes."""
    radius2 = radius_squared().to(nodes)
    amplitude = torch.exp(-radius2 / (4 * SIGMA**2))
    amplitude = amplitude / (amplitude.square().sum() * SAMPLE_SPACING**2).sqrt()
    phase = -(nodes[:, None, None] * (1 / (4 * SIGMA**2))) * radius2
    return torch.polar(amplitude.expand_as(phase), phase)


def fields_with_derivatives(nodes: torch.Tensor):
    """Fields and theta derivatives, shaped (nodes, y, x)."""
    fields = input_fields(nodes)
    radius2 = radius_squared().to(fields)
    return fields, (-1j / (4 * SIGMA**2) * radius2) * fields


def gram(nodes: torch.Tensor) -> torch.Tensor:
    """Gram matrix for uniformly spaced theta nodes, using its Toeplitz structure."""
    radius2 = radius_squared().to(nodes.device).flatten()
    intensity = torch.exp(-radius2 / (4 * SIGMA**2)).square()
    radii, indices = torch.unique(radius2, return_inverse=True)
    weights = torch.zeros_like(radii).scatter_add_(0, indices, intensity)

    nodes = nodes.double()
    phase_step = float(nodes[1] - nodes[0]) * (1 / (4 * SIGMA**2))
    node_count = nodes.numel()
    lags = torch.arange(1 - node_count, node_count, dtype=torch.float64, device=nodes.device)
    overlaps = torch.empty(lags.numel(), dtype=torch.complex128, device=nodes.device)
    for i in range(0, lags.numel(), 64):
        phase = (lags[i : i + 64, None] * phase_step) * radii
        overlaps[i : i + 64] = (weights * torch.exp(1j * phase)).sum(1)
    overlaps /= weights.sum()

    indices = torch.arange(node_count, device=nodes.device)
    return overlaps[indices[:, None] - indices[None, :] + node_count - 1]
