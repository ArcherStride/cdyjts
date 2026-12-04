"""Incoherent MNIST sources imaged through a Gaussian PSF."""

import torch
from torch import Tensor
from torchoptics import profiles

from core.optic import PIXELS, SAMPLE_SPACING, SAMPLES, SAMPLES_PER_PIXEL, WAVELENGTH

from . import DATA

BOX_HALF = 14.0  # object pixels
SIGMA_MARGIN = 3.3  # aperture margin in PSF standard deviations
FRESNEL = 1.0
THRESHOLD = 1e-3  # emitter threshold relative to peak brightness
LAYERS = 8
SIGMAS = [float(s) for s in range(1, 21)]  # PSF intensity std, object pixels
INSET_SIGMA = 20.0
INSET_LAYERS = [1, 2, 4]
MODE_CHUNK = 16


def load_digits():
    return tuple(torch.load(DATA / n).to(torch.float32) for n in ("digit1.pt", "digit2.pt"))


def plate_spacing(blur: float) -> float:
    """Spacing between plates and to the detector, scaled with the PSF to keep the Fresnel number fixed."""
    device_sigma = blur * ((PIXELS / 2.0) / (BOX_HALF + SIGMA_MARGIN * blur))
    return (2 * device_sigma) ** 2 / (WAVELENGTH * FRESNEL)


def source_points(image: Tensor):
    """Return (x, y, weights), centered on the image's brightness centroid in object pixels."""
    ys, xs = (image > THRESHOLD * image.max()).nonzero(as_tuple=True)
    weights = image[ys, xs]
    weights = weights / weights.sum()
    xs, ys = xs.double(), ys.double()
    total_weight = weights.double().sum()
    xs = xs - (weights * xs).sum() / total_weight
    ys = ys - (weights * ys).sum() / total_weight
    return xs, ys, weights


def source_modes(image: Tensor, blur: float, *, normalize: bool = True):
    """Emitter fields and normalized weights; blur is in object pixels."""
    xs, ys, weights = source_points(image)
    sample_scale = SAMPLES_PER_PIXEL * ((PIXELS / 2.0) / (BOX_HALF + SIGMA_MARGIN * blur))
    sample_sigma = blur * sample_scale
    centers = zip((xs * sample_scale).tolist(), (ys * sample_scale).tolist())
    modes = torch.stack(
        [
            profiles.gaussian(SAMPLES, waist_radius=2 * sample_sigma, wavelength=1.0, spacing=1.0, offset=(y, x))
            for x, y in centers
        ]
    ).to(torch.complex64)
    if normalize:
        modes = modes / (modes.abs().square().sum(dim=(-2, -1), keepdim=True) * SAMPLE_SPACING**2).sqrt()
    return modes, weights


def mixture_probabilities(measurement, modes: Tensor, weights: Tensor) -> Tensor:
    """Average detection probabilities over mutually incoherent emitters."""
    per_mode = torch.cat([measurement(c) for c in modes.split(MODE_CHUNK)], 0)
    return (weights[:, None].to(per_mode.dtype) * per_mode).sum(0)
