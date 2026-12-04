# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import torch
import torchoptics
from torch import nn
from torch.nn.utils import parametrize
from torchoptics import Field, System
from torchoptics.elements import PhaseModulator

torchoptics.set_default_dtype(torch.float32)


PIXELS = 200
SAMPLES_PER_PIXEL = 4
SAMPLES = PIXELS * SAMPLES_PER_PIXEL
PIXEL_SPACING = 1.0
SAMPLE_SPACING = PIXEL_SPACING / SAMPLES_PER_PIXEL
WAVELENGTH = 1.0
PROPAGATION = "DIM_FRESNEL"


def field(data: torch.Tensor) -> Field:
    return Field(data, WAVELENGTH, 0.0, SAMPLE_SPACING).to(data.device)


def detection_bins(intensity: torch.Tensor) -> torch.Tensor:
    """Integrate intensity over detector pixels, including the sample area."""
    shape = (*intensity.shape[:-2], PIXELS, SAMPLES_PER_PIXEL, PIXELS, SAMPLES_PER_PIXEL)
    return intensity.reshape(shape).sum(dim=(-3, -1)).flatten(-2) * SAMPLE_SPACING**2


class _Pixelate(nn.Module):
    """Apply symmetry to phase plates."""

    @staticmethod
    def _d4(x):
        xt = x.transpose(-1, -2)
        return (
            x + x.flip(-1) + x.flip(-2) + x.flip(-1).flip(-2) + xt + xt.flip(-1) + xt.flip(-2) + xt.flip(-1).flip(-2)
        ) / 8

    @staticmethod
    def _d2(x):
        return 0.25 * (x + x.flip(-1) + x.flip(-2) + x.flip(-1).flip(-2))

    def __init__(self, symmetry: str):
        super().__init__()
        self.symmetrize = {"none": lambda x: x, "d4": self._d4, "d2": self._d2}[symmetry]

    def forward(self, fine):
        coarse = self.symmetrize(fine[..., ::SAMPLES_PER_PIXEL, ::SAMPLES_PER_PIXEL])
        return coarse.repeat_interleave(SAMPLES_PER_PIXEL, -2).repeat_interleave(SAMPLES_PER_PIXEL, -1)


class Diffractive(nn.Module):
    def __init__(self, layers: int, plate_spacing: float, *, symmetry: str = "none", phase_std: float = 0.1):
        super().__init__()
        self.layers = layers
        masks = [
            PhaseModulator(
                nn.Parameter(torch.randn(SAMPLES, SAMPLES) * phase_std),
                i * plate_spacing,
                SAMPLE_SPACING,
            )
            for i in range(layers)
        ]
        for mask in masks:
            parametrize.register_parametrization(mask, "phase", _Pixelate(symmetry))
        self.masks = System(*masks)
        self.detector_z = layers * plate_spacing

    def propagate(self, fields: torch.Tensor) -> torch.Tensor:
        output = self.masks(field(fields), propagation_method=PROPAGATION)
        return output.propagate_to_z(self.detector_z, propagation_method=PROPAGATION).data

    def probabilities(self, fields: torch.Tensor) -> torch.Tensor:
        """The last outcome is no-click: power outside the detector."""
        p = detection_bins(self.propagate(fields).abs().square())
        return torch.cat([p, (1.0 - p.sum(-1, keepdim=True)).clamp(min=0.0)], -1)

    @torch.no_grad()
    def device_phases(self) -> torch.Tensor:
        return torch.stack([mask.phase[..., ::SAMPLES_PER_PIXEL, ::SAMPLES_PER_PIXEL].cpu() for mask in self.masks])

    def save(self, path, meta: dict):
        torch.save({"phases": self.device_phases(), "meta": meta}, path)

    def load(self, path):
        phases = torch.load(path, map_location="cpu", weights_only=True)["phases"]
        if phases.shape != (self.layers, PIXELS, PIXELS):
            raise ValueError(f"expected phases of shape {(self.layers, PIXELS, PIXELS)}, got {tuple(phases.shape)}")
        with torch.no_grad():
            for mask, phase in zip(self.masks, phases):
                expanded = phase.repeat_interleave(SAMPLES_PER_PIXEL, -2).repeat_interleave(SAMPLES_PER_PIXEL, -1)
                mask.parametrizations.phase.original.copy_(expanded)
        return self


def direct_imaging(fields: torch.Tensor) -> torch.Tensor:
    return detection_bins(fields.abs().square())


def fourier_probabilities(fields: torch.Tensor) -> torch.Tensor:
    intensity = torch.fft.fft2(fields).abs().square()
    return (intensity / intensity.sum((-2, -1), keepdim=True).clamp(min=1e-30)).flatten(-2)
