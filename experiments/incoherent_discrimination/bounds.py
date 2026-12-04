# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
import torch
from torch.distributions import Poisson

from core import stats
from core.io import save_json
from core.optic import SAMPLE_SPACING, direct_imaging

from . import OUTPUT, states


def quantum_chernoff(mixtures) -> float:
    """Quantum Chernoff exponent from emitter fields and brightness weights."""
    grid_points, tol = 500, 1e-12
    spectra = []
    for modes, weights in mixtures:
        fields = modes.flatten(1).cdouble() * weights.double().sqrt()[:, None]
        values, vectors = torch.linalg.eigh(fields.conj() @ fields.T)
        keep = values > tol * values.max()
        values = values[keep]
        coefficients = vectors[:, keep] / values.sqrt()
        spectra.append((fields, values / values.sum(), coefficients))
    (fields0, values0, coefficients0), (fields1, values1, coefficients1) = spectra
    cross = fields0.conj() @ fields1.T
    overlaps = (coefficients0.conj().T @ cross @ coefficients1).abs().square()
    s = torch.linspace(0, 1, grid_points + 2, dtype=torch.float64, device=values0.device)[1:-1, None]
    traces = ((values0**s @ overlaps) * values1 ** (1 - s)).sum(1)
    return float(-traces.min().clamp(min=1e-30).log())


def direct_imaging_exponent(mixtures) -> float:
    """Normalize the emitter fields and use the trained optic's detector binning."""
    probabilities = []
    with torch.no_grad():
        for modes, weights in mixtures:
            modes = modes / (modes.abs().square().sum(dim=(-2, -1), keepdim=True) * SAMPLE_SPACING**2).sqrt()
            probabilities.append(states.mixture_probabilities(direct_imaging, modes, weights))
    return float(stats.chernoff(*probabilities))


def hermite_gaussian_chernoff(sources) -> float:
    """Ideal HG Chernoff exponent; offsets are relative to the sorter, in units of sigma."""
    max_offset = max(float(axis.abs().max()) for xs, ys, _ in sources for axis in (xs, ys))
    max_mean_order = (max_offset / 2) ** 2
    order_count = int(max_mean_order + 10 * max_mean_order**0.5 + 12)  # Ten standard deviations plus a tail margin.
    orders = torch.arange(order_count, dtype=torch.float64)

    probabilities = []
    for xs, ys, weights in sources:
        mean_x, mean_y = (xs / 2).square(), (ys / 2).square()
        probabilities_x = Poisson(mean_x[:, None]).log_prob(orders).exp()
        probabilities_y = Poisson(mean_y[:, None]).log_prob(orders).exp()
        mode_probabilities = (probabilities_x.T * weights) @ probabilities_y
        probabilities.append(mode_probabilities.flatten())
    return float(stats.chernoff(*probabilities))


def main():
    curves = {"xi_q": {}, "di": {}, "hg": {}}
    images = states.load_digits()
    sources = [states.source_points(image) for image in images]
    for blur in states.SIGMAS:
        mixtures = [states.source_modes(image, blur, normalize=False) for image in images]
        curves["xi_q"][str(blur)] = quantum_chernoff(mixtures)
        curves["di"][str(blur)] = direct_imaging_exponent(mixtures)
        curves["hg"][str(blur)] = hermite_gaussian_chernoff(
            [(xs / blur, ys / blur, weights) for xs, ys, weights in sources]
        )
    save_json(OUTPUT / "results/bounds.json", curves)


if __name__ == "__main__":
    main()
