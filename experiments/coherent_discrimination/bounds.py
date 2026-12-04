# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
import math

import torch

from core import stats
from core.io import save_json
from core.optic import fourier_probabilities

from . import OUTPUT, states


def binomial_error(photons: int, p0: float, p1: float) -> float:
    """Equal-prior MAP error for binary outcomes."""
    return 0.5 * sum(
        math.comb(photons, k) * min(p0**k * (1 - p0) ** (photons - k), p1**k * (1 - p1) ** (photons - k))
        for k in range(photons + 1)
    )


def individual_error(overlap: float, photons: int) -> float:
    """Optimize one fixed binary projective measurement for all photons."""
    grid_points = 4001
    half_angle = math.acos(overlap) / 2

    def error(angle):
        return binomial_error(photons, math.cos(angle - half_angle) ** 2, math.cos(angle + half_angle) ** 2)

    angles = [i * math.pi / (2 * (grid_points - 1)) for i in range(grid_points)]
    best = min(range(grid_points), key=lambda i: error(angles[i]))
    lower = angles[max(best - 1, 0)]
    upper = angles[min(best + 1, grid_points - 1)]
    ratio = (math.sqrt(5) - 1) / 2
    for _ in range(64):
        left = upper - ratio * (upper - lower)
        right = lower + ratio * (upper - lower)
        if error(left) < error(right):
            upper = right
        else:
            lower = left
    return error((lower + upper) / 2)


def main():
    psi0, psi1 = states.input_fields()
    overlap = states.overlap(psi0, psi1)
    photon_counts = range(1, states.N_MAX + 1)

    with torch.no_grad():
        f0 = fourier_probabilities(psi0).double()
        f1 = fourier_probabilities(psi1).double()

    curves = {
        "helstrom": {str(n): stats.helstrom(overlap, n) for n in photon_counts},
        "individual": {str(n): individual_error(overlap, n) for n in photon_counts},
        "di": {str(n): 0.5 for n in photon_counts},
        "fourier": {str(n): float(stats.bayes_error(f0, f1, n)) for n in photon_counts},
    }
    save_json(OUTPUT / "results/bounds.json", curves)


if __name__ == "__main__":
    main()
