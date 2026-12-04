# free signals: https://194-242-56-10.sslip.io/m/gh
import torch

from core import stats, train
from core.io import load_json, save_json
from core.optic import Diffractive

from . import OUTPUT, states


def train_blur(layers, sigma_b, xi_q, device):
    name = f"L{layers}_sb{int(sigma_b):02d}"
    mixtures = []
    for image in states.load_digits():
        modes, weights = states.source_modes(image, sigma_b)
        mixtures.append((modes.to(device), weights.to(device)))
    optic = Diffractive(layers, states.plate_spacing(sigma_b)).to(device)

    def objective():
        p0, p1 = [states.mixture_probabilities(optic.probabilities, modes, weights) for modes, weights in mixtures]
        lost = (p0[..., -1] + p1[..., -1]) / 2
        return -stats.chernoff(p0, p1) / xi_q, lost

    obj, lost = train.optimize(
        optic,
        objective,
        OUTPUT / f"results/history_{name}.jsonl",
    )
    xi = -obj * xi_q
    optic.save(OUTPUT / f"optics/{name}.pt", {"L": layers, "sigma_b": sigma_b})
    return {"xi": xi, "xi_over_xiQ": -obj, "power_lost": lost, "sigma_b": sigma_b, "L": layers}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bounds = load_json(OUTPUT / "results/bounds.json")
    (OUTPUT / "optics").mkdir(parents=True, exist_ok=True)
    results = {}

    for sigma_b in states.SIGMAS:
        name = f"L{states.LAYERS}_sb{int(sigma_b):02d}"
        results[name] = train_blur(states.LAYERS, sigma_b, bounds["xi_q"][str(sigma_b)], device)
    for layers in states.INSET_LAYERS:
        name = f"L{layers}_sb{int(states.INSET_SIGMA):02d}"
        results[name] = train_blur(
            layers,
            states.INSET_SIGMA,
            bounds["xi_q"][str(states.INSET_SIGMA)],
            device,
        )

    save_json(OUTPUT / "results/learned.json", results)


if __name__ == "__main__":
    main()
