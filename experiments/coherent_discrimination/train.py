# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import math

import torch

from core import stats, train
from core.io import load_json, save_json
from core.optic import Diffractive

from . import OUTPUT, states

CHERNOFF_LR = 0.005


def train_chernoff(psi0, psi1):
    name = f"L{states.LAYERS}_chernoff"
    checkpoint = OUTPUT / f"optics/L{states.LAYERS}_N{states.N_MAX:02d}.pt"
    optic = Diffractive(states.LAYERS, states.PLATE_SPACING).to(psi0.device).load(checkpoint)
    xi_q = -math.log(states.overlap(psi0, psi1) ** 2)

    def objective():
        d0, d1 = optic.probabilities(psi0), optic.probabilities(psi1)
        return -stats.chernoff(d0, d1) / xi_q, (d0[-1] + d1[-1]) / 2

    train.optimize(
        optic,
        objective,
        OUTPUT / f"results/history_{name}.jsonl",
        learning_rate=CHERNOFF_LR,
    )
    return optic


def train_budget(layers, photons, psi0, psi1, reference_error):
    name = f"L{layers}_N{photons:02d}"
    optic = Diffractive(layers, states.PLATE_SPACING).to(psi0.device)

    def objective():
        p0, p1 = optic.probabilities(psi0), optic.probabilities(psi1)
        error = stats.bayes_error(p0, p1, photons)
        return error / reference_error, (p0[-1] + p1[-1]) / 2

    train.optimize(
        optic,
        objective,
        OUTPUT / f"results/history_{name}.jsonl",
    )
    optic.save(OUTPUT / f"optics/{name}.pt", {"L": layers, "N": photons})
    return optic


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    psi0, psi1 = states.input_fields(device)
    bounds = load_json(OUTPUT / "results/bounds.json")
    (OUTPUT / "optics").mkdir(parents=True, exist_ok=True)

    results, photon_counts = {}, list(range(1, states.N_MAX + 1))
    experiments = [(states.LAYERS, n) for n in photon_counts] + [(layers, 1) for layers in states.INSET_DEPTHS]
    for layers, n in experiments:
        name = f"L{layers}_N{n:02d}"
        optic = train_budget(layers, n, psi0, psi1, bounds["individual"][str(n)])
        with torch.no_grad():
            p0 = optic.probabilities(psi0).double()
            p1 = optic.probabilities(psi1).double()
        error = float(stats.bayes_error(p0, p1, n))
        lost = float((p0[-1] + p1[-1]) / 2)
        results[name] = {"p_err": error, "power_lost": lost, "N": n, "L": layers}
        if layers == states.LAYERS and n == 1:
            errors = [error] + [float(stats.bayes_error(p0, p1, m)) for m in photon_counts[1:]]
            results[f"L{states.LAYERS}_N01_crossN"] = {"N": photon_counts, "p_err": errors}

    chernoff_optic = train_chernoff(psi0, psi1)
    name = f"L{states.LAYERS}_chernoff"
    chernoff_optic.save(OUTPUT / f"optics/{name}.pt", {"L": states.LAYERS, "kind": "chernoff"})
    with torch.no_grad():
        p0 = chernoff_optic.probabilities(psi0).double()
        p1 = chernoff_optic.probabilities(psi1).double()
    lost = float((p0[-1] + p1[-1]) / 2)
    errors = [float(stats.bayes_error(p0, p1, n)) for n in photon_counts]
    results[name] = {"p_err": errors[0], "power_lost": lost, "N": 1, "L": states.LAYERS}
    results[f"{name}_crossN"] = {"N": photon_counts, "p_err": errors}

    save_json(OUTPUT / "results/learned.json", results)


if __name__ == "__main__":
    main()
