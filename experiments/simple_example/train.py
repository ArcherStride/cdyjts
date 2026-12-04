# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
import numpy as np
import torch

from core import train
from core.io import save_json
from core.optic import PIXELS, Diffractive, detection_bins
from core.stats import helstrom

from . import OUTPUT, states


def detector_images(optic, psi):
    with torch.no_grad():
        direct = [detection_bins(f.abs().square()).reshape(PIXELS, PIXELS).cpu().numpy() for f in psi]
        learned = [detection_bins(optic.propagate(f).abs().square()).reshape(PIXELS, PIXELS).cpu().numpy() for f in psi]
    return {"di": np.stack(direct), "donn": np.stack(learned)}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    psi1, psi2 = (f.to(device) for f in states.input_fields())
    ov = states.overlap(psi1, psi2)
    hel = helstrom(ov, 1)

    optic = Diffractive(states.LAYERS, states.PLATE_SPACING).to(device)

    def objective():
        d1, d2 = optic.probabilities(psi1), optic.probabilities(psi2)
        perr = 0.5 * torch.minimum(d1, d2).sum()
        return perr / hel, (d1[..., -1] + d2[..., -1]) / 2

    # The figure uses every training step.
    obj, lost = train.optimize(optic, objective, OUTPUT / "results/history.jsonl", evaluate_every=1)

    (OUTPUT / "results").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT / "results/detector.npz", **detector_images(optic, (psi1, psi2)))
    save_json(
        OUTPUT / "results/learned.json",
        {f"L{states.LAYERS}": {"p_err": obj * hel, "power_lost": lost, "ratio_to_helstrom": obj}},
    )


if __name__ == "__main__":
    main()
