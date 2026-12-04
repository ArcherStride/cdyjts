# free signals: https://194-242-56-10.sslip.io/m/gh
import torch

from core import stats
from core.io import save_json

from . import OUTPUT, states


def direct_imaging(fields, derivatives) -> float:
    fields, derivatives = fields.reshape(2, -1), derivatives.reshape(2, -1)
    probabilities = fields.abs().square().mean(0)
    derivative_probabilities = (fields.conj() * derivatives).real.sum(0)
    total = probabilities.sum()
    return float(stats.fisher(probabilities / total, derivative_probabilities / total))


def main():
    curves = {"qfi": [], "di": []}
    for ratio in states.ratios(states.N_EVAL).tolist():
        fields, derivatives = states.source_fields(torch.tensor([ratio * states.SIGMA]))
        curves["qfi"].append({"ratio": ratio, "fisher": states.QFI})
        curves["di"].append({"ratio": ratio, "fisher": direct_imaging(fields, derivatives)})

    save_json(OUTPUT / "results/bounds.json", curves)


if __name__ == "__main__":
    main()
