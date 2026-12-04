import torch

from core.io import save_json
from core.optic import direct_imaging
from core.stats import helstrom

from . import OUTPUT, states


def main():
    psi1, psi2 = states.input_fields()
    ov = states.overlap(psi1, psi2)
    hel = helstrom(ov, 1)

    with torch.no_grad():
        p1, p2 = direct_imaging(psi1), direct_imaging(psi2)
    di_err = float(0.5 * torch.minimum(p1, p2).sum())

    out = {"helstrom": hel, "di": di_err}
    save_json(OUTPUT / "results/bounds.json", out)


if __name__ == "__main__":
    main()
