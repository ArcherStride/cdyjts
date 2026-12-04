# free signals: https://194-242-56-10.sslip.io/m/gh
import torch
from torch.utils.checkpoint import checkpoint

from core import stats, train
from core.io import save_json
from core.optic import Diffractive, detection_bins

from . import OUTPUT, states

NODE_CHUNK = 16
TRANSMISSION_MODES = 4


def probabilities_with_derivatives(optic, fields, derivatives):
    """Return (p, dp/ds), including the no-click outcome."""
    stacked = torch.cat([fields, derivatives], dim=1).flatten(0, 1)
    propagated = optic.propagate(stacked).unflatten(0, (fields.shape[0], 4))
    probabilities = detection_bins(propagated[:, :2].abs().square().mean(1))
    # Equal source weights cancel the factor of two in d|U|^2/ds.
    derivative_probabilities = detection_bins((propagated[:, 2:].conj() * propagated[:, :2]).real.sum(1))
    lost = (1.0 - probabilities.sum(-1, keepdim=True)).clamp(min=0)
    return torch.cat([probabilities, lost], -1), torch.cat(
        [derivative_probabilities, -derivative_probabilities.sum(-1, keepdim=True)], -1
    )


@torch.no_grad()
def evaluate(optic):
    device = next(optic.parameters()).device
    ratios = states.ratios(states.N_EVAL)
    fishers, losses = [], []
    for nodes in ratios.split(NODE_CHUNK):
        fields, derivatives = states.source_fields((nodes * states.SIGMA).to(device))
        probabilities, derivative_probabilities = probabilities_with_derivatives(optic, fields, derivatives)
        fishers.extend(stats.fisher(probabilities, derivative_probabilities).tolist())
        losses.extend(probabilities[:, -1].tolist())
    return {"L": optic.layers, "ratios": ratios.tolist(), "fisher": fishers, "power_lost": sum(losses) / len(losses)}


def train_optic(layers: int, device):
    separations = (states.ratios(states.N_TRAIN) * states.SIGMA).clamp(min=states.RATIO_EPS * states.SIGMA)
    fields, derivatives = states.source_fields(separations.to(device))
    optic = Diffractive(layers, states.PLATE_SPACING, symmetry=states.SYMMETRY).to(device)

    def fisher_chunk(fields, derivatives):
        probabilities, derivative_probabilities = probabilities_with_derivatives(optic, fields, derivatives)
        return stats.fisher(probabilities, derivative_probabilities).sum(), probabilities[:, -1].sum()

    def objective():
        total_fisher = total_lost = 0.0
        for fields_chunk, derivatives_chunk in zip(fields.split(NODE_CHUNK), derivatives.split(NODE_CHUNK)):
            fisher, lost = (
                checkpoint(fisher_chunk, fields_chunk, derivatives_chunk, use_reentrant=False)
                if torch.is_grad_enabled()
                else fisher_chunk(fields_chunk, derivatives_chunk)
            )
            total_fisher, total_lost = total_fisher + fisher, total_lost + lost
        return -total_fisher / fields.shape[0] / states.QFI, total_lost / fields.shape[0]

    train.optimize(optic, objective, OUTPUT / f"results/history_L{layers:02d}.jsonl")
    return optic


def transmission(optic, fields):
    """T[i, j] is the power from input mode j assigned to output port i."""
    probabilities = detection_bins(optic.propagate(fields).abs().square())
    lost = (1.0 - probabilities.sum(-1)).clamp(min=0)
    ports = probabilities.argmax(dim=0)
    matrix = torch.stack([probabilities[:, ports == i].sum(-1) for i in range(probabilities.shape[0])])
    return matrix, lost


def train_sorter(modes_per_axis: int, device):
    fields = states.hg_modes([(n, m) for n in range(modes_per_axis) for m in range(modes_per_axis)]).to(device)
    optic = Diffractive(states.MAIN_LAYERS, states.PLATE_SPACING, symmetry=states.SYMMETRY).to(device)

    def objective():
        matrix, lost = transmission(optic, fields)
        return 1.0 - matrix.diagonal().mean(), lost.mean()

    train.optimize(optic, objective, OUTPUT / f"results/history_M{modes_per_axis}.jsonl")
    return optic


@torch.no_grad()
def hg_chain_transmission(optic):
    device = next(optic.parameters()).device
    fields = states.hg_modes([(order, 0) for order in range(TRANSMISSION_MODES)]).to(device)
    matrix, _ = transmission(optic, fields)
    return {"modes": [f"HG_{order}0" for order in range(TRANSMISSION_MODES)], "T": matrix.tolist()}


def main():
    (OUTPUT / "optics").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}

    for layers in states.LAYERS:
        optic = train_optic(layers, device)
        name = f"L{layers:02d}"
        optic.save(OUTPUT / f"optics/{name}.pt", {"L": layers, "kind": "fisher"})
        results[f"optics/{name}"] = evaluate(optic)
        if layers == states.MAIN_LAYERS:
            results[f"transmission/{name}"] = hg_chain_transmission(optic)
        save_json(OUTPUT / "results/learned.json", results)

    for modes_per_axis in states.SORTER_SIZES:
        optic = train_sorter(modes_per_axis, device)
        name = f"M{modes_per_axis}"
        optic.save(
            OUTPUT / f"optics/{name}.pt", {"L": states.MAIN_LAYERS, "kind": "sorter", "num_modes": modes_per_axis}
        )
        results[f"sorters/{name}"] = evaluate(optic)
        if modes_per_axis == max(states.SORTER_SIZES):
            results[f"transmission/{name}"] = hg_chain_transmission(optic)
        save_json(OUTPUT / "results/learned.json", results)


if __name__ == "__main__":
    main()
