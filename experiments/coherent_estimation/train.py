# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import math

import torch
from torch.utils.checkpoint import checkpoint

from core import stats, train
from core.io import load_json, save_json, write_jsonl
from core.optic import SAMPLE_SPACING, Diffractive, detection_bins

from . import OUTPUT, states

STEPS = {
    1: 10_000,
    2: 1000,
    3: 1000,
    5: 1000,
    10: 1000,
    20: 1000,
    30: 1000,
    50: 1000,
    100: 1000,
    200: 500,
    300: 500,
    500: 500,
    1000: 150,
}
SHOTS_PER_NODE = 10_000
EVAL_EVERY = 10
NODE_CHUNK = 16


def quantum_fisher_information(fields) -> float:
    """QFI = 4 Var(G) for the defocus phase generator G."""
    phase_generator = states.radius_squared().to(fields.device) / (4 * states.SIGMA**2)
    weights = fields.abs().square().to(torch.float64) * SAMPLE_SPACING**2
    return float(4 * ((weights * phase_generator.square()).sum() - (weights * phase_generator).sum() ** 2))


def probabilities_with_derivatives(optic, fields, derivatives):
    """Return (p, dp/dtheta), including the no-click outcome."""
    propagated = optic.propagate(torch.cat([fields, derivatives]))
    node_count = propagated.shape[0] // 2
    probabilities = detection_bins(propagated[:node_count].abs().square())
    derivative_probabilities = detection_bins(2 * (propagated[node_count:].conj() * propagated[:node_count]).real)
    lost = (1.0 - probabilities.sum(-1, keepdim=True)).clamp(min=0)
    return torch.cat([probabilities, lost], -1), torch.cat(
        [derivative_probabilities, -derivative_probabilities.sum(-1, keepdim=True)], -1
    )


def train_fisher(device):
    layers = states.LAYERS
    optic = Diffractive(layers, states.PLATE_SPACING, symmetry=states.SYMMETRY).to(device)
    nodes = states.thetas(dtype=torch.float32).to(device)
    quantum_fisher = quantum_fisher_information(states.input_fields(nodes[:1])[0])

    def fisher_chunk(batch):
        fields, derivatives = states.fields_with_derivatives(batch)
        probabilities, derivative_probabilities = probabilities_with_derivatives(optic, fields, derivatives)
        fisher = stats.fisher(probabilities, derivative_probabilities)
        return -(fisher / quantum_fisher).sum(), probabilities[:, -1].sum()

    def objective():
        total_objective = total_lost = 0.0
        for batch in nodes.split(NODE_CHUNK):
            chunk_objective, chunk_lost = (
                checkpoint(fisher_chunk, batch, use_reentrant=False) if torch.is_grad_enabled() else fisher_chunk(batch)
            )
            total_objective, total_lost = total_objective + chunk_objective, total_lost + chunk_lost
        return total_objective / nodes.numel(), total_lost / nodes.numel()

    train.optimize(
        optic,
        objective,
        OUTPUT / f"results/history_L{layers}_fisher.jsonl",
        evaluate_every=EVAL_EVERY,
    )
    return optic


def probability_table(optic, nodes):
    """p[theta, outcome], including no-click."""

    def probabilities(batch):
        return optic.probabilities(states.input_fields(batch))

    return torch.cat(
        [
            checkpoint(probabilities, batch, use_reentrant=False) if torch.is_grad_enabled() else probabilities(batch)
            for batch in nodes.split(NODE_CHUNK)
        ]
    )


def exact_mse(probabilities, nodes, weights):
    """Exact single-photon Bayes MSE and mean power lost."""
    outcome_probability = (weights[:, None] * probabilities).sum(0)
    theta_probability = (weights[:, None] * nodes[:, None] * probabilities).sum(0)
    return (weights * nodes.square()).sum() - (
        theta_probability.square() / outcome_probability.clamp(min=1e-30)
    ).sum(), (weights * probabilities[:, -1]).sum()


@torch.no_grad()
def evaluate(optic, photon_counts):
    """Bayes MSE for each photon budget, and mean power lost."""
    device = next(optic.parameters()).device
    nodes = states.thetas(dtype=torch.float32).to(device)
    probabilities = probability_table(optic, nodes)
    weights = torch.full_like(nodes, 1.0 / nodes.numel())
    errors = [stats.bayes_mse(probabilities, nodes, weights, photons, SHOTS_PER_NODE) for photons in photon_counts]
    return errors, float(probabilities[:, -1].mean())


def train_single_photon(layers: int, reference_mse: float, device):
    """Differentiate the exact single-photon Bayes MSE."""
    optic = Diffractive(layers, states.PLATE_SPACING, symmetry=states.SYMMETRY).to(device)
    nodes = states.thetas(dtype=torch.float32).to(device)
    weights = torch.full_like(nodes, 1.0 / nodes.numel())

    def objective():
        probabilities = probability_table(optic, nodes)
        mse, lost = exact_mse(probabilities, nodes, weights)
        return mse / reference_mse, lost

    train.optimize(optic, objective, OUTPUT / f"results/history_L{layers}_N01.jsonl", steps=STEPS[1])
    return optic


def train_reinforce(photons: int, reference_mse: float, initial_checkpoint, device):
    layers = states.LAYERS
    optic = Diffractive(layers, states.PLATE_SPACING, symmetry=states.SYMMETRY).to(device)
    optic.load(initial_checkpoint)
    nodes = states.thetas(dtype=torch.float32).to(device)
    node_count = nodes.numel()
    optimizer = torch.optim.Adam(optic.parameters(), lr=train.LR)

    best_loss = math.inf
    best_state = None
    steps = STEPS[photons]
    log_path = OUTPUT / f"results/history_L{layers}_N{photons:02d}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                probabilities = probability_table(optic, nodes)
                score_weights = stats.mse_score_weights(probabilities, nodes, photons, SHOTS_PER_NODE)
                score_weights /= reference_mse
                lost = float(probabilities[:, -1].mean())
            penalty_gradient = 2.0 * train.ALPHA * max(0.0, lost - train.TAU)
            for start in range(0, node_count, NODE_CHUNK):
                stop = min(start + NODE_CHUNK, node_count)
                chunk_probabilities = optic.probabilities(states.input_fields(nodes[start:stop]))
                (
                    stats.mse_score_loss(chunk_probabilities, score_weights[start:stop])
                    + penalty_gradient * chunk_probabilities[:, -1].sum() / node_count
                ).backward()
            optimizer.step()

            if step % EVAL_EVERY == 0 or step == steps - 1:
                errors, evaluation_lost = evaluate(optic, (photons,))
                mse = errors[0]
                loss = mse / reference_mse + train.ALPHA * max(0.0, evaluation_lost - train.TAU) ** 2
                if not math.isfinite(loss) or not math.isfinite(evaluation_lost):
                    raise FloatingPointError(f"non-finite evaluation at step {step}")
                if loss < best_loss:
                    best_loss = loss
                    best_state = {name: value.detach().clone() for name, value in optic.state_dict().items()}
                write_jsonl(
                    log,
                    {
                        "step": step,
                        "loss": loss,
                        "obj": mse / reference_mse,
                        "mse": mse,
                        "power_lost": evaluation_lost,
                    },
                )

    optic.load_state_dict(best_state)
    return optic


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    individual_bounds = load_json(OUTPUT / "results/bounds.json")["individual"]
    (OUTPUT / "optics").mkdir(parents=True, exist_ok=True)
    results, previous_checkpoint = {}, None

    experiments = [(states.LAYERS, photons) for photons in states.NS] + [
        (layers, 1) for layers in states.DEPTHS if layers != states.LAYERS
    ]
    for layers, photons in experiments:
        reference_mse = individual_bounds[str(photons)]
        name = f"L{layers}_N{photons:02d}"
        optic = (
            train_single_photon(layers, reference_mse, device)
            if photons == 1
            else train_reinforce(photons, reference_mse, previous_checkpoint, device)
        )
        previous_checkpoint = OUTPUT / f"optics/{name}.pt"
        optic.save(previous_checkpoint, {"L": layers, "N": photons})
        evaluate_all_budgets = photons == 1 and layers == states.LAYERS
        errors, lost = evaluate(optic, states.NS if evaluate_all_budgets else (photons,))
        results[name] = {"L": layers, "N": photons, "mc_mse": errors[0], "power_lost": lost}
        if evaluate_all_budgets:
            results[f"{name}_crossN"] = {"N": list(states.NS), "mc_mse": errors}

    fisher_optic = train_fisher(device)
    name = f"L{states.LAYERS}_fisher"
    fisher_optic.save(OUTPUT / f"optics/{name}.pt", {"L": states.LAYERS, "kind": "fisher_meanJ"})
    errors, lost = evaluate(fisher_optic, states.NS)
    results[name] = {"L": states.LAYERS, "N": 1, "mc_mse": errors[0], "power_lost": lost}
    results[f"{name}_crossN"] = {"N": list(states.NS), "mc_mse": errors}
    save_json(OUTPUT / "results/learned.json", results)


if __name__ == "__main__":
    main()
