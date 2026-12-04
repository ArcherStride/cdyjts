# free signals: https://194-242-56-10.sslip.io/m/gh
import torch

from core import stats
from core.io import save_json
from core.optic import detection_bins

from . import OUTPUT, states

NODE_CHUNK = 48
SEPARABLE_STEPS = 2_000
SHOTS_PER_NODE = 10_000


def personick(gram: torch.Tensor, nodes: torch.Tensor, weights: torch.Tensor, photons: int) -> float:
    """Collective Bayes MSE; the Gram matrix of n copies is gram**n, elementwise."""
    nodes, weights = nodes.double(), weights.double()
    weighted_gram = gram.cdouble() ** photons * weights.sqrt()[:, None] * weights.sqrt()[None, :]
    eigenvalues, eigenvectors = torch.linalg.eigh((weighted_gram + weighted_gram.H) / 2)
    keep = eigenvalues > eigenvalues.max() * 1e-12
    eigenvalues = eigenvalues[keep]
    coordinates = eigenvectors[:, keep] * eigenvalues.sqrt()
    first_moment = coordinates.H @ (nodes[:, None] * coordinates)
    denominator = eigenvalues[:, None] + eigenvalues[None, :]
    return float((weights * nodes.square()).sum() - (2 * first_moment.abs().square() / denominator).sum())


def separable(photons, nodes, vectors):
    """Return the selected unitary and its MSE on fresh samples."""
    outcome_count = vectors.shape[1]
    weights = torch.full_like(nodes, 1.0 / nodes.numel())

    parameters = 0.1 * torch.randn(outcome_count, outcome_count, dtype=vectors.dtype, device=vectors.device)
    parameters.requires_grad_()
    optimizer = torch.optim.Adam([parameters], lr=0.05)

    def probabilities():
        p = (vectors @ torch.linalg.qr(parameters).Q).abs().square()
        return p / p.sum(1, keepdim=True)

    @torch.no_grad()
    def evaluate():
        return stats.bayes_mse(probabilities(), nodes, weights, photons, SHOTS_PER_NODE)

    best_mse = evaluate()
    best_parameters = parameters.detach().clone()
    for step in range(SEPARABLE_STEPS):
        optimizer.zero_grad()
        p = probabilities()
        coefficients = stats.mse_score_weights(p, nodes, photons, SHOTS_PER_NODE)
        stats.mse_score_loss(p, coefficients).backward()
        optimizer.step()
        if (step + 1) % 25 == 0 or step == SEPARABLE_STEPS - 1:
            mse = evaluate()
            if mse < best_mse:
                best_mse = mse
                best_parameters = parameters.detach().clone()
    with torch.no_grad():
        parameters.copy_(best_parameters)
        unitary = torch.linalg.qr(parameters).Q.H
        mse = evaluate()
    return unitary, mse


def fourier_probabilities(nodes):
    """Binned Fourier probabilities, shaped (nodes, outcomes)."""
    rows = []
    for batch in nodes.split(NODE_CHUNK):
        fields = torch.fft.fft2(states.input_fields(batch), norm="ortho")
        rows.append(detection_bins(fields.abs().square()))
    return torch.cat(rows)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nodes = states.thetas().to(device)
    weights = torch.full_like(nodes, 1.0 / nodes.numel())
    gram = states.gram(nodes)
    collective = {str(photons): personick(gram, nodes, weights, photons) for photons in states.NS}
    prior_variance = float(nodes.square().mean() - nodes.mean() ** 2)
    eigenvalues, eigenvectors = torch.linalg.eigh((gram + gram.H) / 2)
    vectors = (eigenvectors * eigenvalues.clamp(min=0).sqrt()).conj().cfloat()
    nodes, weights = nodes.float(), weights.float()
    separable_mse = {"1": collective["1"]}
    checkpoints = OUTPUT / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    for photons in states.NS[1:]:
        unitary, mse = separable(photons, nodes, vectors)
        separable_mse[str(photons)] = mse
        torch.save(
            {"nodes": nodes.cpu(), "vectors": vectors.cpu(), "unitary": unitary.cpu(), "photons": photons, "mse": mse},
            checkpoints / f"separable_N{photons}.pt",
        )

    fourier = fourier_probabilities(nodes)
    curves = {
        "di": {str(photons): prior_variance for photons in states.NS},
        "collective": collective,
        "fourier": {
            str(photons): stats.bayes_mse(fourier, nodes, weights, photons, SHOTS_PER_NODE) for photons in states.NS
        },
        "individual": separable_mse,
    }
    save_json(OUTPUT / "results/bounds.json", curves)


if __name__ == "__main__":
    main()
