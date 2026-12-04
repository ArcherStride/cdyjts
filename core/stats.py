# free signals: https://194-242-56-10.sslip.io/m/gh
import math

import torch
from torch import Tensor
from torch.nn.functional import embedding_bag

_FLOOR = 1e-30
RECORD_BATCH = 2048


def helstrom(overlap: float, photons: int) -> float:
    """Equal-prior Helstrom error for two pure states."""
    squared_overlap = overlap ** (2 * photons)
    return 0.5 * squared_overlap / (1 + math.sqrt(max(0.0, 1 - squared_overlap)))


def _bin_llr(log_ratio: Tensor, bins: int):
    lower, upper = log_ratio.min().detach() - 0.5, log_ratio.max().detach() + 0.5
    position = (log_ratio - lower) / ((upper - lower) / (bins - 1))
    index = position.detach().floor().long().clamp(0, bins - 2)
    return index, position - index


def bayes_error(p0: Tensor, p1: Tensor, photons: int, bins: int = 4096):
    """Equal-prior error for independent detections."""
    if photons == 1:
        return 0.5 * torch.minimum(p0, p1).sum()

    p0, p1 = p0.double(), p1.double()
    lo, frac = _bin_llr(((p0 + _FLOOR) / (p1 + _FLOOR)).log(), bins)
    q0 = p0.new_zeros(bins).scatter_add(0, lo, p0 * (1 - frac)).scatter_add(0, lo + 1, p0 * frac)
    q1 = p1.new_zeros(bins).scatter_add(0, lo, p1 * (1 - frac)).scatter_add(0, lo + 1, p1 * frac)
    s0 = torch.fft.irfft(torch.fft.rfft(q0, n=bins * photons) ** photons, n=bins * photons).clamp(min=0)
    s1 = torch.fft.irfft(torch.fft.rfft(q1, n=bins * photons) ** photons, n=bins * photons).clamp(min=0)
    return 0.5 * torch.minimum(s0, s1).sum()


def chernoff(p0: Tensor, p1: Tensor, grid_points: int = 200) -> Tensor:
    """Chernoff exponent over a uniform grid of 0 < t < 1."""
    p0, p1 = p0.double(), p1.double()
    normalized0 = (p0 / p0.sum()).clamp(min=1e-300)
    normalized1 = (p1 / p1.sum()).clamp(min=1e-300)
    t = torch.linspace(0, 1, grid_points + 2, dtype=torch.float64, device=p0.device)[1:-1]
    log_overlap = torch.logsumexp(
        t[:, None] * normalized0.log()[None] + (1 - t[:, None]) * normalized1.log()[None], dim=1
    )
    return -log_overlap.min()


def fisher(p: Tensor, dp: Tensor, tol: float = 1e-9) -> Tensor:
    """J = sum_m (dp/dtheta)^2 / p, excluding probabilities below a relative cutoff."""
    keep = p > tol * p.max(dim=-1, keepdim=True).values
    safe = torch.where(keep, p, torch.ones_like(p))
    return torch.where(keep, dp.square() / safe, torch.zeros_like(p)).sum(-1)


def _posterior_mean(logp: Tensor, thetas: Tensor, weights: Tensor | None) -> Tensor:
    if weights is not None:
        logp = logp + weights.log()[None, :]
    posterior = torch.softmax(logp, dim=-1)
    return (posterior * thetas[None, :]).sum(-1)


def _mse_records(p, thetas, weights, photons, shots, batch_size):
    logp = p.clamp(min=_FLOOR).log()
    for k in range(thetas.numel()):
        log_ratios = (logp - logp[k]).T.contiguous()
        for start in range(0, shots, batch_size):
            count = min(batch_size, shots - start)
            outcomes = torch.multinomial(p[k], count * photons, replacement=True).reshape(count, photons)
            if p.shape[1] <= 16 * photons:
                counts = p.new_zeros((count, p.shape[1]))
                counts.scatter_add_(1, outcomes, torch.ones_like(outcomes, dtype=p.dtype))
                log_likelihood = counts @ log_ratios
            else:
                # Avoid a (records, photons, theta) tensor for large detectors.
                log_likelihood = embedding_bag(outcomes, log_ratios, mode="sum")
            estimate = _posterior_mean(log_likelihood, thetas, weights)
            yield k, outcomes, (estimate - thetas[k]).square().double()


@torch.no_grad()
def mse_score_weights(p, thetas, photons, shots):
    """Uniform-prior REINFORCE weights: grad MSE = sum(weights * grad log p). Shots are per theta."""
    coefficients = torch.zeros_like(p, dtype=torch.float64)
    for k, outcomes, squared_error in _mse_records(p, thetas, None, photons, shots, RECORD_BATCH):
        coefficients[k].scatter_add_(0, outcomes.flatten(), squared_error[:, None].expand_as(outcomes).reshape(-1))
    return coefficients / (thetas.numel() * shots)


def mse_score_loss(p, coefficients):
    """Surrogate whose gradient is the sampled MSE gradient."""
    return (coefficients * p.clamp(min=_FLOOR).log()).sum()


@torch.no_grad()
def bayes_mse(p: Tensor, thetas: Tensor, weights: Tensor, photons: int, shots: int) -> float:
    """Evaluation-only Bayes MSE; `shots` records per prior node."""
    total = torch.zeros((), dtype=torch.float64, device=p.device)
    records_per_chunk = max(1, 200_000 // photons)
    for k, _, squared_error in _mse_records(p, thetas, weights, photons, shots, records_per_chunk):
        total += squared_error.sum() * weights[k]
    mse = float(total / shots)
    if not math.isfinite(mse):
        raise FloatingPointError("non-finite MSE evaluation")
    return mse
