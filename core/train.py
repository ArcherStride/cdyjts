import math
from pathlib import Path

import torch

from .io import write_jsonl

ALPHA = 1000.0
TAU = 0.01
LR = 0.02
STEPS = 10_000


def loss_penalty(power_lost):
    return ALPHA * torch.clamp(power_lost - TAU, min=0.0) ** 2


def optimize(optic, objective, log_path, *, steps=STEPS, learning_rate=LR, evaluate_every=25):
    """Minimize `objective() -> (normalized loss, mean power lost)`; restore the best evaluated state."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if evaluate_every < 1:
        raise ValueError("evaluate_every must be >= 1")
    optimizer = torch.optim.Adam(optic.parameters(), lr=learning_rate)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    best_state, best_loss, best_metrics = None, math.inf, (math.inf, math.inf)
    with log_path.open("w") as logf:
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            obj, power_lost = objective()
            loss = obj + loss_penalty(power_lost)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at step {step}")
            loss.backward()
            optimizer.step()

            if step % evaluate_every == 0 or step == steps - 1:
                with torch.no_grad():
                    obj, power_lost = objective()
                    loss = float(obj + loss_penalty(power_lost))
                if not math.isfinite(loss):
                    raise FloatingPointError(f"non-finite evaluation loss at step {step}")
                obj, power_lost = float(obj), float(power_lost)
                if loss < best_loss:
                    best_loss, best_metrics = loss, (obj, power_lost)
                    best_state = {k: v.detach().clone() for k, v in optic.state_dict().items()}
                write_jsonl(
                    logf,
                    {"step": step, "loss": loss, "obj": obj, "power_lost": power_lost},
                )

    optic.load_state_dict(best_state)
    return best_metrics
