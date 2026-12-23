import math
import torch
from step_01_cost import choose, demand, sci
from step_02_state import RouterBiasState, build


def direction(counts):
    if counts.ndim != 1 or counts.dtype != torch.long:
        raise ValueError("Expected a vector of integer counts")
    limit = torch.iinfo(torch.long).max // max(1, counts.numel())
    if (counts > limit).any():
        raise ValueError("Count too large for integer product")
    if (counts < 0).any() or counts.sum() <= 0:
        raise ValueError("Need positive total demand")
    return (counts.sum() - counts.numel()*counts).sign()


@torch.no_grad()
def update_router_bias(state, counts, gamma):
    layer = state.layer
    if not layer.training:
        raise RuntimeError("No feedback during evaluation")
    if type(gamma) not in (int, float):
        raise ValueError("Expected a scalar step size")
    if not math.isfinite(gamma) or gamma < 0:
        raise ValueError("Invalid step size")
    bias = layer.bias
    if counts.shape != bias.shape:
        raise ValueError("One count per expert")
    change = direction(counts).to(bias)
    candidate = bias + gamma*change
    if not candidate.isfinite().all():
        raise ValueError("Nonfinite bias")
    bias.copy_(candidate)


def cycle():
    s = torch.tensor([[.51, .49]], dtype=torch.float64)
    logits = s.logit().repeat(2, 1)
    bias = s.new_zeros(2)
    for _ in range(3):
        ids, _ = choose(logits, bias, 1)
        counts = demand(ids, 2)
        yield bias.clone(), counts
        bias = bias + .02*direction(counts).to(bias)


if __name__ == "__main__":
    model = build().train()
    layer = model.blocks[-1].ffn
    state = RouterBiasState(layer)
    ids = torch.tensor([0]*8 + [1, 1, 2, 3])[:, None]
    counts = demand(ids, 4)
    update_router_bias(state, counts, .02)
    print("Requests", counts.tolist())
    print("Bias", sci(state.snapshot(), 2))
    for bias, counts in cycle():
        print("Before", sci(bias, 2), "counts", counts.tolist())
