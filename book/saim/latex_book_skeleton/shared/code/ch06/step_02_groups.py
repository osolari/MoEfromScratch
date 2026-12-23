from typing import NamedTuple
import torch
from step_01_requests import example, requests


class Groups(NamedTuple):
    order: torch.Tensor
    counts: torch.Tensor
    rank: torch.Tensor


def group(ids, batch, experts):
    g = requests(ids, batch, experts)
    order = g.argsort(stable=True)
    counts = g.bincount(minlength=batch*experts)
    start = counts.cumsum(0) - counts
    position = torch.arange(g.numel(), device=g.device)
    rank = position - start[g[order]]
    return Groups(order, counts, rank)


if __name__ == "__main__":
    z, ids, w = example()
    order, counts, rank = group(ids, len(z), 4)
    print("Order", order.tolist())
    print("Counts", counts.tolist())
    print("Ranks", rank.tolist())

    inverse = order.argsort()
    r = torch.arange(ids.numel())
    assert torch.equal(order[inverse], r)
    assert torch.equal(w.flatten()[order][inverse], w.flatten())
    print("Inverse", inverse.tolist())
