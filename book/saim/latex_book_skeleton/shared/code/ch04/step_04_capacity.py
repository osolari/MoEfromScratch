from fractions import Fraction
import math
import torch
from torch import nn
from step_01_top1 import ExpertMLP, Top1Router, probe
from step_02_buckets import buckets
from step_03_dispatch import dispatch, make_bank


def capacity(n, experts, factor):
    if any(type(v) is not int or v < 1 for v in (n, experts)):
        raise ValueError("Expected positive integer sizes")
    if type(factor) not in (int, float) or factor <= 0 or (
            type(factor) is float and not math.isfinite(factor)):
        raise ValueError("Expected a finite positive factor")
    return math.ceil(Fraction(str(factor)) * n / experts)


def admit(mask, c):
    if mask.ndim != 2 or not mask.numel() or mask.dtype != torch.bool:
        raise ValueError("Expected a nonempty Boolean mask")
    if not (mask.sum(1) == 1).all():
        raise ValueError("Each token must request one expert")
    if c is not None and (type(c) is not int or c < 1):
        raise ValueError("Expected positive integer capacity or None")
    ranks = mask.cumsum(dim=0) - 1
    slots = ranks[mask]
    keep = slots < c if c is not None else slots >= 0
    return slots, keep


class Top1MoELayer(nn.Module):
    def __init__(self, width, hidden, experts=4):
        super().__init__()
        if any(type(v) is not int or v < 1
               for v in (width, hidden, experts)):
            raise ValueError("Invalid layer dimensions")
        self.router = Top1Router(width, experts)
        self.experts = nn.ModuleList(
            ExpertMLP(width, hidden) for _ in range(experts))

    def forward(self, z, c=None, unit=False):
        choice = self.router(z)
        mask, groups = buckets(choice.ids, len(self.experts))
        _, keep = admit(mask, c)
        active = tuple(rows[keep[rows]] for rows in groups)
        p = choice.gates
        gates = p / p if unit else p
        f = dispatch(z, self.experts, active, gates)
        return f, choice, keep


def fixture():
    layer = Top1MoELayer(2, 2).double()
    layer.router.set_example()
    layer.experts = make_bank()
    return layer


if __name__ == "__main__":
    layer, z = fixture(), probe()
    c = capacity(6, 4, 1.0)
    full, _, _ = layer(z)
    limited, route, keep = layer(z, c)
    assert keep.tolist() == [True] * 5 + [False]
    torch.testing.assert_close(limited[0, keep], full[0, keep])
    assert limited[0, ~keep].count_nonzero() == 0
    accepted = route.ids[keep].bincount(minlength=4)
    print("Capacity:", c, "  Accepted:", accepted.tolist())
    print("Dropped rows:", (~keep).nonzero().flatten().tolist())
