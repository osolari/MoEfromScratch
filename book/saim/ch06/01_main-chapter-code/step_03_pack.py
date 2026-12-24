from fractions import Fraction
import math
from typing import NamedTuple
import torch
from step_01_requests import example
from step_02_groups import group


def capacity(t, k, experts, factor):
    if any(type(v) is not int or v < 1 for v in (t, k, experts)):
        raise ValueError("Expected positive integer dimensions")
    if k > experts or type(factor) not in (int, float):
        raise ValueError("Invalid fanout or factor")
    if factor <= 0 or (isinstance(factor, float)
                       and not math.isfinite(factor)):
        raise ValueError("Expected a finite positive factor")
    return math.ceil(Fraction(str(factor)) * t * k / experts)


class Plan(NamedTuple):
    r: torch.Tensor
    addr: torch.Tensor
    keep: torch.Tensor
    layout: tuple[int, int, int, int]  # B, T, E, c


def plan(ids, batch, experts, c):
    if type(c) is not int or c < 1:
        raise ValueError("Expected a positive integer capacity")
    order, counts, rank = group(ids, batch, experts)
    valid = rank < c
    r = order[valid]
    t = ids.size(0) // batch
    b = (r // ids.size(1)) // t
    g = b * experts + ids.flatten()[r]
    addr = g * c + rank[valid]
    keep = torch.zeros_like(ids.flatten(), dtype=torch.bool)
    keep[r] = True
    return Plan(r, addr, keep.reshape_as(ids), (batch, t, experts, c))


def pack(z, plan, experts, c):
    b, t, d = z.shape
    if (b, t, experts, c) != plan.layout:
        raise ValueError("Input layout disagrees with the plan")
    n = plan.r // plan.keep.size(1)
    selected = z.reshape(b*t, d).index_select(0, n)
    slots = z.new_zeros((b*experts*c, d))
    slots = slots.index_copy(0, plan.addr, selected)
    return slots.reshape(b, experts, c, d)


if __name__ == "__main__":
    z, ids, w = example()
    p = plan(ids, len(z), 4, 1)
    print("Requests", p.r.tolist())
    print("Slots", p.addr.tolist())
    print("Paths", p.keep.sum(1).tolist())
    print("Packed shape", tuple(pack(z, p, 4, 1).shape))

    loads = torch.tensor([10, 6, 5, 3])
    for factor in (1, 1.25):
        c = capacity(12, 2, 4, factor)
        kept = loads.clamp_max(c).sum().item()
        print("c", c, "dropped", 24-kept, "unused", 4*c-kept)
