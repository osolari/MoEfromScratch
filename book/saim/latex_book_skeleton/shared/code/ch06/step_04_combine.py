import torch
from torch.nn.functional import silu
from step_01_requests import example, make_bank, sci
from step_03_pack import pack, plan


def execute(packed, bank):
    if packed.ndim != 4 or packed.size(1) != len(bank):
        raise ValueError("Expected one slice per expert")
    gate = torch.stack([e.gate.weight.T for e in bank])
    up = torch.stack([e.up.weight.T for e in bank])
    down = torch.stack([e.down.weight.T for e in bank])
    hidden = silu(packed @ gate) * (packed @ up)
    return hidden @ down


def unpack(values, w, plan):
    b, _, experts, c = plan.layout
    if values.ndim != 4 or values.shape[:3] != (b, experts, c):
        raise ValueError("Output layout disagrees with the plan")
    if w.shape != plan.keep.shape:
        raise ValueError("One gate required per request")
    n, k = w.shape
    d = values.size(-1)
    returned = values.reshape(-1, d).index_select(0, plan.addr)
    scale = w.flatten()[plan.r].to(returned.dtype)
    weighted = scale[:, None] * returned
    out = values.new_zeros((n, d))
    return out.index_add(0, plan.r // k, weighted)


def dispatch(z, bank, ids, w, c):
    if z.ndim != 3 or not z.numel():
        raise ValueError("Expected a nonempty (B,T,D) input")
    if not w.is_floating_point() or not torch.isfinite(w).all():
        raise ValueError("Expected finite floating-point gates")
    p = plan(ids, len(z), len(bank), c)
    packed = pack(z, p, len(bank), c)
    values = execute(packed, bank)
    out = unpack(values, w, p)
    return out.reshape_as(z), p.keep


if __name__ == "__main__":
    z, ids, w = example()
    bank = make_bank()
    for c in (1, 2):
        f, keep = dispatch(z, bank, ids, w, c)
        print("c", c, "feature 1", sci(f[:, :, 1], 5))
        print("Row 4", keep[4].tolist(), sci(f[1, 1, 1], 5))
