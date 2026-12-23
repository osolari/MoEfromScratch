import torch
from step_01_paths import example, make_bank, sci
from step_02_gates import route


def admit(ids, experts, c=None):
    if type(experts) is not int or experts < 1:
        raise ValueError("Expected a positive expert count")
    if c is not None and (type(c) is not int or c < 1):
        raise ValueError("Expected a positive capacity or None")
    if ids.ndim != 2 or not ids.numel() or ids.dtype != torch.long:
        raise ValueError("Expected a nonempty matrix of long IDs")
    if ((ids < 0) | (ids >= experts)).any():
        raise ValueError("Expert outside bank")
    ordered = ids.sort(1).values
    if (ordered[:, 1:] == ordered[:, :-1]).any():
        raise ValueError("Repeated expert in one token")

    keep = torch.zeros_like(ids, dtype=torch.bool)
    for e in range(experts):
        n, j = (ids == e).nonzero(as_tuple=True)
        keep[n[:c], j[:c]] = True
    return keep


def combine(z, bank, ids, w, keep):
    x = z.flatten(0, 1)
    if ids.shape != w.shape or keep.shape != ids.shape:
        raise ValueError("Path shapes must agree")
    if x.size(0) != ids.size(0) or keep.dtype != torch.bool:
        raise ValueError("Check token count and mask dtype")
    out = torch.zeros_like(x)
    for e, expert in enumerate(bank):
        n, j = ((ids == e) & keep).nonzero(as_tuple=True)
        if not n.numel():
            continue
        values = expert(x.index_select(0, n))
        weight = w[n, j].to(values.dtype).unsqueeze(1)
        out = out.index_add(0, n, weight * values)
    return out.reshape_as(z)


def token_loop(z, bank, ids, w, keep):
    rows = []
    for n, x in enumerate(z.flatten(0, 1)):
        y = torch.zeros_like(x)
        for j, e in enumerate(ids[n].tolist()):
            if keep[n, j]:
                y = y + w[n, j].to(x.dtype) * bank[e](x)
        rows.append(y)
    return torch.stack(rows).reshape_as(z)


if __name__ == "__main__":
    z, a = example()
    ids, w = route(a)
    bank = make_bank()
    for c in (None, 2, 1):
        keep = admit(ids, len(bank), c)
        y = combine(z, bank, ids, w, keep)
        ref = token_loop(z, bank, ids, w, keep)
        torch.testing.assert_close(y, ref, rtol=0, atol=1e-12)
        print("Capacity", c, "paths", keep.sum(1).tolist(),
              "last row", sci(y[0, -1], 4))
    full = admit(ids, len(bank))
    swapped = combine(z, bank, ids, w.flip(1), full)
    print("Swapped first row:", sci(swapped[0, 0], 5))
