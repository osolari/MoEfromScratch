import torch
from torch import nn
from moefs_display import sci
from step_01_top1 import ExpertMLP, example, probe
from step_02_buckets import buckets


def make_bank():
    bank = nn.ModuleList(ExpertMLP(2, 2) for _ in range(4)).double()
    for e, expert in enumerate(bank):
        expert.set_example(e)
    return bank


def dispatch(z, bank, groups, gates):
    x = z.flatten(0, 1)
    if gates.shape != (x.size(0),) or len(groups) != len(bank):
        raise ValueError("Check token and expert axes")
    result = torch.zeros_like(x)
    for expert, rows in zip(bank, groups):
        if rows.numel() == 0:
            continue
        batch = x.index_select(0, rows)
        scale = gates.index_select(0, rows)[:, None]
        values = expert(batch) * scale
        result = result.index_copy(0, rows, values)
    return result.reshape_as(z)


def one_at_a_time(z, bank, route):
    rows = []
    for n, x in enumerate(z.flatten(0, 1)):
        expert = bank[route.ids[n].item()]
        rows.append(expert(x) * route.gates[n])
    return torch.stack(rows).reshape_as(z)


if __name__ == "__main__":
    z, bank, route = probe(), make_bank(), example()
    _, groups = buckets(route.ids, len(bank))
    out = dispatch(z, bank, groups, route.gates)
    reference = one_at_a_time(z, bank, route)
    torch.testing.assert_close(out, reference, rtol=0, atol=1e-12)
    for n, row in enumerate(out[0]):
        print(f"Row {n}  {sci(row, 4)}")
