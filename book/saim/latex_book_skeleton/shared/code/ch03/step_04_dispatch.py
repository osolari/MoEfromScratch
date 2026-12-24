import torch
from torch import nn
from moefs_display import sci
from step_01_experts import ExpertMLP, inputs
from step_02_router import Router
from step_03_select import select


class NaiveMoELayer(nn.Module):
    def __init__(self, width, hidden, experts=4, k=2):
        super().__init__()
        if any(type(x) is not int or x < 1
               for x in (width, hidden, experts, k)) or k > experts:
            raise ValueError("Invalid dimensions or K")
        self.k = k
        self.router = Router(width, experts)
        self.experts = nn.ModuleList(
            ExpertMLP(width, hidden) for _ in range(experts))

    def forward(self, z):
        logits, scores = self.router(z)
        route = select(scores, self.k, logits=logits)
        flat = z.reshape(-1, z.size(-1))
        outputs = []
        for n, row in enumerate(flat):
            mix = torch.zeros_like(row)
            for j in range(self.k):
                e = route.ids[n, j].item()
                weight = route.gates[n, j]
                mix = mix + weight * self.experts[e](row)
            outputs.append(mix)
        return torch.stack(outputs).reshape_as(z), route


def fixture(k=2):
    layer = NaiveMoELayer(2, 2, k=k).double()
    layer.router.set_example()
    for e, expert in enumerate(layer.experts):
        expert.set_example(e)
    return layer


def trace_calls(layer, z):
    calls = []

    def record(e):
        def hook(module, args, output):
            calls.append(e)
        return hook

    handles = [m.register_forward_hook(record(e))
               for e, m in enumerate(layer.experts)]
    try:
        f, route = layer(z)
    finally:
        for handle in handles:
            handle.remove()
    return f, route, calls


if __name__ == "__main__":
    z = inputs()
    f, route, calls = trace_calls(fixture(), z)
    assert f.shape == z.shape
    assert calls == route.ids.flatten().tolist()
    counts = route.ids.flatten().bincount(minlength=4)
    assert counts.tolist() == [2, 2, 4, 0]
    expected = f.new_tensor([1.394203126589409, 0.])
    torch.testing.assert_close(f[0, 0], expected, rtol=0, atol=1e-12)
    print("Calls:", calls)
    for n, row in enumerate(f.reshape(-1, 2)):
        print(f"Row {n}  {route.ids[n].tolist()}   {sci(row)}")
