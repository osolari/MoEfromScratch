from pathlib import Path
import sys
import torch
from torch import nn
from moefs_display import sci

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ch06" / "01_main-chapter-code"))
try:
    from step_01_requests import ExpertMLP, requests, documents
    from step_01_requests import windows, load_dense
    from step_04_combine import dispatch
finally:
    sys.path.pop(0)


class SharedExpertMLP(nn.Module):
    def __init__(self, d, hidden, count):
        super().__init__()
        if any(type(v) is not int or v < 1
               for v in (d, hidden, count)):
            raise ValueError("Invalid shared dimensions")
        self.experts = nn.ModuleList(
            ExpertMLP(d, hidden) for _ in range(count))

    def forward(self, z):
        return sum(expert(z) for expert in self.experts)


def fixture():
    shared = SharedExpertMLP(2, 2, 1).double()
    shared.experts[0].set_example(0)
    z = torch.tensor([[[1., 0.], [0., 1.], [1., 1.]]],
                     dtype=torch.float64)
    return z, shared


if __name__ == "__main__":
    z, shared = fixture()
    out = shared(z)
    print("Shared rows", sci(out[0], 4))
    weight = shared.experts[0].down.weight
    for row in out[0]:
        g, = torch.autograd.grad(row.sum(), weight,
                                 retain_graph=True)
        assert g.norm() > 0
        print("Gradient norm", sci(g.norm(), 5))
