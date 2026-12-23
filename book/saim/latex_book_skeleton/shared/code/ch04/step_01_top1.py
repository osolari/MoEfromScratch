from pathlib import Path
import sys
from typing import NamedTuple
import torch
from moefs_display import sci

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ch03" / "01_main-chapter-code"))
try:
    from step_01_experts import ExpertMLP, DenseLM, inputs
    from step_02_router import Router
finally:
    sys.path.pop(0)


def probe():
    first = inputs().reshape(1, 4, 2)
    extra = first.new_tensor([[[2, 0], [0, 2]]])
    return torch.cat((first, extra), dim=1)


class Choice(NamedTuple):
    ids: torch.Tensor
    gates: torch.Tensor
    probs: torch.Tensor


def choose(logits):
    if logits.ndim != 2 or not logits.numel():
        raise ValueError("Expected nonempty (N,E)")
    if not logits.is_floating_point() or not torch.isfinite(
            logits).all():
        raise ValueError("Expected finite floating-point logits")
    ids = logits.argmax(dim=1)
    probs = logits.softmax(dim=1)
    gates = probs.gather(1, ids[:, None]).squeeze(1)
    return Choice(ids, gates, probs)


class Top1Router(Router):
    def forward(self, z):
        if z.ndim != 3 or not z.numel():
            raise ValueError("Expected nonempty (B,T,D)")
        if z.size(-1) != self.proj.in_features:
            raise ValueError("Wrong feature width")
        return choose(self.proj(z.flatten(0, 1)))


def example():
    router = Top1Router(2, 4).double()
    router.set_example()
    return router(probe())


if __name__ == "__main__":
    route = example()
    assert route.ids.tolist() == [0, 1, 2, 1, 0, 1]
    assert route.gates.shape == (6,)
    print("IDs:", route.ids.tolist())
    print("Gates:", sci(route.gates, 4))
    x = probe()[0, 0, 0]
    logits = x.new_tensor([[2, -1, 1, -2]], requires_grad=True)
    p = choose(logits).gates[0]
    u = x.sigmoid()
    for gate in (p, p / p):
        grad, = torch.autograd.grad(gate * u, logits,
                                    retain_graph=True)
        print("Logit derivatives:", sci(grad[0], 4))
