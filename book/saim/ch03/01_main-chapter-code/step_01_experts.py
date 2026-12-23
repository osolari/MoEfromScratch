from pathlib import Path
import sys
import torch
from torch import nn
from moefs_display import sci

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ch02" / "01_main-chapter-code"))
try:
    from step_01_data import encode
    from step_04_model import DenseFFN, DenseLM
finally:
    sys.path.pop(0)


def inputs():
    return torch.tensor([[[1., 0.], [0., 1.]],
                         [[1., 1.], [-1., 1.]]], dtype=torch.float64)


class ExpertMLP(DenseFFN):
    @torch.no_grad()
    def set_example(self, e):
        eye = torch.eye(2, dtype=torch.float64)
        self.gate.weight.copy_(eye)
        self.up.weight.copy_(eye)
        self.down.weight.copy_((e + 1) * eye)


if __name__ == "__main__":
    probe = ExpertMLP(3, 5)
    assert probe.gate.weight.shape == probe.up.weight.shape == (5, 3)
    assert probe.down.weight.shape == (3, 5)
    assert probe(torch.ones(4, 3)).shape == (4, 3)

    bank = nn.ModuleList(ExpertMLP(2, 2) for _ in range(4)).double()
    z = inputs()[0, 0]
    for e, expert in enumerate(bank):
        expert.set_example(e)
        out = expert(z)
        assert out.shape == z.shape
        print(f"Expert {e}  {sci(out)}")
    assert sum(p.numel() for p in bank.parameters()) == 48
    assert len({m.down.weight.data_ptr() for m in bank}) == 4
