from pathlib import Path
import sys
import torch
from moefs_display import sci

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ch04" / "01_main-chapter-code"))
try:
    from step_01_top1 import ExpertMLP, Router
    from step_03_dispatch import make_bank
    from step_06_decoder import load_dense, documents, windows
finally:
    sys.path.pop(0)


def example():
    z = torch.tensor([[[1., 0.], [0., 1.], [1., 1.], [-1., 1.]]],
                     dtype=torch.float64)
    a = z.new_tensor([[.1, .8, .15, .2], [.6, .1, .4, .2],
                      [.1, .51, .49, .2], [.1, .7, .2, .3]])
    return z, a


def select(values, k=2):
    if values.ndim != 2 or not values.numel():
        raise ValueError("Expected nonempty (N,E)")
    if type(k) is not int or not 1 <= k <= values.size(1):
        raise ValueError("Require 1 <= k <= E")
    if not values.is_floating_point() or not torch.isfinite(
            values).all():
        raise ValueError("Expected finite floating-point values")
    order = values.argsort(dim=1, descending=True, stable=True)
    return order[:, :k]


if __name__ == "__main__":
    z, a = example()
    for k in (1, 2):
        ids = select(a, k)
        loads = ids.flatten().bincount(minlength=a.size(1))
        assert loads.sum() == z.size(1) * k
        print("K", k, " loads", loads.tolist(),
              " occupied experts", loads.count_nonzero().item())
    assert torch.equal(select(a, 1), ids[:, :1])
    print("Pairs:", ids.tolist())
