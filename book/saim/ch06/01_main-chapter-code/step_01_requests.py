from pathlib import Path
import sys
import torch
from torch import nn
from moefs_display import sci

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ch05" / "01_main-chapter-code"))
try:
    from step_01_paths import ExpertMLP, documents, windows
    from step_01_paths import load_dense
    from step_03_combine import admit, token_loop
    from step_06_layer import Top2MoELayer, converted as previous
finally:
    sys.path.pop(0)


def example():
    x = [[n+1, 1, 0, -1] for n in range(6)]
    z = torch.tensor(x, dtype=torch.float64).reshape(2, 3, 4)
    ids = torch.tensor([[1, 3], [0, 2], [1, 2],
                        [1, 3], [1, 0], [3, 2]])
    w = z.new_tensor([[.8, .2], [.6, .4], [.51, .49],
                      [.7, .3], [.9, .1], [.6, .4]])
    return z, ids, w


@torch.no_grad()
def make_bank():
    bank = nn.ModuleList(ExpertMLP(4, 4) for _ in range(4))
    bank.double()
    eye = torch.eye(4, dtype=torch.float64)
    for e, expert in enumerate(bank):
        expert.gate.weight.copy_(eye)
        expert.up.weight.copy_(eye)
        expert.down.weight.copy_((e+1)*eye)
    return bank


def requests(ids, batch, experts):
    if any(type(v) is not int or v < 1 for v in (batch, experts)):
        raise ValueError("Invalid batch or expert count")
    if ids.ndim != 2 or not ids.numel() or ids.dtype != torch.long:
        raise ValueError("Expected nonempty long IDs (N,K)")
    n, k = ids.shape
    if n % batch or ((ids < 0) | (ids >= experts)).any():
        raise ValueError("Check windows and expert IDs")
    ordered = ids.sort(dim=1).values
    if (ordered[:, 1:] == ordered[:, :-1]).any():
        raise ValueError("Repeated expert within a token")
    r = torch.arange(n*k, device=ids.device)
    b = (r // k) // (n // batch)
    return b * experts + ids.flatten()


if __name__ == "__main__":
    z, ids, w = example()
    g = requests(ids, len(z), 4)
    print("Groups", g.tolist())
    n, j = divmod(9, ids.size(1))
    print("Row", n, "slot", j, "gate", sci(w[n, j], 2))
