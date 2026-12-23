import math
from pathlib import Path
import sys
import torch
from moefs_display import sci

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / ch / "01_main-chapter-code")
                for ch in ("ch07", "ch08")]
try:
    from step_01_demand import demand
    from step_02_auxiliary import auxiliary
    from step_03_objective import batches
    from step_05_update import update
    from step_06_split_decoder import convert, load_dense
    from step_01_shared import dispatch
    from step_03_layer import choose
finally:
    del sys.path[:2]


def toy(x, alpha):
    logits = torch.stack([x, x.new_zeros(())])[None, :]
    ids = logits.argmax(dim=1, keepdim=True)
    penalty = auxiliary(logits, ids)
    local = .4 - .02*(x - math.log(3))
    return local, penalty, local + alpha*penalty


if __name__ == "__main__":
    x = torch.tensor(math.log(3), dtype=torch.float64,
                     requires_grad=True)
    for alpha in (0., .1):
        lm, aux, total = toy(x, alpha)
        slope, = torch.autograd.grad(total, x)
        target = x.new_tensor(-.02 + alpha*(3/8))
        torch.testing.assert_close(slope, target)
        print("LM", sci(lm), "aux", sci(aux),
              "total", sci(total))
        print("Slope", sci(slope, 4),
              "step", sci(-.1*slope, 4))
