import torch
from torch.nn import functional as F
from step_01_paths import sci, select
from step_02_gates import normalize


def from_logits(logits, k=2):
    x = logits
    if x.dtype in (torch.float16, torch.bfloat16):
        x = x.float()
    ids = select(x, k)
    chosen = x.gather(1, ids)
    log_scores = F.logsigmoid(chosen)
    w = log_scores.softmax(dim=1)
    return ids, w


if __name__ == "__main__":
    x = torch.tensor([[-1000., -1001., -1002.],
                      [100., 101., -1.]], dtype=torch.float64)
    ids, w = from_logits(x)
    assert ids.tolist() == [[0, 1], [1, 0]]
    assert x[0].sigmoid().sum() == 0
    assert torch.isfinite(w).all()
    torch.testing.assert_close(w.sum(1), x.new_ones(2))
    print("Stable pairs:", sci(w, 5))

    a = x.new_tensor([[8e-13, 2e-13]])
    clipped = a / a.sum(1, keepdim=True).clamp_min(1e-8)
    print("Clamped sum:", sci(clipped.sum(), 2))
    print("Rescaled pair:", sci(normalize(a), 2))

    t = x.new_tensor([[.3, -.6, -2.]], requires_grad=True)
    _, w = from_logits(t)
    grad, = torch.autograd.grad(w[0, 0], t)
    print("Gradient:", sci(grad[0], 4))
    assert grad[0, 0] > 0 and grad[0, 1] < 0 and grad[0, 2] == 0
