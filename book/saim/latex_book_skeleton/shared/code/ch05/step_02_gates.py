import torch
from step_01_paths import example, make_bank, sci, select


def normalize(selected):
    if selected.ndim != 2 or not selected.numel():
        raise ValueError("Expected nonempty (N,K)")
    if not selected.is_floating_point():
        raise ValueError("Expected floating-point scores")
    x = selected
    if x.dtype != torch.float64:
        x = x.float()
    if not torch.isfinite(x).all() or (x < 0).any():
        raise ValueError("Expected finite nonnegative scores")
    peak = x.amax(1, keepdim=True)
    if (peak == 0).any():
        raise ValueError("No positive score in a selected row")
    relative = x / peak
    return relative / relative.sum(1, keepdim=True)


def route(a, k=2):
    ids = select(a, k)
    if (a < 0).any():
        raise ValueError("Affinities must be nonnegative")
    return ids, normalize(a.gather(1, ids))


if __name__ == "__main__":
    z, a = example()
    a.requires_grad_()
    ids, w = route(a)
    assert ids[0].tolist() == [1, 3]
    torch.testing.assert_close(w.sum(1), a.new_ones(4))
    bank = make_bank()
    v = torch.stack([bank[e](z[0, 0])[0] for e in ids[0].tolist()])
    y = w[0] @ v
    grad, = torch.autograd.grad(y, a)
    print("Weights:", sci(w, 2))
    print("First feature:", sci(y, 5))
    print("Score derivatives:", sci(grad[0], 5))
    assert abs((a[0] @ grad[0]).item()) < 1e-12
