import torch
from step_01_shared import sci
from step_03_layer import choose


def branches(shared, routed, use_shared=True, use_routed=True):
    if shared.shape != routed.shape:
        raise ValueError("Branch shapes must agree")
    s = shared if use_shared else torch.zeros_like(shared)
    r = routed if use_routed else torch.zeros_like(routed)
    return s + r


def demo():
    u = torch.tensor([[2., 3.]], dtype=torch.float64)
    shared = u.new_tensor([[1., -1.]])
    scores = u.new_tensor([[.6, .3, .2, .1]])
    bias = u.new_tensor([0, 0, .2, 0])
    ids, gates = choose(scores.logit(), bias, 2)
    assert ids.tolist() == [[0, 2]]
    values = u.new_tensor([[[4., 0.], [0., 8.]]])
    weighted = gates[:, :, None] * values
    return u, shared, weighted


if __name__ == "__main__":
    u, s, paths = demo()
    r = paths.sum(dim=1)
    for left, right in ((True, True), (False, True),
                        (True, False), (False, False)):
        f = branches(s, r, left, right)
        print(left, right, "output", sci(u + f, 2))
    kept = paths[:, 0]
    y = u + branches(s, kept)
    torch.testing.assert_close(y, u.new_tensor([[6., 2.]]))
    print("First path only", sci(y, 2))
