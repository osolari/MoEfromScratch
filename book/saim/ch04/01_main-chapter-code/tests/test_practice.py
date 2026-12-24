"""PyTorch checks for Exercises 4.1–4.15.

From the Chapter 4 code directory run python -m pytest -q tests/test_practice.py
and append e.g. -k test_04_03 to select one exercise.
"""
from math import exp, log

import torch
from torch.testing import assert_close

from step_01_top1 import choose, example, probe


def test_04_01_move_losing_logit():
    x = torch.tensor([[4., 2., 1., 1.], [4., 2., 1., 3.]], dtype=torch.float64)
    route = choose(x.log())
    assert route.ids.tolist() == [0, 0]
    p = route.gates
    assert_close(p, x.new_tensor([.5, .4]))
    assert_close(6*p, x.new_tensor([3., 12/5]))
    assert_close(6*(p/p), x.new_tensor([6., 6.]))


def test_04_02_gradient_signs():
    x = torch.tensor([[log(4), log(2), 0, 0]], dtype=torch.float64, requires_grad=True)
    p = choose(x).gates[0]
    grad, = torch.autograd.grad(-4*p, x, retain_graph=True)
    unit_grad, = torch.autograd.grad(-4*(p/p), x)
    assert_close(grad, x.new_tensor([[-1., .5, .25, .25]]), rtol=0, atol=1e-12)
    assert_close(grad.sum(), x.new_tensor(0.), rtol=0, atol=1e-12)
    assert_close(unit_grad, torch.zeros_like(x), rtol=0, atol=1e-12)


def test_04_03_round_only_probabilities():
    x = torch.tensor([[0., 1e-9, 0., 0.]], dtype=torch.float64)
    route = choose(x)
    assert route.ids.item() == route.probs.argmax(1).item() == 1
    rounded = route.probs.float()
    assert rounded.tolist() == [[.25]*4]
    assert rounded.argmax(1).item() == 0


def test_04_04_mask_totals_miss_a_duplicate():
    from step_02_buckets import buckets

    mask, _ = buckets(example().ids, 4)
    assert (mask.sum(1) == 1).all()
    faulty = mask.clone()
    faulty[0, 0], faulty[1, 0] = False, True
    assert_close(faulty.sum(0), mask.sum(0))
    assert faulty.sum().item() == 6
    assert faulty.sum(1).tolist() == [0, 2, 1, 1, 1, 1]
    assert not (faulty.sum(1) == 1).all()


def test_04_05_inverse_index():
    from step_02_buckets import buckets, packing

    ids = torch.tensor([1, 2, 0, 3, 1])
    _, groups = buckets(ids, 4)
    q, s = packing(groups, ids)
    assert q.tolist() == [2, 0, 4, 1, 3]
    assert s.tolist() == [1, 3, 0, 4, 2]
    assert_close(s, torch.argsort(q))
    values = torch.tensor([10, 20, 30, 40, 50])
    assert_close(values[q][s], values)
    assert values[q][q][0].item() == 50


def test_04_06_gather_gate_order():
    from step_02_buckets import buckets, packing
    from step_03_dispatch import dispatch, make_bank

    z, bank, route = probe(), make_bank(), example()
    _, groups = buckets(route.ids, 4)
    q, s = packing(groups, route.ids)
    assert q[1].item() == 4
    outputs = torch.cat([bank[e](z[0, ix]) for e, ix in enumerate(groups) if ix.numel()])
    correct = dispatch(z, bank, groups, route.gates)[0]
    aligned = (outputs * route.gates[q, None])[s]
    wrong = (outputs * route.gates[:, None])[s]
    assert_close(aligned, correct)
    assert_close(wrong[4], bank[0](z[0, 4]) * route.gates[1])
    assert round(wrong[4, 0].item(), 5) == 2.48086
    assert round(correct[4, 0].item(), 5) == 3.09554


def test_04_07_gate_gradient_through_scatter():
    from step_02_buckets import buckets
    from step_03_dispatch import dispatch, make_bank

    r = example()
    _, groups = buckets(r.ids, 4)
    p = r.gates.detach().clone().requires_grad_()
    out = dispatch(probe(), make_bank(), groups, p)
    grad, = torch.autograd.grad(out[0, 3, 0] - out[0, 3, 1], p)
    expected = torch.zeros_like(p)
    expected[3] = 2/(1+exp(1)) - 2/(1+exp(-1))
    assert_close(grad, expected, rtol=0, atol=1e-12)


def test_04_08_capacity_threshold():
    from step_02_buckets import buckets
    from step_04_capacity import capacity, admit

    mask, _ = buckets(example().ids, 4)
    for factor, expected in [(1.33, 2), (4/3, 2), (1.34, 3)]:
        c = capacity(6, 4, factor)
        assert c == expected
        _, keep = admit(mask, c)
        assert keep.tolist() == [True]*5 + [expected == 3]


def test_04_09_swap_before_admission():
    from step_04_capacity import fixture

    layer, z = fixture(), probe()
    order = torch.tensor([0, 5, 2, 3, 4, 1])
    undo = order.argsort()
    original, a, keep = layer(z, c=2)
    other, b, kept = layer(z[:, order], c=2)
    assert_close(a.ids, b.ids)
    assert_close(keep, kept)
    assert (~keep).nonzero().flatten().tolist() == [5]
    assert (~kept[undo]).nonzero().flatten().tolist() == [1]
    difference = original - other[:, undo]
    assert difference[0].ne(0).any(-1).nonzero().flatten().tolist() == [1, 5]


def test_04_10_overflow_preserves_residual_gradient():
    from step_04_capacity import fixture

    u, z = probe().requires_grad_(), probe().requires_grad_()
    f, _, keep = fixture()(z, c=2)
    loss = (u + f)[0, 5].sum()
    assert not keep[5]
    du, dz = torch.autograd.grad(loss, (u, z), retain_graph=True)
    target = torch.zeros_like(u)
    target[0, 5] = 1.
    assert_close(du, target)
    assert_close(dz, torch.zeros_like(z))
    masked = torch.autograd.grad(loss * keep[5], (u, z))
    for grad in masked:
        assert_close(grad, torch.zeros_like(grad))


def test_04_11_same_peak_different_drops():
    from step_02_buckets import buckets
    from step_04_capacity import admit
    from step_05_loads import counts

    for ids, drops, idle in [([0]*3 + [1]*3, 2, 4), ([0]*3 + [1, 2, 3], 1, 3)]:
        row = torch.tensor(ids)
        mask, _ = buckets(row, 4)
        _, keep = admit(mask, 2)
        a, b, d = counts(row, keep, 4)
        assert a.max().item() / (6/4) == 2
        assert d.sum().item() == drops
        assert (2 - b).sum().item() == idle


def test_04_12_same_mean_different_ids():
    from step_05_loads import summarize

    for probs, expected, drops in [([.75, .45], [0, 1], 0), ([.6, .6], [0, 0], 1)]:
        p = torch.tensor(probs, dtype=torch.float64)
        x = torch.stack([p, 1-p], dim=1).log()
        route = choose(x)
        assert route.ids.tolist() == expected
        assert (x[:, 0] != x[:, 1]).all()
        _, _, d, mean, _, _ = summarize(x, 1)
        assert_close(mean, x.new_tensor([.6, .4]))
        assert d.sum().item() == drops


def test_04_13_pool_before_or_after_admission():
    from step_02_buckets import buckets
    from step_04_capacity import capacity, admit
    from step_05_loads import counts

    def run(ids):
        mask, _ = buckets(ids, 4)
        _, keep = admit(mask, capacity(ids.numel(), 4, 1))
        return torch.stack(counts(ids, keep, 4))

    groups = torch.arange(4).reshape(-1, 1).expand(4, 4)
    separate = torch.stack([run(group) for group in groups]).sum(0)
    pooled = run(groups.flatten())
    assert separate[0].tolist() == pooled[0].tolist() == [4]*4
    assert separate[1].sum().item() == 4
    assert pooled[1].sum().item() == 16


@torch.no_grad()
def test_04_14_each_sequence_gets_its_own_capacity():
    from step_06_decoder import load_dense, converted

    dense = load_dense()
    branch = converted(dense, c=1, unit=True).blocks[-1].ffn
    z = torch.zeros(2, 3, 32, dtype=torch.float64)
    z[:, :, 0] = 1.
    f = branch(z)
    apart = torch.cat([branch(seq) for seq in z.split(1)])
    assert_close(f, apart, atol=1e-12, rtol=0)
    expected = torch.zeros_like(z)
    expected[:, 0] = dense.blocks[-1].ffn(z[:, 0])
    assert expected[0, 0].abs().max().item() > 1e-12
    assert_close(f, expected, atol=1e-12, rtol=0)
    pooled, choice, keep = branch.layer(z, c=1, unit=True)
    assert choice.ids.tolist() == [0]*6
    assert keep.tolist() == [True] + [False]*5
    assert not torch.count_nonzero(pooled[1])


def test_04_15_removing_targets_changes_the_ranking():
    from torch.nn.functional import cross_entropy

    def losses(values):
        p = torch.tensor(values, dtype=torch.float64)
        logits = torch.stack([p, 1-p], dim=1).log()
        y = torch.zeros(6, dtype=torch.long)
        return cross_entropy(logits, y, reduction="none")

    routed, dense = losses([.5]*5 + [.125]), losses([3/7]*6)
    keep = torch.tensor([True]*5 + [False])
    assert_close(routed.mean(), routed.new_tensor((4/3)*log(2)))
    assert_close(dense.mean(), dense.new_tensor(log(7/3)))
    assert routed[keep].mean() < dense[keep].mean()
    assert routed.mean() > dense.mean()
