"""PyTorch experiments for Exercises 5.1–5.15.

Run python -m pytest -q tests/test_practice.py in the Chapter 5 directory.
Add -k test_05_08, for example, to check Exercise 5.8 by itself.
"""
from itertools import combinations
from math import exp, log

import torch
from torch.testing import assert_close

from step_01_paths import ExpertMLP, Router, example, load_dense, make_bank, select
from step_02_gates import normalize, route
from step_03_combine import admit, combine, token_loop
from step_04_compare import measure
from step_05_stable import from_logits
from step_06_layer import converted, fixture


def test_05_01_tie_at_cutoff():
    _, a = example()
    for score, pair, total in [(.15, [1, 3], [1, 3, 2, 2]),
                               (.20, [1, 2], [1, 3, 3, 1])]:
        a[0, 2] = score
        top1, top2 = select(a, 1), select(a, 2)
        assert top2[0].tolist() == pair
        assert_close(top1, top2[:, :1])
        assert top1.flatten().bincount(minlength=4).tolist() == [1, 3, 0, 0]
        assert top2.flatten().bincount(minlength=4).tolist() == total


def test_05_02_equal_macs_different_banks():
    for k, h, stored in [(1, 12, 1152), (2, 6, 576)]:
        with torch.random.fork_rng(devices=[]):
            router = Router(8, 4)
            bank = torch.nn.ModuleList(ExpertMLP(8, h) for _ in range(4))
        assert sum(t.numel() for t in bank.parameters()) == stored
        assert router.proj.weight.numel() == 32
        # Count actual input rows to each bias-free linear map.
        costs = []

        def add_macs(module, inputs, output):
            costs.append(inputs[0].numel() * module.out_features)

        hooks = [m.register_forward_hook(add_macs) for obj in (router, bank)
                 for m in obj.modules() if isinstance(m, torch.nn.Linear)]
        try:
            x = torch.ones(1, 4, 8, dtype=router.proj.weight.dtype)
            ids = select(router.proj(x[0]), k)
            for row, winners in zip(x[0], ids.tolist()):
                for e in winners:
                    bank[e](row)
        finally:
            for hook in hooks:
                hook.remove()
        assert costs[0] == 128 and sum(costs) == 1280


def test_05_03_recover_from_features():
    experts = torch.tensor([[1., -1.], [3., 3.]], dtype=torch.float64)
    gates = normalize(experts.new_tensor([[.6, .2]]))
    assert_close(gates, experts.new_tensor([[.75, .25]]))
    assert_close(gates @ experts, experts.new_tensor([[1.5, 0.]]), atol=1e-12, rtol=0)
    # Independently solve each coordinate for the first weight.
    incompatible = experts.new_tensor([1.5, .5])
    p = (experts[1]-incompatible)/(experts[1]-experts[0])
    assert_close(p, experts.new_tensor([.75, .625]))


def test_05_04_score_scaling_and_gradient():
    a = torch.tensor([[.6, .3], [.3, .15]], dtype=torch.float64, requires_grad=True)
    values = normalize(a) @ a.new_tensor([5., -1.])
    assert_close(values, a.new_tensor([3., 3.]))
    grad, = torch.autograd.grad(values.sum(), a)
    assert_close(grad, a.new_tensor([[20/9, -40/9], [40/9, -80/9]]), atol=1e-12, rtol=0)


def test_05_05_keep_the_bonus_out_of_the_gates():
    a = torch.tensor([[.6, .55, .4, .3]], dtype=torch.float64)
    priority = a + a.new_tensor([[0., 0., 0., .4]])
    ids = select(priority)
    assert select(a).tolist() == [[0, 1]] and ids.tolist() == [[3, 0]]
    outputs = a.new_tensor([[3., 6., 9., 12.]]).gather(1, ids)
    gates = normalize(a.gather(1, ids))
    leaked = normalize(priority.gather(1, ids))
    assert_close(gates, a.new_tensor([[1/3, 2/3]]))
    assert_close((gates*outputs).sum(), a.new_tensor(6.))
    assert_close(((leaked-gates)*outputs).sum(), a.new_tensor(24/13))


def test_05_06_reverse_the_slots():
    z, a = example()
    ids, w = route(a)
    bank, keep = make_bank(), admit(ids, 4, 2)
    original = token_loop(z, bank, ids, w, keep)
    ii, kk = ids.flip(1), keep.flip(1)
    assert_close(admit(ii, 4, 2), kk)
    joint = combine(z, bank, ii, w.flip(1), kk)
    wrong = combine(z, bank, ii, w, kk)
    assert_close(joint, original, rtol=0, atol=1e-12)
    s = 4/(1+exp(-1))
    assert_close(joint[0, 3, 1], z.new_tensor(.3*s))
    assert_close(wrong[0, 3, 1], z.new_tensor(.7*s))


def test_05_07_token_and_first_choice_priority():
    ids = torch.tensor([[2, 1], [1, 3]])
    gates = torch.tensor([[.9, .1], [.75, .25]], dtype=torch.float64)
    by_token = admit(ids, 4, 1)
    # Treat all first choices, then all second choices, as single requests.
    by_slot = admit(ids.T.reshape(-1, 1), 4, 1).reshape(2, 2).T
    assert (~by_token).nonzero().tolist() == [[1, 0]]
    assert (~by_slot).nonzero().tolist() == [[0, 1]]
    assert_close(gates[~by_token].sum(), gates.new_tensor(.75))
    assert_close(gates[~by_slot].sum(), gates.new_tensor(.1))


def test_05_08_rejected_score_still_matters():
    z, a = example()
    ids = select(a)
    picked = a.gather(1, ids).requires_grad_()
    bank, keep = make_bank(), admit(ids, 4, 2)
    assert keep[3].tolist() == [False, True]
    w = normalize(picked)
    y = combine(z, bank, ids, w, keep)[0, 3, 1]
    grad, = torch.autograd.grad(y, picked)
    expected = torch.zeros_like(picked)
    expected[3] = picked.new_tensor([-.3, .7]) * (4/(1+exp(-1)))
    assert_close(grad, expected, atol=1e-12, rtol=0)
    # All four tokens have at least one surviving path at this capacity.
    revised = normalize(picked * keep)
    unit = combine(z, bank, ids, revised, keep)[0, 3, 1]
    grad, = torch.autograd.grad(unit, picked)
    assert_close(grad, torch.zeros_like(grad), atol=1e-12, rtol=0)


def test_05_09_histogram_and_coverage():
    for pairs, retained, partial, empty in [
        ([(0, 1), (2, 3), (0, 1), (2, 3)], [2, 2, 0, 0], 0, 2),
        ([(0, 1), (0, 2), (1, 3), (2, 3)], [2, 1, 1, 0], 2, 1),
    ]:
        ids = torch.tensor(pairs)
        w = torch.full(ids.shape, .5, dtype=torch.float64)
        keep = admit(ids, 4, 1)
        stats = measure(ids, w, keep, 4)
        assert stats["loads"] == [2]*4 and stats["dropped"] == 4
        assert abs(stats["entropy"]-log(4)) < 1e-12 and stats["lost"] == .5
        assert keep.sum(1).tolist() == retained
        assert (stats["partial"], stats["empty"]) == (partial, empty)


def test_05_10_price_identical_rejections():
    pairs = torch.tensor([[0, 1], [0, 2], [0, 3]])
    w = torch.tensor([[.9, .1]]*3, dtype=torch.float64)
    for ids, lost in [(pairs, .6), (pairs.flip(1), 1/15)]:
        stats = measure(ids, w, admit(ids, 4, 1), 4)
        assert stats["loads"] == [3, 1, 1, 1]
        assert stats["dropped"] == stats["partial"] == 2 and stats["empty"] == 0
        assert abs(stats["lost"]-lost) < 1e-12


def test_05_11_count_pair_overlaps():
    rejected = []
    for pair in combinations(range(4), 2):
        ids = torch.tensor([(0, 1), pair])
        keep = admit(ids, 4, 1)
        assert keep[0].all()
        count = (~keep).sum().item()
        assert count == len({0, 1}.intersection(pair))
        rejected.append(count)
    assert rejected.count(2)/len(rejected) == 1/6
    assert sum(rejected)/(4*len(rejected)) == .25


def test_05_12_stable_underflow_gradient():
    x = torch.tensor([[-1000., -1000.-log(3)]], dtype=torch.float64, requires_grad=True)
    scores = x.sigmoid()
    assert scores.count_nonzero().item() == 0
    assert torch.isnan(scores/scores.sum()).all()
    ids, w = from_logits(x)
    assert ids.tolist() == [[0, 1]]
    assert_close(w, x.new_tensor([[.75, .25]]), atol=1e-12, rtol=0)
    grad, = torch.autograd.grad(w[0, 0], x)
    assert_close(grad, x.new_tensor([[.1875, -.1875]]), atol=1e-12, rtol=0)


def test_05_13_round_before_promotion():
    x = torch.tensor([[-8195., -8194., -8193., -8192.]], dtype=torch.float64)
    ids, w = from_logits(x)
    assert ids.tolist() == [[3, 2]]
    assert_close(w, x.new_tensor([[.73106, .26894]]), rtol=0, atol=5e-6)
    rounded = x.half()
    assert rounded.tolist() == [[-8192.]*4]
    ids, w = from_logits(rounded)
    assert ids.tolist() == [[0, 1]] and w.dtype == torch.float32
    assert_close(w, w.new_tensor([[.5, .5]]))


def test_05_14_gradients_into_identical_copies():
    layer = fixture()
    left, right = layer.experts[0], layer.experts[2]
    right.load_state_dict(left.state_dict())
    assert left.down.weight.data_ptr() != right.down.weight.data_ptr()
    z = torch.tensor([[[1., 0.]]], dtype=torch.float64)
    f, ids, w, keep = layer(z)
    assert ids.tolist() == [[0, 2]] and keep.all()
    s, t = 1/(1+exp(-1)), 1/(1+exp(-2))
    p = t/(t+s)
    assert_close(w, z.new_tensor([[p, 1-p]]))
    args = (layer.router.proj.weight, left.down.weight, right.down.weight)
    dr, dl, du = torch.autograd.grad(f[0, 0, 0], args)
    assert_close(dr, torch.zeros_like(dr), atol=1e-12, rtol=0)
    assert_close(dl[0, 0], z.new_tensor(p*s))
    assert_close(du[0, 0], z.new_tensor((1-p)*s))
    single, = torch.autograd.grad(left(z)[0, 0, 0], left.down.weight)
    assert_close(dl+du, single, atol=1e-12, rtol=0)


@torch.no_grad()
def test_05_15_resetting_capacity_at_a_chunk_boundary():
    dense = load_dense()
    branch = converted(dense, c=1).blocks[-1].ffn
    z = torch.zeros(1, 3, dense.cfg.width, dtype=torch.float64)
    z[0, :, :2] = z.new_tensor([[2, 1], [2, -1], [2, -1]])
    raw = dense.blocks[-1].ffn(z)
    q = (1+exp(-2))/(2+exp(-2)+exp(-1))
    full = branch(z)
    split = torch.cat([branch(z[:, :1]), branch(z[:, 1:])], dim=1)
    assert_close(full, raw*z.new_tensor([1., q, 0.])[None, :, None], rtol=0, atol=1e-12)
    assert_close(split, raw*z.new_tensor([1., 1., 0.])[None, :, None], rtol=0, atol=1e-12)
    assert (split-full).abs().amax().item() > 1e-12
