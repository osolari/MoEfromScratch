"""PyTorch experiments for Exercises 3.1–3.15.

Run from the Chapter 3 code directory with
    python -m pytest -q tests/test_practice.py
Add e.g. -k test_03_06 for one exercise. Local imports allow the early
exercises to run before later chapter modules have been written.
"""
from itertools import product
from math import log

import torch
from torch import nn
from torch.testing import assert_close

from step_01_experts import ExpertMLP, inputs


def test_03_01_find_shared_weights():
    fresh = nn.ModuleList(ExpertMLP(2, 2) for _ in range(4)).double()
    shared = nn.ModuleList([ExpertMLP(2, 2)] * 4).double()
    row = inputs()[0, 0]
    for bank, addresses, changed in [(fresh, 4, [1]), (shared, 1, [0, 1, 2, 3])]:
        for expert in bank:
            expert.set_example(0)
        assert len({e.down.weight.data_ptr() for e in bank}) == addresses
        with torch.no_grad():
            before = torch.stack([e(row) for e in bank])
            bank[1].down.weight[0, 0] = 0
            after = torch.stack([e(row) for e in bank])
        assert_close(before, (row * row.sigmoid()).expand_as(before))
        assert [i for i in range(4) if not torch.equal(before[i], after[i])] == changed
        assert torch.count_nonzero(after[changed]) == 0


def test_03_02_add_a_hidden_feature():
    old = ExpertMLP(2, 2).double()
    old.set_example(0)
    wide = ExpertMLP(2, 3).double()
    with torch.no_grad():
        for new, original in [(wide.gate, old.gate), (wide.up, old.up)]:
            new.weight[:2].copy_(original.weight)
            new.weight[2].fill_(1)
        wide.down.weight[:, :2].copy_(old.down.weight)
        wide.down.weight[:, 2].zero_()
    z = inputs()
    extra = torch.nn.functional.silu(wide.gate(z)) * wide.up(z)
    assert torch.count_nonzero(extra[..., 2]) > 0
    assert_close(wide(z), old(z))
    added = sum(p.numel() for p in wide.parameters()) - sum(
        p.numel() for p in old.parameters())
    assert 4 * added == 24


def test_03_03_transpose_before_flattening():
    from step_02_router import Router

    z = inputs()
    router = Router(2, 4).double()
    router.set_example()
    correct, _ = router(z)
    swapped, _ = router(z.transpose(0, 1))
    assert correct.shape == swapped.shape == (4, 4)
    assert correct[1].tolist() == [-1, 2, 1, -4]
    assert swapped[1].tolist() == [1, 1, 2, -6]
    assert_close(swapped, correct[[0, 2, 1, 3]])


def test_03_04_shift_logits():
    original = torch.tensor([log(3), 0], dtype=torch.float64)
    for logits, expected in [(original, [3/5, 2/5]),
                             (original - original.max(), [2/3, 1/3])]:
        affinities = logits.sigmoid()
        assert affinities[0] > affinities[1]
        assert_close(affinities / affinities.sum(), logits.new_tensor(expected))
        assert_close(logits.softmax(0), logits.new_tensor([3/4, 1/4]))


def test_03_05_tie_at_zero_input():
    from step_02_router import Router
    from step_03_select import select

    z = torch.zeros(1, 1, 2, dtype=torch.float64)
    logits, scores = Router(2, 4).double()(z)
    assert_close(logits, z.new_zeros((1, 4)))
    route = select(scores, 2)
    assert route.ids.tolist() == [[0, 1]]
    assert_close(route.values, z.new_tensor([[.5, .5]]))
    assert_close(route.gates, z.new_tensor([[.5, .5]]))
    for e in range(4):
        expert = ExpertMLP(2, 2).double()
        expert.set_example(e)
        assert_close(expert(z), z)


def test_03_06_two_kinds_of_tie():
    from step_03_select import select

    # Construct both tied scores from identical integer counts of hundredths.
    base = torch.tensor([40, 60, 90, 10], dtype=torch.float64)
    corners = base + base.new_tensor(list(product((-9, 9), repeat=4)))
    assert select(corners / 100, 2).ids.tolist() == [[2, 1]] * 16
    ties = base.new_tensor([[50, 50, 90, 10], [40, 75, 75, 10]])
    assert (ties - base).abs().amax(dim=1).tolist() == [10, 15]
    assert select(ties / 100, 2).ids.tolist() == [[2, 0], [1, 2]]


def test_03_07_renormalize_after_adding_a_slot():
    from step_03_select import select

    scores = torch.tensor([[.6, .3, .1, .05]], dtype=torch.float64)
    two, three = select(scores, 2), select(scores, 3)
    assert two.ids.tolist() == [[0, 1]] and three.ids.tolist() == [[0, 1, 2]]
    assert_close(two.gates, scores.new_tensor([[2/3, 1/3]]))
    assert_close(three.gates, scores.new_tensor([[.6, .3, .1]]))
    total = two.values.sum()
    factor = total / (total + three.values[0, 2])
    assert_close(three.gates[:, :2], factor * two.gates)
    assert_close(three.gates[0, 2], 1 - factor)
    for route in (two, three):
        assert_close(route.gates[0, 0] / route.gates[0, 1], scores.new_tensor(2))


def test_03_08_swap_records_while_holding_inputs_fixed():
    from step_03_select import Route
    from step_04_dispatch import fixture

    layer, z = fixture(), inputs()
    original, route = layer(z)
    permutation = [1, 0, 2, 3]
    faulty = Route(*(field[permutation] for field in route))
    for r in (route, faulty):
        assert r.ids.flatten().bincount(minlength=4).tolist() == [2, 2, 4, 0]
    assert_close(faulty.gates, route.gates)
    assert route.ids[0].tolist() == [0, 2] and faulty.ids[0].tolist() == [1, 2]
    row = z[0, 0]
    outputs = torch.stack([layer.experts[e](row) for e in faulty.ids[0].tolist()])
    wrong = faulty.gates[0] @ outputs
    delta = wrong - original[0, 0]
    assert_close(delta, route.gates[0, 0] * row * row.sigmoid())
    assert round(delta[0].item(), 4) == .3995


def test_03_09_reset_per_token_and_add_per_slot():
    from step_04_dispatch import fixture

    weighted = torch.tensor([[4., 8.], [-4., 8.]]) * torch.tensor([.75, .25])
    assert weighted.sum(1).tolist() == [5, -1]
    assert weighted[:, -1].tolist() == [2, 2]
    assert weighted.sum(1).cumsum(0).tolist() == [5, 4]

    layer, z = fixture(), inputs()[:1]
    together, route = layer(z)
    alone, _ = layer(z[:, 1:2])
    assert_close(together[:, 1:2], alone)
    # An overwrite also passes the isolation check. Test the whole sum.
    assert route.ids[1].tolist() == [1, 2]
    outputs = torch.stack([layer.experts[e](z[0, 1]) for e in (1, 2)])
    assert_close(together[0, 1], route.gates[1] @ outputs)


def test_03_10_count_calls_and_router_macs():
    from step_04_dispatch import fixture

    z = inputs()
    totals = []
    for k, expected in [(1, [1, 2, 1, 0]), (2, [2, 2, 4, 0]), (4, [4] * 4)]:
        layer = fixture(k)
        calls = []

        def record(module, args, output):
            assert args[0].shape == (2,)
            calls.append(module)

        hooks = [expert.register_forward_hook(record) for expert in layer.experts]
        try:
            layer(z)
        finally:
            for hook in hooks:
                hook.remove()
        assert [calls.count(expert) for expert in layer.experts] == expected
        n = z.size(0) * z.size(1)
        router_macs = n * layer.router.proj.weight.numel()
        expert_macs = sum(p.numel() for call in calls for p in call.parameters())
        assert router_macs == 32
        totals.append(router_macs + expert_macs)
    assert totals == [80, 128, 224]


def test_03_11_centered_differences_through_selection():
    from step_03_select import select

    logits = torch.tensor([[log(3), 0]], dtype=torch.float64, requires_grad=True)
    outputs = logits.new_tensor([1, 6])

    def objective(row):
        route = select(row.sigmoid(), 2)
        assert route.ids.tolist() == [[0, 1]]
        return (route.gates * outputs[route.ids]).sum()

    loss = objective(logits)
    assert_close(loss, logits.new_tensor(3))
    grad, = torch.autograd.grad(loss, logits)
    assert_close(grad, logits.new_tensor([[-.3, .6]]), rtol=0, atol=1e-12)
    h = 1e-5
    with torch.no_grad():
        for i in range(2):
            step = torch.zeros_like(logits)
            step[0, i] = h
            diff = (objective(logits + step) - objective(logits - step)) / (2*h)
            assert_close(diff, grad[0, i], rtol=0, atol=1e-9)


def test_03_12_zero_and_disconnected_gradients():
    p = torch.tensor(.25, dtype=torch.float64, requires_grad=True)
    values = p.new_tensor([[2, 1], [2, 5]], requires_grad=True)
    weights = torch.stack((p, 1 - p))
    mixed = weights @ values
    detached = weights.detach() @ values
    assert_close(mixed, p.new_tensor([2, 4]))
    assert_close(detached, mixed)
    first, = torch.autograd.grad(mixed[0], p, retain_graph=True)
    second, = torch.autograd.grad(mixed[1], p)
    assert_close(first, p.new_tensor(0))
    assert_close(second, p.new_tensor(-4))
    missing, value_grad = torch.autograd.grad(detached[1], (p, values),
                                              allow_unused=True)
    assert missing is None
    assert_close(value_grad, p.new_tensor([[0, .25], [0, .75]]))


def test_03_13_per_row_contributions_to_one_weight():
    from step_02_router import Router

    for second, expected in [([1, 0], [0, 0]), ([1, 1], [0, .3])]:
        router = Router(2, 4).double()
        router.set_example()
        z = torch.tensor([[[1, 0], second]], dtype=torch.float64)
        logits, _ = router(z)
        logits.retain_grad()
        loss = -.3 * logits[0, 0] + .3 * logits[1, 0]
        loss.backward()
        assert_close(logits.grad[:, 0], z.new_tensor([-.3, .3]))
        per_row = logits.grad[:, :1] * z[0]
        weight_grad = router.proj.weight.grad
        assert_close(weight_grad[0], per_row.sum(0))
        assert_close(weight_grad[0], z.new_tensor(expected))
        assert torch.count_nonzero(weight_grad[1:]) == 0


def test_03_14_recover_one_gate_after_copying_experts():
    from step_04_dispatch import fixture
    from step_06_decoder import Branch

    layer, z = fixture(2), inputs()[:1, :1]
    for expert in layer.experts[1:]:
        expert.load_state_dict(layer.experts[0].state_dict())
    branch = Branch(layer)
    with torch.no_grad():
        _, route = layer(z)
        assert route.ids.tolist() == [[0, 2]]
        before = branch(z)
        original = layer.experts[2](z)
        assert_close(before, original)
        layer.experts[2].down.weight[0, 0].add_(1)
        assert_close(layer.experts[0](z), original)
        after = branch(z)
        change = layer.experts[2](z) - original
        assert_close(change, z * z.sigmoid())
        recovered = (after - before)[0, 0, 0] / change[0, 0, 0]
        assert_close(recovered, route.gates[0, 1], rtol=0, atol=1e-12)
        assert round(recovered.item(), 5) == .45355
        residual = z.new_tensor([[[3, -1]]])
        assert_close((residual + after) - (residual + before), after - before)


def test_03_15_overflow_and_second_choice():
    from step_03_select import select
    from step_04_dispatch import fixture

    layer, z = fixture(1), inputs()
    _, route = layer(z)
    winners = route.ids.flatten()
    assert winners.tolist() == [0, 1, 2, 1]
    assert winners.bincount(minlength=4).tolist() == [1, 2, 1, 0]
    assert_close(route.gates, torch.ones_like(route.gates))
    occupied, overflow = set(), []
    for n, e in enumerate(winners.tolist()):
        if e in occupied:
            overflow.append(n)
        else:
            occupied.add(e)
    assert overflow == [3]
    logits, scores = layer.router(z)
    assert logits[3].tolist() == [-3, 3, 0, -2]
    ranking = select(scores[overflow], 4).ids[0].tolist()
    assert ranking == [1, 2, 3, 0]
    assert ranking[1] in occupied and ranking[2] not in occupied
