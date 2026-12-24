"""Check score rows, tie breaking, and the exact order of expert calls."""
from math import exp

import pytest
import torch

from step_01_experts import ExpertMLP, inputs
from step_02_router import Router
from step_03_select import select
from step_04_dispatch import NaiveMoELayer, fixture


def test_expert_is_the_chapter_2_ffn():
    torch.manual_seed(33)
    expert = ExpertMLP(5, 7).double()
    z = torch.randn(2, 3, 5, dtype=torch.float64)
    a = z @ expert.gate.weight.T
    h = (a * a.sigmoid()) * (z @ expert.up.weight.T)
    torch.testing.assert_close(expert(z), h @ expert.down.weight.T)
    assert sum(p.numel() for p in expert.parameters()) == 3 * 5 * 7


def test_router_keeps_the_batch_and_time_order():
    torch.manual_seed(34)
    router = Router(5, 4).double()
    z = torch.randn(3, 2, 5, dtype=torch.float64).transpose(0, 1)
    logits, scores = router(z)
    assert logits.shape == scores.shape == (6, 4)
    for b in range(2):
        for t in range(3):
            expected = router.proj.weight @ z[b, t]
            torch.testing.assert_close(logits[3 * b + t], expected)
            torch.testing.assert_close(scores[3 * b + t], expected.sigmoid())


def test_boundary_tie_favors_the_smaller_id():
    # Row 2 of the worked example, with a tiny change to logit 1.
    logits = torch.tensor([[1., 1., 2., -6.]] * 3, dtype=torch.float64)
    logits[0, 1] -= 1e-5
    logits[2, 1] += 1e-5
    route = select(logits.sigmoid(), 2)
    assert route.ids.tolist() == [[2, 0], [2, 0], [2, 1]]
    assert not route.ids.requires_grad
    same = select(torch.full((1, 4), .5), 3)
    assert same.ids.tolist() == [[0, 1, 2]]
    torch.testing.assert_close(same.gates, torch.full((1, 3), 1 / 3))


@pytest.mark.parametrize("k", [0, -1, 5, 2.0, True])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        select(torch.full((2, 4), .5), k)
    with pytest.raises(ValueError):
        NaiveMoELayer(2, 2, k=k)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_affinity_anywhere_in_the_row(bad):
    with pytest.raises(ValueError):
        select(torch.tensor([[.8, .4, bad]]), 2)


def test_zero_total_in_one_row_is_an_error():
    with pytest.raises(ValueError):
        select(torch.tensor([[.2, .8], [0., 0.]]), 2)


def test_every_selected_pair_produces_one_physical_call():
    layer, z = fixture(), inputs()
    calls = []

    def log_expert(e):
        def record(module, args, output):
            calls.append((e, args[0].detach().reshape(-1).tolist()))
        return record

    hooks = [expert.register_forward_hook(log_expert(e))
             for e, expert in enumerate(layer.experts)]
    try:
        f, route = layer(z)
    finally:
        for hook in hooks:
            hook.remove()

    expected = [[0, 2], [1, 2], [2, 0], [1, 2]]
    assert route.ids.tolist() == expected
    rows = [[1, 0], [0, 1], [1, 1], [-1, 1]]
    assert calls == [(e, x) for x, ids in zip(rows, expected) for e in ids]
    assert [sum(e == i for e, _ in calls) for i in range(4)] == [2, 2, 4, 0]
    assert f.shape == z.shape == (2, 2, 2)
    assert f.dtype == z.dtype == torch.float64
    assert f[0, 0, 0].item() == pytest.approx(1.394203126589409, abs=1e-12)
    assert f[0, 0, 1].item() == 0


def test_all_four_hand_inputs_including_the_negative_coordinate():
    # The fixture uses identity gate/up matrices and a scaled identity down.
    # Compare all eight coordinates with scalar arithmetic.
    f, route = fixture()(inputs())
    logits = [[2, -1, 1, -2], [-1, 2, 1, -4],
              [1, 1, 2, -6], [-3, 3, 0, -2]]
    rows = [[1, 0], [0, 1], [1, 1], [-1, 1]]
    expected = []
    for n, (z, row) in enumerate(zip(rows, logits)):
        ids = sorted(range(4), key=lambda i: (-row[i], i))[:2]
        values = [1 / (1 + exp(-row[e])) for e in ids]
        gates = [v / sum(values) for v in values]
        assert route.gates[n].tolist() == pytest.approx(gates, abs=1e-12)
        scale = sum((e + 1) * g for e, g in zip(ids, gates))
        expected.append([scale * x * x / (1 + exp(-x)) for x in z])
    torch.testing.assert_close(f.reshape(4, 2), f.new_tensor(expected),
                               rtol=0, atol=1e-12)


@pytest.mark.parametrize("shape", [(3, 2), (2, 3, 4), (0, 3, 2), (2, 0, 2)])
def test_router_rejects_wrong_or_empty_input(shape):
    with pytest.raises(ValueError):
        fixture()(torch.zeros(shape, dtype=torch.float64))


def test_nonfinite_logits_are_rejected_before_sigmoid_saturation():
    z = inputs()
    z[0, 0, 0] = float("inf")
    with pytest.raises(ValueError):
        fixture()(z)


def test_selection_requires_nonempty_floating_matrix():
    for bad in (torch.ones(4), torch.ones(1, 1, 4), torch.ones(0, 4),
                torch.ones(1, 4, dtype=torch.long)):
        with pytest.raises(ValueError):
            select(bad, 2)


@pytest.mark.parametrize("dtype,v", [(torch.float64, -709.), (torch.float32, -88.),
                                      (torch.float16, -14.), (torch.bfloat16, -88.)])
def test_extreme_router_backward_through_layer(dtype, v):
    layer = NaiveMoELayer(1, 1, experts=2, k=2).to(dtype)
    with torch.no_grad():
        layer.router.proj.weight.fill_(v)
    _, route = layer(torch.ones(1, 1, 1, dtype=dtype))
    assert route.ids.tolist() == [[0, 1]]
    assert route.gates.tolist() == [[.5, .5]]
    gradient, = torch.autograd.grad(10 * route.gates[0, 0], layer.router.proj.weight)
    assert torch.equal(gradient, gradient.new_tensor([[2.5], [-2.5]]))


def test_score_only_gradient_guard_and_partial_underflow():
    x = torch.tensor([[-88., -89., -90.]], requires_grad=True)
    with pytest.raises(ValueError, match="logits"):
        select(x.sigmoid(), 2)
    with pytest.raises(ValueError, match="original"):
        select(x.sigmoid(), 2, logits=x+1)
    route = select(x.sigmoid(), 2, logits=x)
    assert route.ids.tolist() == [[0, 1]]
    torch.testing.assert_close(route.gates, x[:, :2].softmax(1))
    z = x.new_full((1, 2), -1000.)
    with pytest.raises(ValueError, match="sum"):
        select(z.sigmoid(), 2, logits=z)


def test_saturated_scores_keep_lower_id_rule():
    logits = torch.tensor([[42., 43., 44.]], dtype=torch.float64)
    route = select(logits.sigmoid(), 2, logits=logits)
    assert route.ids.tolist() == [[0, 1]] and route.gates.tolist() == [[.5, .5]]
