"""Check the chosen gate, row order and gradients against a token loop."""
import pytest
import torch
from torch.testing import assert_close

from step_01_top1 import Top1Router, choose, example, probe
from step_02_buckets import buckets
from step_03_dispatch import dispatch, make_bank
from step_04_capacity import Top1MoELayer, fixture


LOGITS = [[2, -1, 1, -2], [-1, 2, 1, -4], [1, 1, 2, -6],
          [-3, 3, 0, -2], [4, -2, 2, -4], [-2, 4, 2, -8]]
IDS = [0, 1, 2, 1, 0, 1]


def test_gate_is_a_probability_over_the_full_bank():
    z = probe()
    assert z.shape == (1, 6, 2) and z.dtype == torch.float64
    router = Top1Router(2, 4).double()
    router.set_example()
    probabilities = z.new_tensor(LOGITS).softmax(dim=1)
    for decision in (example(), router(z)):
        assert decision.ids.dtype == torch.long and decision.ids.tolist() == IDS
        assert_close(decision.probs, probabilities, rtol=0, atol=1e-14)
        assert_close(decision.gates, probabilities[range(6), IDS])
        assert (decision.gates < 1).all()


def test_ties_and_row_shifts():
    logits = torch.tensor([[0., 0., 0., 0.], [-2., 3., 3., 1.]],
                          dtype=torch.float64)
    shifts = logits.new_tensor([[1000.], [-1000.]])
    raw, shifted = choose(logits), choose(logits + shifts)
    assert raw.ids.tolist() == shifted.ids.tolist() == [0, 1]
    assert raw.gates[0].item() == .25
    assert_close(shifted.probs, raw.probs)
    assert_close(shifted.gates, raw.gates)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_logits_are_rejected_even_in_losing_columns(value):
    with pytest.raises(ValueError):
        choose(torch.tensor([[1., value]], dtype=torch.float64))


@pytest.mark.parametrize("shape", [(4,), (0, 4), (3, 0), (1, 2, 4)])
def test_invalid_logit_matrix(shape):
    with pytest.raises(ValueError):
        choose(torch.zeros(shape, dtype=torch.float64))


def test_ordered_partition_keeps_empty_groups():
    ids = torch.tensor(IDS)
    mask, groups = buckets(ids, 4)
    assert mask.dtype == torch.bool
    assert_close(mask, ids[:, None] == torch.arange(4))
    assert [g.tolist() for g in groups] == [[0, 4], [1, 3, 5], [2], []]
    assert all(g.ndim == 1 and g.dtype == torch.long for g in groups)
    assert torch.cat(groups).sort().values.tolist() == list(range(6))


@pytest.mark.parametrize("ids", [[-1, 0], [0, 4], [1., 0.], [True, False]])
def test_invalid_expert_indices(ids):
    with pytest.raises(ValueError):
        buckets(torch.tensor(ids), 4)


def test_scatter_reconstructs_every_coordinate():
    z, route = probe(), example()
    _, groups = buckets(route.ids, 4)
    result = dispatch(z, make_bank(), groups, route.gates)
    # Identity input projections and a down projection of (e+1) I.
    scales = z.new_tensor([1, 2, 3, 2, 1, 2])
    expected = z.square() * z.sigmoid() * (scales * route.gates)[None, :, None]
    assert_close(result, expected, rtol=0, atol=1e-13)
    assert result[0, 5, 1].item() == pytest.approx(6.192873663166591, abs=1e-12)


def token_loop(layer, z, cap, unit):
    """No masks, buckets or scatter. Recompute projection and gate per row."""
    result, winners, accepted = [], [], []
    used = [0] * len(layer.experts)
    for x in z.reshape(-1, z.size(-1)):
        logits = layer.router.proj.weight @ x
        # Python max chooses the first maximum when a pair ties.
        values = logits.detach().tolist()
        e = values.index(max(values))
        p = (logits[e] - torch.logsumexp(logits, dim=0)).exp()
        winners.append(e)
        accepted.append(cap is None or used[e] < cap)
        used[e] += 1
        if accepted[-1]:
            value = layer.experts[e](x)
            result.append(value if unit else p * value)
        else:
            result.append(torch.zeros_like(x))
    return torch.stack(result).reshape_as(z), winners, accepted


@pytest.mark.parametrize("cap,unit", [(None, False), (1, False), (2, False), (2, True)])
def test_sparse_gradients_match_the_token_loop(cap, unit):
    # Distinct widths and a noncontiguous input expose axis mistakes.
    torch.manual_seed(41)
    layer = Top1MoELayer(5, 7, experts=4).double()
    with torch.no_grad():
        w = layer.router.proj.weight
        w.zero_()
        w[:, :2].copy_(w.new_tensor([[2, -1], [-1, 2], [1, 1], [-2, -4]]))
    z = torch.randn(2, 3, 5, dtype=torch.float64)
    z[:, :, :2] = probe().reshape(2, 3, 2)
    z = z.transpose(0, 1).requires_grad_()
    assert not z.is_contiguous()

    expected, ids, accepted = token_loop(layer, z, cap, unit)
    result, route, keep = layer(z, c=cap, unit=unit)
    assert route.ids.tolist() == ids and keep.tolist() == accepted
    assert_close(result, expected, rtol=1e-12, atol=1e-12)

    # Each row and feature gets a distinct incoming derivative.
    delta = torch.randn_like(z)
    params = (z, w, *layer.experts.parameters())
    ref = torch.autograd.grad((expected * delta).sum(), params, allow_unused=True)
    got = torch.autograd.grad((result * delta).sum(), params, allow_unused=True)
    assert got[1] is not None
    if unit:
        # The direct loop used a literal unit. The layer used the connected p/p.
        assert ref[1] is None and got[1].abs().max() < 1e-12
    else:
        assert got[1].abs().max() > 0
    for j, (actual, want) in enumerate(zip(got, ref, strict=True)):
        if j == 1 and unit:
            continue
        if want is None:
            assert actual is None
        else:
            assert_close(actual, want, rtol=1e-10, atol=1e-12)


def test_unused_expert_and_losing_router_row_have_different_gradients():
    layer, z = fixture(), probe()[:, :1]
    f, _, _ = layer(z)
    f[0, 0, 0].backward()
    assert all(p.grad is None for p in layer.experts[3].parameters())
    # The losing logit still participates in the full softmax denominator.
    grad = layer.router.proj.weight.grad
    assert grad[3, 0] < 0 < grad[0, 0]
    assert_close(grad.sum(dim=0), torch.zeros_like(grad[0]), rtol=0, atol=1e-14)


def test_permutation_requires_unique_rows():
    from step_02_buckets import packing

    ids = torch.tensor(IDS)
    _, groups = buckets(ids, 4)
    order, inverse = packing(groups, ids)
    assert order.tolist() == [0, 4, 1, 3, 5, 2]
    assert inverse.tolist() == [0, 2, 5, 3, 1, 4]
    assert torch.equal(probe()[:, order][:, inverse], probe())
    for invalid in (torch.tensor([4]), torch.tensor([6])):
        with pytest.raises(ValueError, match="one copy"):
            packing((groups[0], groups[1], invalid, groups[3]), ids)
    with pytest.raises(ValueError, match="one copy"):
        packing((groups[0], groups[1][:-1], groups[2], groups[3]), ids)
    with pytest.raises(ValueError, match="wrong expert"):
        packing((groups[2], groups[1], groups[0], groups[3]), ids)
    with pytest.raises(ValueError, match="row indices"):
        packing((groups[0].float(), *groups[1:]), ids)


def test_dispatch_rejects_gate_or_expert_axis_mismatch():
    z, route, bank = probe(), example(), make_bank()
    _, groups = buckets(route.ids, 4)
    with pytest.raises(ValueError):
        dispatch(z, bank, groups, route.gates[:, None])
    with pytest.raises(ValueError):
        dispatch(z, bank, groups[:-1], route.gates)


@pytest.mark.parametrize("shape", [(2, 2), (1, 0, 2), (1, 2, 3)])
def test_router_checks_its_input_boundary(shape):
    with pytest.raises(ValueError):
        Top1Router(2, 4).double()(torch.zeros(shape, dtype=torch.float64))
