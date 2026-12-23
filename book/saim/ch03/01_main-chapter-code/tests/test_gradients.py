"""Compare sparse dispatch with a fully evaluated reference in float64."""
import pytest
import torch

from step_01_experts import inputs
from step_04_dispatch import NaiveMoELayer, fixture
from step_05_gradients import audit


def all_experts(layer, z):
    """Use a dense support mask and evaluate every expert on every row.

    Only the integer choice leaves the graph. Scores, normalization and
    expert outputs remain differentiable, including the input dependence.
    """
    scores = torch.einsum("btd,ed->bte", z, layer.router.proj.weight).sigmoid()
    scores = scores.flatten(0, 1)
    choices = [sorted(range(len(row)), key=lambda i: (-row[i], i))[:layer.k]
               for row in scores.detach().tolist()]
    ids = torch.tensor(choices, dtype=torch.long, device=z.device)
    support = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, ids, True)
    masked = scores * support
    weights = masked / masked.sum(1, keepdim=True)
    outputs = torch.stack([expert(z) for expert in layer.experts], dim=2)
    f = torch.einsum("bte,bted->btd", weights.reshape(outputs.shape[:3]), outputs)
    return f, ids, scores.gather(1, ids), weights.gather(1, ids)


@pytest.mark.parametrize("k", [1, 2, 4])
def test_outputs_and_gradients_against_all_experts(k):
    torch.manual_seed(35)
    layer = NaiveMoELayer(5, 7, experts=4, k=k).double()
    z = torch.randn(3, 2, 5, dtype=torch.float64).transpose(0, 1).requires_grad_()
    assert not z.is_contiguous()
    actual, route = layer(z)
    expected, ids, values, gates = all_experts(layer, z)
    assert route.ids.shape == (6, k) and torch.equal(route.ids, ids)
    torch.testing.assert_close(route.values, values)
    torch.testing.assert_close(route.gates, gates)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)

    # A different loss coefficient at each coordinate exposes row swaps.
    probe = torch.randn_like(z)
    variables = (z, *layer.parameters())
    sparse = torch.autograd.grad((actual * probe).sum(), variables, allow_unused=True)
    dense = torch.autograd.grad((expected * probe).sum(), variables)
    for got, want in zip(sparse, dense):
        if got is None:
            # An unused expert is absent from the sparse graph. Its counterpart
            # in the all-expert calculation receives an explicit zero tensor.
            assert want.count_nonzero().item() == 0
        else:
            torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-12)


def test_one_row_has_two_live_experts_and_opposing_router_derivatives():
    layer = fixture()
    z = inputs()[:1, :1]
    f, route = layer(z)
    assert route.ids.tolist() == [[0, 2]]
    f[0, 0, 0].backward()
    # z = [1, 0], so the first column of dJ/dW equals dJ/dL.
    grad = layer.router.proj.weight.grad
    expected = grad.new_tensor([-.0431961282920157, 0, .0974575785850269, 0])
    torch.testing.assert_close(grad[:, 0], expected, rtol=0, atol=1e-12)
    torch.testing.assert_close(audit(), expected, rtol=0, atol=1e-12)
    assert grad[:, 1].count_nonzero().item() == 0
    for e, expert in enumerate(layer.experts):
        for p in expert.parameters():
            if e in (0, 2):
                assert p.grad is not None and torch.isfinite(p.grad).all()
                assert p.grad.count_nonzero().item() > 0
            else:
                assert p.grad is None


def test_finite_difference_stays_in_one_routing_region():
    layer = fixture()
    z = inputs()[:1, :1]
    f, route = layer(z)
    w = layer.router.proj.weight
    analytic, = torch.autograd.grad(f[0, 0, 0], w)
    h = 1e-5
    with torch.no_grad():
        for e in range(4):
            original = w[e, 0].item()
            samples = []
            for delta in (-h, h):
                w[e, 0] = original + delta
                value, shifted = layer(z)
                assert torch.equal(route.ids, shifted.ids)
                samples.append(value[0, 0, 0].item())
            w[e, 0] = original
            numerical = (samples[1] - samples[0]) / (2 * h)
            assert analytic[e, 0].item() == pytest.approx(numerical, abs=1e-9)


@pytest.mark.parametrize("k", [1, 2])
def test_two_ways_to_lose_router_signal(k):
    layer = fixture(k=k)
    if k == 2:
        layer.experts[2].load_state_dict(layer.experts[0].state_dict())
    f, route = layer(inputs()[:1, :1])
    assert route.ids.tolist() == [[0, 2][:k]]
    f[0, 0, 0].backward()
    grad = layer.router.proj.weight.grad
    assert grad is not None and grad.abs().max().item() < 1e-12
    assert audit(k=k, identical=(k == 2)).abs().max().item() < 1e-12
    assert layer.experts[0].down.weight.grad[0, 0].item() > 0
