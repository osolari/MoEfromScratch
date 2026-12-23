"""Compare the demonstrations with independent values or failure cases."""
import pytest
import torch

from step_01_experts import inputs
from step_02_router import example_scores
from step_03_select import select
from step_04_dispatch import fixture, trace_calls
from step_05_gradients import router_step


def test_square_logits_and_shift():
    logits, scores = example_scores()
    expected = logits.new_tensor([[2, -1, 1, -2], [-1, 2, 1, -4],
                                  [1, 1, 2, -6], [-3, 3, 0, -2]])
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)
    torch.testing.assert_close(scores, expected.sigmoid())
    before = select(scores, 2)
    after = select((logits + 1).sigmoid(), 2)
    assert torch.equal(before.ids, after.ids)
    assert before.gates[0, 0].item() == pytest.approx(.5464491031607007, abs=1e-12)
    assert after.gates[0, 0].item() == pytest.approx(.519575, abs=1e-6)
    for x in (logits, logits + 1):
        gates = select(x.softmax(dim=1), 2).gates
        assert gates[0, 0].item() == pytest.approx(.7310585786300049, abs=1e-12)


def test_square_slot_matrix_needs_a_column_denominator():
    values = torch.tensor([[.9, .6], [.6, .4]], dtype=torch.float64)
    expected = values.new_tensor([[.6, .4], [.6, .4]])
    torch.testing.assert_close(select(values, 2).gates, expected)
    wrong = values / values.sum(dim=1)
    torch.testing.assert_close(wrong, values.new_tensor([[.6, .6], [.4, .4]]))


def test_trace_observes_calls_without_leaving_a_hook():
    layer, z = fixture(), inputs()
    result, route, calls = trace_calls(layer, z)
    assert calls == [0, 2, 1, 2, 2, 0, 1, 2]
    layer(z)
    assert len(calls) == 8
    outputs = torch.stack([layer.experts[i](z[0, 0]) for i in [0, 2]])
    assert result[0, 0, 0].item() == pytest.approx(1.394203126589409, abs=1e-12)
    swapped = route.gates[0].flip(0) @ outputs
    assert swapped[0].item() == pytest.approx(1.53003118793061, abs=1e-12)


def test_matrix_chain_rule_with_distinct_expert_outputs():
    # Omit row 2, where selection changes at the cutoff.
    z = inputs().reshape(4, 2)[[0, 1, 3]].unsqueeze(0)
    layer = fixture()
    f, route = layer(z)
    delta = f.new_tensor([[[1., 3.], [-2., 1.], [3., -4.]]])
    grad, = torch.autograd.grad((f * delta).sum(), layer.router.proj.weight)
    with torch.no_grad():
        expert = torch.stack([m(z[0]) for m in layer.experts], dim=1)
        dot = ((expert - f[0, :, None, :]) * delta[0, :, None, :]).sum(-1)
        selected = torch.zeros_like(dot).scatter(1, route.ids, route.values)
        dlogit = selected * (1 - selected) * dot / selected.sum(1, keepdim=True)
        torch.testing.assert_close(grad, dlogit.T @ z[0], atol=1e-12, rtol=0)


def test_step_reweights_without_switching_experts():
    gates, value = router_step()
    p = .5544195406675343
    torch.testing.assert_close(gates, gates.new_tensor([p, 1-p]), atol=1e-12, rtol=0)
    assert value.item() == pytest.approx(1.382549413159799, abs=1e-12)
