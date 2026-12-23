import pytest
import torch
from conditional_compute import conditional_ffn
from diagnose_tiny_routing_story import diagnose
from tiny_routing_story import story_inputs, story_experts, topk_gates, weighted_ffn


def test_hand_calculation_and_independent_reference():
    r = diagnose()
    assert r["manual_max_abs_error"] < 1e-12
    assert r["dense_reference_max_abs_error"] < 1e-12
    assert r["calls_per_expert"] == [2, 2, 2, 2]


def test_gate_mass_and_order():
    _, s = story_inputs()
    ids, gates = topk_gates(s, 2)
    assert ids.tolist() == [[0, 2], [1, 3], [0, 1], [2, 3]]
    torch.testing.assert_close(gates.sum(-1), torch.ones(4, dtype=s.dtype))
    assert (gates[:, 0] > gates[:, 1]).all()


def test_top1_and_topall_boundaries():
    x, s = story_inputs()
    experts = story_experts()
    ids, gates = topk_gates(s, 1)
    assert torch.equal(gates, torch.ones_like(gates))
    torch.testing.assert_close(weighted_ffn(x, experts, ids, gates), conditional_ffn(x, experts, ids))
    ids, gates = topk_gates(s, 4)
    all_outputs = torch.stack([e(x) for e in experts], dim=-2)
    expected = (all_outputs * (s/s.sum(-1, keepdim=True))[None, :, :, None]).sum(-2)
    torch.testing.assert_close(weighted_ffn(x, experts, ids, gates), expected)


def test_equal_scores_reduce_to_equal_average():
    x, s = story_inputs()
    experts = story_experts()
    ids, gates = topk_gates(torch.ones_like(s), 2)
    torch.testing.assert_close(weighted_ffn(x, experts, ids, gates), conditional_ffn(x, experts, ids))


def test_slot_permutation_invariance_and_shape():
    x, s = story_inputs()
    x = x.reshape(2, 2, 2)
    experts = story_experts()
    ids, gates = topk_gates(s, 2)
    out = weighted_ffn(x, experts, ids, gates)
    assert out.shape == x.shape
    torch.testing.assert_close(out, weighted_ffn(x, experts, ids.flip(-1), gates.flip(-1)))


def test_gradients_follow_selected_scores_and_experts():
    x, s = story_inputs()
    x = x[:, :1].clone().requires_grad_()
    s = s[:1].clone().requires_grad_()
    experts = story_experts()
    ids, gates = topk_gates(s, 2)
    weighted_ffn(x, experts, ids, gates).sum().backward()
    assert torch.isfinite(x.grad).all()
    assert (s.grad[0, [0, 2]].abs() > 0).all()
    assert torch.equal(s.grad[0, [1, 3]], torch.zeros(2, dtype=s.dtype))
    for i, expert in enumerate(experts):
        for p in expert.parameters():
            if i in (0, 2):
                assert p.grad is not None and torch.isfinite(p.grad).all()
            else:
                assert p.grad is None


@pytest.mark.parametrize("scores,k", [([[0., 0.]], 1), ([[-1., 1.]], 1),
                                      ([[float('nan'), 1.]], 1), ([[1., 2.]], 0),
                                      ([[1., 2.]], 3)])
def test_invalid_affinities(scores, k):
    with pytest.raises(ValueError):
        topk_gates(torch.tensor(scores), k)


def test_wrong_normalization_is_rejected():
    x, s = story_inputs()
    ids, _ = topk_gates(s, 2)
    wrong = (s/s.sum(-1, keepdim=True)).gather(1, ids)
    assert (wrong.sum(-1) < 1).all()
    with pytest.raises(ValueError):
        weighted_ffn(x, story_experts(), ids, wrong)


def test_duplicate_ids_are_rejected():
    x, s = story_inputs()
    ids, gates = topk_gates(s, 2)
    ids[0, 1] = ids[0, 0]
    with pytest.raises(ValueError):
        weighted_ffn(x, story_experts(), ids, gates)


def test_gate_scales_expert_slots_not_feature_columns():
    x, s = story_inputs()
    experts = story_experts()
    ids, gates = topk_gates(s, 2)
    outputs = torch.stack([experts[int(i)](x[0, 0]) for i in ids[0]])
    correct = (gates[0, :, None] * outputs).sum(0)
    wrong = (gates[0] * outputs).sum(0)  # silently broadcasts over D=K
    torch.testing.assert_close(correct, torch.tensor([66/17, 26/17], dtype=x.dtype))
    assert not torch.allclose(correct, wrong)
