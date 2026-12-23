"""Checks of the Introduction's local gradient identities and Exercise 1.13."""
import torch
from exercise_solutions import bank_size
from step_02_experts import selected_outputs
from step_03_weighted import story_inputs, story_experts, topk_gates, weighted_mix


def test_bank_size_inclusive_projection_counts():
    assert bank_size() == [(4096, 1024, .25, 64, 4160, 1088),
                           (8192, 1024, .125, 128, 8320, 1152)]


def test_selected_affinity_derivative():
    x, scores = story_inputs()
    x, scores = x[:, :1], scores[:1].clone().requires_grad_()
    experts = story_experts()
    ids, gates = topk_gates(scores, 2)
    f = weighted_mix(x, experts, ids, gates)[0, 0]
    delta = f.new_tensor([.7, -1.2])
    grad, = torch.autograd.grad((f * delta).sum(), scores)
    with torch.no_grad():
        outputs = selected_outputs(x, experts, ids)[0]
        q = scores.gather(1, ids).sum()
        expected = ((outputs - f) @ delta) / q
        full = torch.zeros_like(scores).scatter(1, ids, expected[None])
    torch.testing.assert_close(grad, full, rtol=0, atol=1e-12)


def test_normalized_top_one_has_zero_local_affinity_gradient():
    x, scores = story_inputs()
    scores = scores.clone().requires_grad_()
    ids, gates = topk_gates(scores, 1)
    f = weighted_mix(x, story_experts(), ids, gates)
    grad, = torch.autograd.grad(f.sum(), scores)
    torch.testing.assert_close(grad, torch.zeros_like(grad), rtol=0, atol=1e-12)


def test_expert_parameter_derivative_matches_gate_scaled_local_jacobian():
    x, scores = story_inputs()
    x, scores = x[:, :1], scores[:1]
    experts = story_experts()
    ids, gates = topk_gates(scores, 2)
    delta = x.new_tensor([.7, -1.2])
    params = tuple(m[2].weight for m in experts)
    f = weighted_mix(x, experts, ids, gates)[0, 0]
    grads = torch.autograd.grad((f * delta).sum(), params, allow_unused=True)
    for e, grad in enumerate(grads):
        if e not in ids[0].tolist():
            assert grad is None or not torch.count_nonzero(grad)
            continue
        j = ids[0].tolist().index(e)
        activation = experts[e][1](experts[e][0](x[0, 0])).detach()
        expected = gates[0, j] * torch.outer(delta, activation)
        torch.testing.assert_close(grad, expected, rtol=0, atol=1e-12)
