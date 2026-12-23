import pytest
import torch
from conditional_compute import (conditional_ffn, example_scores, expert_cost,
                                 make_experts, select_experts)
from diagnose_conditional_compute import diagnose


@pytest.mark.parametrize("e,frac,total", [(4, .5, 2048), (16, .125, 8192)])
def test_cost_and_actual_dispatch(e, frac, total):
    r = diagnose(e)
    assert r['active_expert_fraction'] == frac
    assert r['observed_total_expert_weights'] == total
    assert r['active_expert_weights_per_token'] == 1024
    assert r['observed_batch_expert_macs'] == 4096
    assert r['calls_by_expert'] == [2, 2, 2, 2] + [0] * (e - 4)
    assert r['unique_expert_weights_used_batch'] == 2048
    assert r['selected_ids'] == [[0, 2], [1, 3], [0, 1], [2, 3]]
    assert r['max_abs_error_vs_dense_oracle'] < 1e-6


@pytest.mark.parametrize("k", [1, 4])
def test_k_boundary(k):
    r = diagnose(4, k)
    assert r['active_expert_fraction'] == k / 4
    assert sum(r['calls_by_expert']) == 4 * k
    assert r['observed_batch_expert_macs'] == 4 * k * 512


@pytest.mark.parametrize("k", [0, 5])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        select_experts(example_scores(), k)
    with pytest.raises(ValueError):
        expert_cost(8, 32, 4, 4, k)


def test_reject_duplicate_expert_selection():
    with pytest.raises(ValueError):
        conditional_ffn(torch.ones(1, 1, 8), make_experts(8, 32, 4),
                        torch.tensor([[0, 0]]))


def test_selected_only_gradients():
    torch.manual_seed(17)
    x = torch.randn(1, 1, 8, requires_grad=True)
    experts = make_experts(8, 32, 4)
    conditional_ffn(x, experts, torch.tensor([[0, 2]])).square().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for i, expert in enumerate(experts):
        for p in expert.parameters():
            if i in (0, 2):
                assert p.grad is not None and torch.isfinite(p.grad).all()
            else:
                assert p.grad is None


def test_fixed_numeric_output():
    # One-dimensional linear/ReLU/linear experts with known outputs.
    experts = make_experts(1, 1, 4)
    with torch.no_grad():
        for i, expert in enumerate(experts):
            expert[0].weight.fill_(1)
            expert[2].weight.fill_(i + 1)
    x = torch.tensor([[[2.0], [3.0]]])
    y = conditional_ffn(x, experts, torch.tensor([[0, 2], [1, 3]]))
    torch.testing.assert_close(y, torch.tensor([[[4.0], [9.0]]]))
