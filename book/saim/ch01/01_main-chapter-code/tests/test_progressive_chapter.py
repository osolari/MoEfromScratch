"""Independent and regression checks for the reader's cumulative implementation."""
import pytest
import torch
import step_01_dense as dense
import step_02_experts as bank
import step_03_weighted as weighted
import step_04_trace as tracing
import step_05_config as config
from conditional_compute import conditional_ffn
from tiny_routing_story import weighted_ffn
from chapter_contract import check_trace as independent_check, config_summary as legacy_summary


def test_dense_explicit_projection_matches_module_and_cost():
    torch.manual_seed(2026)
    x = dense.width8_inputs().requires_grad_()
    ffn = dense.make_ffn(8, 32)
    z = x.reshape(-1, 8) @ ffn[0].weight.T
    a = z.clamp_min(0)
    y = (a @ ffn[2].weight.T).reshape_as(x)
    torch.testing.assert_close(y, ffn(x))
    assert z.shape == (4, 32)
    assert sum(p.numel() for p in ffn.parameters()) == 512
    assert dense.dense_ffn_cost(8, 32, 4)["macs_batch"] == 2048
    y.square().sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all()
               for p in ffn.parameters())


def test_dense_token_independence():
    x = dense.width8_inputs()
    ffn = dense.make_ffn(8, 32)
    modified = x.clone()
    modified[0, 0, 0] += 1
    torch.testing.assert_close(ffn(modified)[:, 1:], ffn(x)[:, 1:])


@pytest.mark.parametrize('n_experts', [4, 16])
@pytest.mark.parametrize('k', [1, 2, 4])
def test_selected_calls_and_equal_mix(n_experts, k):
    x = dense.width8_inputs()
    experts = bank.make_experts(8, 32, n_experts)
    ids = bank.select_experts(bank.example_scores(n_experts), k)
    calls = [0] * n_experts
    def record(i):
        def hook(module, inputs, output):
            calls[i] += 1
        return hook
    hooks = [m.register_forward_hook(record(i)) for i, m in enumerate(experts)]
    try:
        f = bank.equal_mix(x, experts, ids)
    finally:
        for handle in hooks:
            handle.remove()
    assert sum(calls) == 4*k
    assert calls == torch.bincount(ids.flatten(), minlength=n_experts).tolist()
    torch.testing.assert_close(f, conditional_ffn(x, experts, ids))
    all_outputs = torch.stack([m(x.reshape(-1, 8)) for m in experts], dim=1)
    expected = all_outputs.gather(1, ids[..., None].expand(-1, -1, 8)).mean(1)
    torch.testing.assert_close(f.reshape(-1, 8), expected)


def test_bank_expansion_retains_weights_and_outputs():
    x = dense.width8_inputs()
    experts = bank.make_experts(8, 32, 4)
    ids = bank.select_experts(bank.example_scores(), 2)
    f = bank.equal_mix(x, experts, ids)
    experts.extend(bank.make_experts(8, 32, 12))
    ids2 = bank.select_experts(bank.example_scores(16), 2)
    assert torch.equal(ids, ids2)
    torch.testing.assert_close(f, bank.equal_mix(x, experts, ids2))


def test_weighted_matches_manual_legacy_and_all_experts():
    x, s = weighted.story_inputs()
    experts = weighted.story_experts()
    ids, gates = weighted.topk_gates(s, 2)
    f = weighted.weighted_mix(x, experts, ids, gates)
    torch.testing.assert_close(f.reshape(-1, 2), weighted.hand_reference(), rtol=0, atol=1e-12)
    torch.testing.assert_close(f, weighted_ffn(x, experts, ids, gates))
    full = torch.stack([m(x.reshape(-1, 2)) for m in experts], dim=1)
    dense_gates = torch.zeros_like(s).scatter(1, ids, gates)
    torch.testing.assert_close(f.reshape(-1, 2), (dense_gates[..., None]*full).sum(1))


def test_equal_affinities_reduce_to_equal_average():
    x, _ = weighted.story_inputs()
    experts = weighted.story_experts()
    ids, gates = weighted.topk_gates(torch.ones(4, 4, dtype=x.dtype), 2)
    torch.testing.assert_close(weighted.weighted_mix(x, experts, ids, gates),
                               bank.equal_mix(x, experts, ids))


@pytest.mark.parametrize('bad', [-1., float('nan'), float('inf'), 0.])
def test_invalid_affinity_rows(bad):
    with pytest.raises(ValueError):
        weighted.topk_gates(torch.full((4, 4), bad), 2)


def test_bad_expert_ids_and_unnormalized_gates():
    x, s = weighted.story_inputs()
    experts = weighted.story_experts()
    ids, gates = weighted.topk_gates(s, 2)
    with pytest.raises(ValueError):
        bank.selected_outputs(x, experts, ids[:, :1].expand(-1, 2))
    with pytest.raises(ValueError):
        weighted.weighted_mix(x, experts, ids, gates * .85)


def test_broadcast_negative_control():
    x, s = weighted.story_inputs()
    ids, gates = weighted.topk_gates(s, 2)
    u = bank.selected_outputs(x, weighted.story_experts(), ids)[0]
    good = (gates[0, :, None] * u).sum(0)
    bad = (gates[0] * u).sum(0)
    assert good.shape == bad.shape
    torch.testing.assert_close(bad, torch.tensor([72/17, 24/17], dtype=x.dtype))
    assert not torch.allclose(good, bad)


def test_trace_gate_permutation_and_residual():
    x, s = weighted.story_inputs()
    trace = tracing.trace_moe(x, s, weighted.story_experts(), 2)
    tracing.check_trace(x, s, trace, 2)
    with pytest.raises(AssertionError):
        tracing.check_trace(x, s, trace._replace(gates=trace.gates.flip(-1)), 2)
    torch.testing.assert_close((x+trace.branch)[0, 0],
                               torch.tensor([100/17,43/17], dtype=x.dtype))


@pytest.mark.parametrize("check", [tracing.check_trace, independent_check])
@pytest.mark.parametrize("gap", [0., 1e-11, 1e-9, 1e-4])
def test_selected_values_are_exact_even_for_a_near_tie(check, gap):
    x = weighted.story_inputs()[0][:, :1]
    scores = x.new_tensor([[.5, .5-gap, .2, .1]])
    experts = weighted.story_experts()
    trace = tracing.trace_moe(x, scores, experts, 1)
    check(x, scores, trace, 1)
    alternate = 1 - trace.ids
    changed = trace._replace(ids=alternate, branch=weighted.weighted_mix(
        x, experts, alternate, trace.gates))
    assert not torch.equal(trace.branch, changed.branch)
    if gap == 0:
        check(x, scores, changed, 1)
    else:
        with pytest.raises(AssertionError):
            check(x, scores, changed, 1)


@pytest.mark.parametrize("check", [tracing.check_trace, independent_check])
def test_score_multiset_accepts_a_joint_permutation(check):
    x, scores = weighted.story_inputs()
    trace = tracing.trace_moe(x, scores, weighted.story_experts(), 2)
    swapped = trace._replace(ids=trace.ids.flip(1), gates=trace.gates.flip(1))
    check(x, scores, swapped, 2)


def test_top_one_and_reshape():
    x, s = weighted.story_inputs()
    experts = weighted.story_experts()
    one = tracing.trace_moe(x, s, experts, 1)
    assert torch.equal(one.gates, torch.ones_like(one.gates))
    torch.testing.assert_close(one.branch[0, 0], torch.tensor([2., 2.], dtype=x.dtype))
    reshaped = tracing.trace_moe(x.reshape(2, 2, 2), s, experts, 2)
    assert reshaped.branch.shape == (2,2,2)
    torch.testing.assert_close(reshaped.branch.reshape(-1, 2), weighted.hand_reference())


@pytest.mark.parametrize('cfg', [config.SMOKE, config.DEFAULT])
def test_configuration_matches_reference(cfg):
    assert config.config_summary(cfg) == legacy_summary(cfg)
    with pytest.raises(ValueError):
        config.config_summary(dict(cfg, routed_experts_per_token=cfg['n_routed_experts']+1))
