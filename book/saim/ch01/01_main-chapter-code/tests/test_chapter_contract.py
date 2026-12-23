import pytest
import torch
from chapter_contract import DEFAULT, SMOKE, config_summary, trace_moe, check_trace
from tiny_routing_story import story_inputs, story_experts, weighted_ffn, topk_gates
from diagnose_chapter_contract import diagnose


def example():
    x, scores = story_inputs()
    return x, scores, trace_moe(x, scores, story_experts(), 2)


def test_transparent_interface():
    x, scores, trace = example()
    check_trace(x, scores, trace, 2)
    ids, gates = topk_gates(scores, 2)
    torch.testing.assert_close(trace.branch, weighted_ffn(x, story_experts(), ids, gates))
    assert trace.branch.shape == x.shape


def test_batch_axes_restored():
    x, scores = story_inputs()
    x = x.reshape(2, 2, 2)
    trace = trace_moe(x, scores, story_experts(), 2)
    check_trace(x, scores, trace, 2)
    assert trace.branch.shape == (2, 2, 2)


def test_wrong_number_of_scores():
    x, scores = story_inputs()
    with pytest.raises(ValueError):
        trace_moe(x, scores[:, :3], story_experts(), 2)


def test_swapped_gate_negative_control():
    x, scores, trace = example()
    wrong = trace._replace(gates=trace.gates.flip(-1))
    torch.testing.assert_close(wrong.gates.sum(-1), trace.gates.sum(-1))
    with pytest.raises(AssertionError):
        check_trace(x, scores, wrong, 2)


def test_wrong_selected_experts():
    x, scores, trace = example()
    ids = trace.ids.clone()
    ids[0, 0] = 1
    wrong = trace._replace(ids=ids)
    with pytest.raises(AssertionError):
        check_trace(x, scores, wrong, 2)


def test_wrong_output_shape():
    x, scores, trace = example()
    with pytest.raises(AssertionError):
        check_trace(x, scores, trace._replace(branch=trace.branch.squeeze(0)), 2)


def test_default_config():
    s = config_summary(DEFAULT)
    assert s == dict(head_dim=64, dense_layers=1, moe_layers=5,
                     routed_fraction=0.125, routed_calls_per_token=10,
                     shared_calls_per_token=10)


def test_smoke_config():
    s = config_summary(SMOKE)
    assert s == dict(head_dim=32, dense_layers=1, moe_layers=1,
                     routed_fraction=0.5, routed_calls_per_token=2,
                     shared_calls_per_token=1)


@pytest.mark.parametrize('change', [
    {'routed_experts_per_token': 5}, {'d_model': 127},
    {'dense_prefix_layers': 2}, {'n_shared_experts': 0},
    {'n_layer': True}, {'block_size': 0}, {'unknown': 1},
])
def test_invalid_config(change):
    with pytest.raises(ValueError):
        config_summary(SMOKE | change)


def test_chapter_diagnostic():
    result = diagnose()
    assert result['oracle_max_abs_error'] < 1e-12
    assert result['expert_calls'] == 8
    assert result['swapped_gate_control_rejected']
    assert result['invalid_top_k_config_rejected']


def test_top1_exercise():
    x, scores = story_inputs()
    trace = trace_moe(x, scores, story_experts(), 1)
    check_trace(x, scores, trace, 1)
    torch.testing.assert_close(trace.gates, torch.ones_like(trace.gates))
    assert trace.ids[0, 0] == 0
    torch.testing.assert_close(trace.branch[0, 0], x.new_tensor([2., 2.]))


def test_reshape_exercise_preserves_flattened_values():
    x, scores, reference = example()
    changed = x.reshape(2, 2, 2)
    trace = trace_moe(changed, scores, story_experts(), 2)
    check_trace(changed, scores, trace, 2)
    torch.testing.assert_close(trace.branch.reshape_as(x), reference.branch)
