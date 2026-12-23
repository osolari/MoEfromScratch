"""Executable acceptance checks for Section 1.1."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cost_estimate import dense_ffn_cost
from diagnose_dense_ffn import inspect_case, make_ffn, trace_linear_calls


@pytest.mark.parametrize("hidden_dim, expected", [(16, 256), (32, 512), (64, 1024)])
def test_width_sweep(hidden_dim, expected):
    case = inspect_case(hidden_dim=hidden_dim)
    assert case["params_from_tensors"] == expected
    assert case["macs_each_token"] == [expected] * 4
    assert case["macs_from_calls"] == 4 * expected
    assert case["output_shape"] == [1, 4, 8]
    assert case["negative_control_rejected"]


def test_multi_sequence_batch():
    case = inspect_case(d_model=3, hidden_dim=7, batch_size=2, seq_len=3)
    assert case["output_shape"] == [2, 3, 3]
    assert case["macs_each_token"] == [42] * 6
    assert case["macs_from_calls"] == 252


def test_single_token():
    case = inspect_case(batch_size=1, seq_len=1)
    assert case["macs_from_calls"] == 512


@pytest.mark.parametrize("dims", [(0, 32, 4), (8, 0, 4), (8, 32, 0), (-1, 32, 4)])
def test_invalid_dimensions(dims):
    with pytest.raises(ValueError):
        dense_ffn_cost(*dims)


def test_zero_activation_does_not_remove_dense_work():
    ffn = make_ffn(8, 32)
    x = torch.zeros(1, 4, 8)
    with torch.no_grad():
        y, calls = trace_linear_calls(ffn, x)
    assert torch.count_nonzero(y) == 0
    assert len(calls) == 2
    assert sum(c["macs"] for c in calls) == 2048


def test_explicit_weights_and_manual_math():
    ffn = make_ffn(2, 3)
    with torch.no_grad():
        ffn[0].weight.copy_(torch.tensor([[1., 0.], [0., 1.], [1., -1.]]))
        ffn[2].weight.copy_(torch.tensor([[1., 2., 0.], [0., 1., 1.]]))
        y, calls = trace_linear_calls(ffn, torch.tensor([[[2., 1.], [-1., 2.]]]))
    torch.testing.assert_close(y, torch.tensor([[[4., 2.], [4., 2.]]]))
    assert sum(c["macs"] for c in calls) == 24
