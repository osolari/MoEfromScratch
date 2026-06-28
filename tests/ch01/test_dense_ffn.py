"""Tests for the dense FFN block and its cost accounting (Section 1.1)."""

from __future__ import annotations

import pytest
import torch

from moe_from_scratch.ch01 import DenseFFN, dense_ffn_cost


def test_dense_ffn_cost_mini_example():
    # The brief's mini-example: N=4 tokens, D=8, expansion factor 4.
    cost = dense_ffn_cost(n_tokens=4, d_model=8, hidden=32)
    assert cost.params == 2 * 8 * 32
    assert cost.mads_per_token == 2 * 8 * 32
    assert cost.total_mads == 4 * 2 * 8 * 32  # 2048


def test_dense_ffn_cost_increases_in_hidden():
    """The Section 1.1 falsifiable diagnostic: cost is strictly increasing in H."""
    totals = [
        dense_ffn_cost(n_tokens=4, d_model=8, hidden=h).total_mads
        for h in (16, 32, 64, 128, 256)
    ]
    assert all(b > a for a, b in zip(totals, totals[1:]))


def test_dense_ffn_cost_linear_in_hidden():
    # Doubling H doubles MADs.
    base = dense_ffn_cost(n_tokens=4, d_model=8, hidden=32).total_mads
    doubled = dense_ffn_cost(n_tokens=4, d_model=8, hidden=64).total_mads
    assert doubled == 2 * base


def test_dense_ffn_cost_linear_in_tokens():
    # Doubling N doubles MADs.
    base = dense_ffn_cost(n_tokens=4, d_model=8, hidden=32).total_mads
    doubled = dense_ffn_cost(n_tokens=8, d_model=8, hidden=32).total_mads
    assert doubled == 2 * base


@pytest.mark.parametrize("bad", [(0, 8, 32), (4, 0, 32), (4, 8, 0), (-1, 8, 32)])
def test_dense_ffn_cost_rejects_nonpositive(bad):
    n, d, h = bad
    with pytest.raises(ValueError):
        dense_ffn_cost(n_tokens=n, d_model=d, hidden=h)


def test_dense_ffn_preserves_decoder_interface_shape():
    """Chapter-level invariant: the block has interface (B, T, D) -> (B, T, D)."""
    torch.manual_seed(0)
    block = DenseFFN(d_model=8, hidden=32)
    x = torch.randn(2, 4, 8)
    y = block(x)
    assert y.shape == x.shape


def test_dense_ffn_parameters_match_cost_formula():
    block = DenseFFN(d_model=8, hidden=32)
    cost = dense_ffn_cost(n_tokens=4, d_model=8, hidden=32)
    # Linear(no bias) parameter count is in_features * out_features.
    assert sum(p.numel() for p in block.parameters()) == cost.params


def test_dense_ffn_gradients_flow_to_both_projections():
    torch.manual_seed(0)
    block = DenseFFN(d_model=8, hidden=32)
    x = torch.randn(1, 4, 8, requires_grad=True)
    block(x).sum().backward()
    assert block.up.weight.grad is not None
    assert block.down.weight.grad is not None
    assert block.up.weight.grad.abs().sum() > 0
    assert block.down.weight.grad.abs().sum() > 0
