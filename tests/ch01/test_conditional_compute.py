"""Tests for the conditional-compute accounting (Section 1.2)."""

from __future__ import annotations

import math

import pytest
import torch

from moe_from_scratch.ch01 import (
    dense_ffn_cost,
    expert_bank_cost,
    topk_expert_ids,
)


# ---------- expert_bank_cost ----------

def test_mini_example_e4_k2_active_fraction():
    """Section 1.2 mini-example: 4 experts, top-2 -> K/E = 0.5."""
    c = expert_bank_cost(n_tokens=4, d_model=8, hidden=32, n_experts=4, top_k=2)
    assert c.expert_params == 2 * 8 * 32           # 512 per expert
    assert c.bank_params == 4 * 512                 # 2048
    assert c.active_params_per_token == 2 * 512     # 1024
    assert math.isclose(c.active_fraction, 0.5)
    assert c.active_mads == 4 * 2 * 512             # N * K * (2DH)


def test_growing_e_keeps_per_token_compute_constant():
    """E=4,K=2 vs E=16,K=2: bank grows; per-token cost is unchanged."""
    small = expert_bank_cost(n_tokens=4, d_model=8, hidden=32, n_experts=4,  top_k=2)
    big   = expert_bank_cost(n_tokens=4, d_model=8, hidden=32, n_experts=16, top_k=2)
    assert big.bank_params == 4 * small.bank_params
    assert big.active_params_per_token == small.active_params_per_token
    assert big.active_mads == small.active_mads
    assert math.isclose(big.active_fraction, 0.125)
    assert math.isclose(small.active_fraction, 0.5)


def test_active_mads_equals_k_dense_blocks():
    """Activated MADs = K * (one dense FFN over N tokens)."""
    dense = dense_ffn_cost(n_tokens=4, d_model=8, hidden=32)
    moe   = expert_bank_cost(n_tokens=4, d_model=8, hidden=32, n_experts=16, top_k=2)
    assert moe.active_mads == 2 * dense.total_mads


def test_active_fraction_equals_k_over_e_general():
    for e, k in [(2, 1), (8, 1), (8, 4), (32, 2)]:
        c = expert_bank_cost(n_tokens=4, d_model=8, hidden=16, n_experts=e, top_k=k)
        assert math.isclose(c.active_fraction, k / e)


def test_topk_exceeding_e_is_rejected():
    with pytest.raises(ValueError):
        expert_bank_cost(n_tokens=4, d_model=8, hidden=16, n_experts=4, top_k=8)


@pytest.mark.parametrize("bad", [(0, 8, 16, 4, 2), (4, 0, 16, 4, 2), (4, 8, 0, 4, 2),
                                  (4, 8, 16, 0, 2), (4, 8, 16, 4, 0)])
def test_expert_bank_cost_rejects_nonpositive(bad):
    n, d, h, e, k = bad
    with pytest.raises(ValueError):
        expert_bank_cost(n_tokens=n, d_model=d, hidden=h, n_experts=e, top_k=k)


# ---------- topk_expert_ids ----------

def test_topk_expert_ids_shape_and_membership():
    torch.manual_seed(0)
    scores = torch.randn(4, 4)
    chosen = topk_expert_ids(scores, top_k=2)
    assert chosen.shape == (4, 2)
    assert chosen.dtype == torch.long
    # All IDs are valid experts.
    assert int(chosen.min()) >= 0
    assert int(chosen.max()) < 4
    # No duplicates within a row.
    for row in chosen:
        assert len(set(row.tolist())) == row.numel()


def test_topk_expert_ids_actually_picks_largest():
    scores = torch.tensor([[0.1, 0.9, 0.5, 0.0],
                           [0.4, 0.2, 0.8, 0.6]])
    chosen = topk_expert_ids(scores, top_k=2)
    # Sorted by score descending; for row 0 that's expert 1 then expert 2.
    assert chosen[0].tolist() == [1, 2]
    assert chosen[1].tolist() == [2, 3]


def test_topk_expert_ids_rejects_bad_shape():
    with pytest.raises(ValueError):
        topk_expert_ids(torch.zeros(4), top_k=2)


@pytest.mark.parametrize("top_k", [0, -1, 4, True, 1.5])
def test_topk_expert_ids_rejects_invalid_k(top_k):
    with pytest.raises(ValueError):
        topk_expert_ids(torch.zeros(4, 3), top_k=top_k)
