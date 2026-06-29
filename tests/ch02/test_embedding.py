"""Tests for the token + position embedding module (Section 2.2)."""

from __future__ import annotations

import pytest
import torch

from moe_from_scratch.ch02 import TokenPositionEmbedding


# ---------- Construction ----------

@pytest.mark.parametrize("bad", [
    dict(vocab_size=0, d_model=16, context_length=8),
    dict(vocab_size=32, d_model=0, context_length=8),
    dict(vocab_size=32, d_model=16, context_length=0),
    dict(vocab_size=-1, d_model=16, context_length=8),
])
def test_rejects_nonpositive_sizes(bad):
    with pytest.raises(ValueError):
        TokenPositionEmbedding(**bad)


def test_parameter_count_formula():
    V, D, Tmax = 32, 16, 8
    embed = TokenPositionEmbedding(V, D, Tmax)
    assert embed.num_parameters == (V + Tmax) * D
    counted = sum(p.numel() for p in embed.parameters())
    assert counted == embed.num_parameters


# ---------- Forward shape ----------

def test_forward_shape():
    torch.manual_seed(0)
    embed = TokenPositionEmbedding(vocab_size=32, d_model=16, context_length=8)
    ids = torch.randint(0, 32, (2, 8))
    x = embed(ids)
    assert x.shape == (2, 8, 16)
    assert x.dtype == torch.float32


def test_forward_works_for_T_less_than_context_length():
    """A shorter sequence is allowed; positions slice into the position table."""
    embed = TokenPositionEmbedding(vocab_size=32, d_model=16, context_length=8)
    ids = torch.randint(0, 32, (3, 5))
    x = embed(ids)
    assert x.shape == (3, 5, 16)


def test_forward_rejects_too_long_T():
    embed = TokenPositionEmbedding(vocab_size=32, d_model=16, context_length=8)
    too_long = torch.randint(0, 32, (1, 9))
    with pytest.raises(ValueError):
        embed(too_long)


def test_forward_rejects_wrong_rank():
    embed = TokenPositionEmbedding(vocab_size=32, d_model=16, context_length=8)
    with pytest.raises(ValueError):
        embed(torch.tensor([1, 2, 3]))            # 1-D
    with pytest.raises(ValueError):
        embed(torch.zeros(1, 1, 8, dtype=torch.long))  # 3-D


def test_forward_rejects_non_long_dtype():
    embed = TokenPositionEmbedding(vocab_size=32, d_model=16, context_length=8)
    with pytest.raises(TypeError):
        embed(torch.zeros(2, 8, dtype=torch.float32))


# ---------- Math ----------

def test_forward_is_sum_of_two_tables():
    """The closed-form check: x[b, t] == E_tok[ids[b, t]] + E_pos[t]."""
    torch.manual_seed(0)
    V, D, Tmax = 32, 16, 8
    embed = TokenPositionEmbedding(V, D, Tmax)
    ids = torch.randint(0, V, (2, Tmax))
    x = embed(ids)
    expected = embed.token_embed(ids) + embed.position_embed(torch.arange(Tmax))
    assert torch.equal(x, expected)


def test_same_token_at_different_positions_differs_in_embedding():
    """Token 0 at position 0 and token 0 at position 1 must differ — that is
    the entire reason for the position embedding."""
    torch.manual_seed(0)
    embed = TokenPositionEmbedding(vocab_size=32, d_model=16, context_length=8)
    ids = torch.zeros(1, 2, dtype=torch.long)        # token 0 at positions 0 and 1
    x = embed(ids)
    assert not torch.allclose(x[0, 0], x[0, 1]), \
        "position 0 and position 1 must yield different embeddings for the same token"


# ---------- Gradients flow to both tables ----------

def test_backward_reaches_token_table():
    embed = TokenPositionEmbedding(vocab_size=32, d_model=16, context_length=8)
    ids = torch.randint(0, 32, (2, 8))
    embed(ids).sum().backward()
    g = embed.token_embed.weight.grad
    assert g is not None and g.abs().sum() > 0


def test_backward_reaches_position_table():
    embed = TokenPositionEmbedding(vocab_size=32, d_model=16, context_length=8)
    ids = torch.randint(0, 32, (2, 8))
    embed(ids).sum().backward()
    g = embed.position_embed.weight.grad
    assert g is not None and g.abs().sum() > 0


def test_only_observed_token_rows_get_token_grad():
    """If a token ID never appears in the batch, its row in E_tok stays at zero grad."""
    embed = TokenPositionEmbedding(vocab_size=32, d_model=16, context_length=8)
    ids = torch.zeros(2, 8, dtype=torch.long)        # only token 0 is observed
    embed(ids).sum().backward()
    g = embed.token_embed.weight.grad
    assert g[0].abs().sum() > 0, "row 0 should accumulate grad"
    assert g[1:].abs().sum() == 0, "no other token row should have any grad"


def test_only_seen_positions_get_pos_grad():
    """A T=4 batch must only update the first 4 rows of the position table."""
    embed = TokenPositionEmbedding(vocab_size=32, d_model=16, context_length=8)
    ids = torch.randint(0, 32, (2, 4))
    embed(ids).sum().backward()
    g = embed.position_embed.weight.grad
    assert g[:4].abs().sum() > 0
    assert g[4:].abs().sum() == 0
