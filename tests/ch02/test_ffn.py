"""Tests for the dense FFN replacement target (Section 2.4).

The DenseFFN class itself is fully tested in Chapter 1. This file exercises
the chapter-2 wiring: re-export identity, the flatten/unflatten helper
pair, and the per-token equivalence property MoE will preserve.
"""

from __future__ import annotations

import pytest
import torch

from moe_from_scratch import ch01
from moe_from_scratch.ch02 import (
    DenseFFN,
    dense_ffn_cost,
    flatten_tokens,
    unflatten_tokens,
)


# ---------- Re-export identity (C13: skeleton signatures are frozen) ----------

def test_chapter2_dense_ffn_is_chapter1_class():
    assert DenseFFN is ch01.DenseFFN


def test_chapter2_dense_ffn_cost_is_chapter1_function():
    assert dense_ffn_cost is ch01.dense_ffn_cost


def test_chapter2_dense_ffn_constructor_signature_unchanged():
    """Section 1.6 locked the constructor signature; verify it here too."""
    import inspect
    sig = tuple(inspect.signature(DenseFFN.__init__).parameters.keys())
    assert sig == ("self", "d_model", "hidden")


# ---------- flatten_tokens ----------

def test_flatten_tokens_shape_and_payload():
    x = torch.arange(2 * 8 * 16, dtype=torch.float32).reshape(2, 8, 16)
    flat, bt = flatten_tokens(x)
    assert flat.shape == (16, 16)
    assert bt == (2, 8)
    # Reshape preserves the row major byte order.
    assert torch.equal(flat[0],  x[0, 0])
    assert torch.equal(flat[8],  x[1, 0])
    assert torch.equal(flat[15], x[1, 7])


def test_flatten_tokens_rejects_wrong_rank():
    with pytest.raises(ValueError):
        flatten_tokens(torch.zeros(8))
    with pytest.raises(ValueError):
        flatten_tokens(torch.zeros(2, 8))
    with pytest.raises(ValueError):
        flatten_tokens(torch.zeros(2, 8, 16, 1))


# ---------- unflatten_tokens ----------

def test_unflatten_is_inverse_of_flatten():
    x = torch.randn(3, 5, 7)
    flat, bt = flatten_tokens(x)
    y = unflatten_tokens(flat, bt)
    assert torch.equal(x, y)


def test_unflatten_supports_changed_last_dim():
    """The MoE layer's flattened path may transform D -> D (or D -> D'); the
    unflatten helper restores (B, T) regardless of the trailing dim."""
    x = torch.randn(2, 4, 16)
    flat, bt = flatten_tokens(x)
    # Pretend a linear (16 -> 32) ran on flat; unflatten still works.
    transformed = flat @ torch.randn(16, 32)
    out = unflatten_tokens(transformed, bt)
    assert out.shape == (2, 4, 32)


def test_unflatten_rejects_wrong_rank():
    with pytest.raises(ValueError):
        unflatten_tokens(torch.zeros(8), (2, 4))


def test_unflatten_rejects_mismatched_n():
    with pytest.raises(ValueError):
        unflatten_tokens(torch.zeros(7, 16), (2, 4))   # 7 != 2*4


# ---------- The headline diagnostic: per-token equivalence ----------

def test_dense_ffn_is_exactly_per_token():
    """For any DenseFFN, dense_ffn(x) must equal
    unflatten(dense_ffn(flatten(x))), byte-identical."""
    torch.manual_seed(0)
    ffn = DenseFFN(d_model=16, hidden=64)
    x = torch.randn(2, 8, 16)
    with torch.no_grad():
        y_direct = ffn(x)
        flat, bt = flatten_tokens(x)
        y_via_flat = unflatten_tokens(ffn(flat), bt)
    assert torch.equal(y_direct, y_via_flat)


def test_dense_ffn_preserves_shape_across_configs():
    """Confirm FFN preserves (B, T, D) for the chapter anchor + a second config."""
    for D, H, B, T in [(16, 64, 2, 8), (32, 128, 3, 4), (8, 16, 1, 12)]:
        ffn = DenseFFN(d_model=D, hidden=H)
        x = torch.randn(B, T, D)
        y = ffn(x)
        assert y.shape == (B, T, D), f"shape drift at D={D}, H={H}, B={B}, T={T}: {y.shape}"


def test_param_count_matches_chapter1_cost_formula():
    """2*D*H, same number Section 1.1 counts."""
    for D, H in [(16, 64), (32, 128), (256, 512)]:
        ffn = DenseFFN(d_model=D, hidden=H)
        counted = sum(p.numel() for p in ffn.parameters())
        formula = dense_ffn_cost(n_tokens=1, d_model=D, hidden=H).params
        assert counted == formula == 2 * D * H
