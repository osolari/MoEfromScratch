"""Tests for the from-scratch skeleton classes (Section 1.4)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from moe_from_scratch.ch01 import (
    ExpertMLP,
    MiniDeepSeekMoE,
    MoEInterface,
    MoELayer,
    Router,
)


class IdentityMoE(MoEInterface):
    def _forward(self, x):
        return x


class WrongShapeMoE(MoEInterface):
    def _forward(self, x):
        # Drop a token; this should trip the interface assertion.
        return x[:, :-1, :]


# ---------- Plain skeletons ----------

def test_skeletons_are_modules():
    for m in (
        Router(d_model=8, n_experts=4),
        ExpertMLP(d_model=8, hidden=32),
        MoELayer(d_model=8, hidden=32, n_experts=4, top_k=2),
        MiniDeepSeekMoE(d_model=8, hidden=32, n_experts=4, top_k=2, n_shared=1),
    ):
        assert isinstance(m, nn.Module)


def test_router_stub_raises():
    with pytest.raises(NotImplementedError):
        Router(d_model=8, n_experts=4)(torch.zeros(1, 1, 8))


def test_expertmlp_stub_raises():
    with pytest.raises(NotImplementedError):
        ExpertMLP(d_model=8, hidden=32)(torch.zeros(1, 8))


def test_moelayer_stub_raises_via_interface():
    """The MoELayer base wraps _forward; calling forward should still raise."""
    layer = MoELayer(d_model=8, hidden=32, n_experts=4, top_k=2)
    with pytest.raises(NotImplementedError):
        layer(torch.zeros(1, 1, 8))


def test_minideepseekmoe_stub_raises_via_interface():
    layer = MiniDeepSeekMoE(d_model=8, hidden=32, n_experts=4, top_k=2, n_shared=1)
    with pytest.raises(NotImplementedError):
        layer(torch.zeros(1, 1, 8))


# ---------- Argument validation at construction time ----------

@pytest.mark.parametrize("kwargs", [
    dict(d_model=8, hidden=32, n_experts=4, top_k=0),
    dict(d_model=8, hidden=32, n_experts=4, top_k=5),
])
def test_moelayer_rejects_bad_topk(kwargs):
    with pytest.raises(ValueError):
        MoELayer(**kwargs)


def test_minideepseekmoe_rejects_negative_shared():
    with pytest.raises(ValueError):
        MiniDeepSeekMoE(d_model=8, hidden=32, n_experts=4, top_k=2, n_shared=-1)


# ---------- Interface invariant (B, T, D) -> (B, T, D) ----------

def test_interface_accepts_valid_shape():
    m = IdentityMoE(d_model=8)
    x = torch.randn(2, 3, 8)
    y = m(x)
    assert y.shape == x.shape


def test_interface_rejects_wrong_rank():
    m = IdentityMoE(d_model=8)
    with pytest.raises(ValueError):
        m(torch.zeros(8))           # rank 1
    with pytest.raises(ValueError):
        m(torch.zeros(2, 8))        # rank 2


def test_interface_rejects_wrong_d_model():
    m = IdentityMoE(d_model=8)
    with pytest.raises(ValueError):
        m(torch.zeros(2, 3, 16))


def test_interface_catches_subclass_shape_violation():
    """A subclass whose _forward changes B/T is caught by the wrapper."""
    bad = WrongShapeMoE(d_model=8)
    with pytest.raises(RuntimeError, match="interface violation"):
        bad(torch.zeros(2, 3, 8))


def test_moeinterface_is_abstract():
    """MoEInterface itself can't be instantiated without _forward."""
    with pytest.raises(TypeError):
        MoEInterface(d_model=8)        # type: ignore[abstract]
