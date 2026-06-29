"""Tests for ExpertMLP and ExpertBank (Section 3.1)."""

from __future__ import annotations

import inspect

import pytest
import torch

from moe_from_scratch import ch01
from moe_from_scratch.ch03 import ExpertBank, ExpertMLP


# ---------- C13: Chapter-1 skeleton signature still locked ----------

def test_expert_mlp_signature_matches_chapter1_skeleton():
    sig = tuple(inspect.signature(ExpertMLP.__init__).parameters.keys())
    assert sig == ("self", "d_model", "hidden")


def test_expert_mlp_isinstance_of_chapter1_skeleton():
    expert = ExpertMLP(d_model=16, hidden=64)
    assert isinstance(expert, ch01.ExpertMLP)


def test_chapter1_check_signatures_still_passes():
    """Adding the ch03.ExpertMLP implementation must not break the locked
    signature contract that section 1.6 enforces."""
    from moe_from_scratch.ch01 import check_signatures
    check_signatures()              # raises AssertionError on drift


# ---------- ExpertMLP construction ----------

@pytest.mark.parametrize("bad", [(0, 64), (16, 0), (-1, 64)])
def test_expert_mlp_rejects_nonpositive(bad):
    d, h = bad
    with pytest.raises(ValueError):
        ExpertMLP(d_model=d, hidden=h)


def test_expert_mlp_param_count_matches_2dh_formula():
    expert = ExpertMLP(d_model=16, hidden=64)
    assert sum(p.numel() for p in expert.parameters()) == 2 * 16 * 64


# ---------- ExpertMLP forward ----------

def test_expert_mlp_preserves_btd_shape():
    torch.manual_seed(0)
    expert = ExpertMLP(d_model=16, hidden=64)
    x = torch.randn(2, 8, 16)
    y = expert(x)
    assert y.shape == x.shape


def test_expert_mlp_accepts_flattened_input():
    """Same per-token semantics as DenseFFN: works on (N, D) too."""
    expert = ExpertMLP(d_model=16, hidden=64)
    x = torch.randn(13, 16)
    y = expert(x)
    assert y.shape == (13, 16)


def test_expert_mlp_rejects_wrong_d_model():
    expert = ExpertMLP(d_model=16, hidden=64)
    with pytest.raises(ValueError):
        expert(torch.randn(2, 8, 32))


# ---------- ExpertBank ----------

def test_expert_bank_holds_n_experts():
    bank = ExpertBank(n_experts=4, d_model=16, hidden=64)
    assert len(bank) == 4
    for i in range(4):
        assert isinstance(bank[i], ExpertMLP)


@pytest.mark.parametrize("bad", [(0, 16, 64), (4, 0, 64), (4, 16, 0)])
def test_expert_bank_rejects_nonpositive(bad):
    e, d, h = bad
    with pytest.raises(ValueError):
        ExpertBank(n_experts=e, d_model=d, hidden=h)


def test_expert_bank_param_count_is_e_times_2dh():
    bank = ExpertBank(n_experts=4, d_model=16, hidden=64)
    expected = 4 * 2 * 16 * 64
    assert bank.num_parameters == expected
    assert sum(p.numel() for p in bank.parameters()) == expected


def test_expert_bank_param_count_grows_linearly_in_e():
    """Section 1.2's headline claim: total params scale with E."""
    small = ExpertBank(n_experts=4,  d_model=16, hidden=64).num_parameters
    big   = ExpertBank(n_experts=16, d_model=16, hidden=64).num_parameters
    assert big == 4 * small


def test_forward_all_returns_e_btd_slabs():
    """Section 3.1's diagnostic: run every expert on the same x; shapes match."""
    torch.manual_seed(0)
    E, B, T, D = 4, 2, 8, 16
    bank = ExpertBank(n_experts=E, d_model=D, hidden=64)
    x = torch.randn(B, T, D)
    slabs = bank.forward_all(x)
    assert slabs.shape == (E, B, T, D)
    for i in range(E):
        assert slabs[i].shape == (B, T, D)


def test_forward_all_supports_flat_input():
    """Same shape promise on a (N, D) input -- the chapter-6 dispatch view."""
    bank = ExpertBank(n_experts=4, d_model=16, hidden=64)
    x = torch.randn(13, 16)
    slabs = bank.forward_all(x)
    assert slabs.shape == (4, 13, 16)


def test_experts_are_independent_modules():
    """Random init must distinguish experts: outputs on the same input differ."""
    torch.manual_seed(0)
    bank = ExpertBank(n_experts=4, d_model=16, hidden=64)
    x = torch.randn(1, 1, 16)
    outs = [bank[i](x) for i in range(4)]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not torch.allclose(outs[i], outs[j]), \
                f"experts {i} and {j} produced identical outputs on random init"


def test_experts_do_not_share_parameters():
    """Each expert has its own weights; no tying."""
    bank = ExpertBank(n_experts=4, d_model=16, hidden=64)
    ids = {id(p) for i in range(4) for p in bank[i].parameters()}
    assert len(ids) == 4 * 2, "experts must not share weight tensors"


def test_gradients_flow_only_to_used_experts():
    """If only one expert runs in the loss, only its parameters get grad."""
    torch.manual_seed(0)
    bank = ExpertBank(n_experts=4, d_model=16, hidden=64)
    x = torch.randn(1, 1, 16)
    bank[2](x).sum().backward()
    for i, expert in enumerate(bank.experts):
        g_up   = expert.up.weight.grad
        g_down = expert.down.weight.grad
        if i == 2:
            assert g_up is not None and g_up.abs().sum() > 0
            assert g_down is not None and g_down.abs().sum() > 0
        else:
            assert g_up is None or g_up.abs().sum() == 0
            assert g_down is None or g_down.abs().sum() == 0


# ---------- Interop with Chapter 1's signature check ----------

def test_required_signatures_still_lists_chapter1_skeletons_only():
    """The locked-signature table in chapter_summary.py should still pass
    with the Chapter-1 namespace; we are not amending it from Chapter 3."""
    from moe_from_scratch.ch01 import required_signatures
    classes = set(required_signatures().keys())
    # The Chapter-3 ExpertMLP is a subclass, not a replacement. The
    # required-signatures table keys are still the Chapter-1 classes.
    assert ch01.ExpertMLP in classes
