"""Tests for the MiniDeepSeekMoE build ladder (Section 1.5)."""

from __future__ import annotations

import pytest

from moe_from_scratch.ch01 import (
    MAIN_CONFIG_16X2,
    SMOKE_CONFIG,
    MiniDeepSeekMoEConfig,
    chapter_milestones,
)


# ---------- SMOKE_CONFIG ----------

def test_smoke_config_matches_brief():
    """Section 1.5 mini-example: 2 layers, 4 routed experts, 1 shared expert."""
    c = SMOKE_CONFIG
    assert c.name == "MiniDeepSeekMoE-Smoke"
    assert c.n_layers == 2
    assert c.n_routed_experts == 4
    assert c.top_k == 2
    assert c.n_shared_experts == 1


def test_smoke_active_fraction():
    assert SMOKE_CONFIG.active_fraction == pytest.approx(0.5)


def test_smoke_expert_params_one_layer():
    c = SMOKE_CONFIG
    per_expert = 2 * c.d_model * c.hidden
    assert c.expert_params_one_layer == (c.n_routed_experts + c.n_shared_experts) * per_expert


def test_smoke_active_expert_params_per_token():
    c = SMOKE_CONFIG
    per_expert = 2 * c.d_model * c.hidden
    assert c.active_expert_params_per_token == (c.top_k + c.n_shared_experts) * per_expert


# ---------- MAIN_CONFIG_16X2 ----------

def test_main_config_name_encodes_topology():
    c = MAIN_CONFIG_16X2
    assert c.name == "MiniDeepSeekMoE-16x2"
    assert c.n_routed_experts == 16
    assert c.top_k == 2


def test_main_active_fraction_is_eighth():
    assert MAIN_CONFIG_16X2.active_fraction == pytest.approx(0.125)


def test_active_compute_per_token_independent_of_e():
    """Section 1.2 invariant: scaling E up does not move per-token compute."""
    same_topology = MiniDeepSeekMoEConfig(
        name="t1", d_model=64, hidden=128, n_layers=2, n_heads=4,
        n_routed_experts=4, top_k=2, n_shared_experts=1,
        vocab_size=2048, context_length=64,
    )
    bigger_bank = MiniDeepSeekMoEConfig(
        name="t2", d_model=64, hidden=128, n_layers=2, n_heads=4,
        n_routed_experts=16, top_k=2, n_shared_experts=1,
        vocab_size=2048, context_length=64,
    )
    assert (same_topology.active_expert_params_per_token
            == bigger_bank.active_expert_params_per_token)
    assert bigger_bank.expert_params_one_layer > same_topology.expert_params_one_layer


# ---------- Config validation ----------

@pytest.mark.parametrize("field,value", [
    ("d_model", 0), ("hidden", 0), ("n_layers", 0), ("n_heads", 0),
    ("n_routed_experts", 0), ("top_k", 0),
    ("vocab_size", 0), ("context_length", 0),
])
def test_nonpositive_fields_rejected(field, value):
    kwargs = dict(name="t", d_model=64, hidden=128, n_layers=2, n_heads=4,
                  n_routed_experts=4, top_k=2, n_shared_experts=1,
                  vocab_size=2048, context_length=64)
    kwargs[field] = value
    with pytest.raises(ValueError):
        MiniDeepSeekMoEConfig(**kwargs)


def test_top_k_above_n_experts_rejected():
    with pytest.raises(ValueError):
        MiniDeepSeekMoEConfig(
            name="t", d_model=64, hidden=128, n_layers=2, n_heads=4,
            n_routed_experts=4, top_k=8, n_shared_experts=1,
            vocab_size=2048, context_length=64,
        )


def test_negative_shared_rejected():
    with pytest.raises(ValueError):
        MiniDeepSeekMoEConfig(
            name="t", d_model=64, hidden=128, n_layers=2, n_heads=4,
            n_routed_experts=4, top_k=2, n_shared_experts=-1,
            vocab_size=2048, context_length=64,
        )


def test_d_model_must_divide_n_heads():
    with pytest.raises(ValueError):
        MiniDeepSeekMoEConfig(
            name="t", d_model=10, hidden=128, n_layers=2, n_heads=4,
            n_routed_experts=4, top_k=2, n_shared_experts=1,
            vocab_size=2048, context_length=64,
        )


def test_config_is_frozen():
    with pytest.raises(Exception):
        SMOKE_CONFIG.top_k = 99   # type: ignore[misc]


# ---------- Milestones ----------

def test_twelve_milestones_in_chapter_order():
    ms = chapter_milestones()
    assert len(ms) == 12
    assert [m.chapter for m in ms] == list(range(1, 13))


def test_every_milestone_has_a_diagnostic():
    for m in chapter_milestones():
        assert m.title.strip(), f"chapter {m.chapter} has empty title"
        assert m.diagnostic.strip(), f"chapter {m.chapter} has empty diagnostic"


def test_milestone_titles_are_unique():
    titles = [m.title for m in chapter_milestones()]
    assert len(set(titles)) == len(titles)
