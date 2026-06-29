"""Tests for the baseline diagnostics and comparison slots (Section 2.6)."""

from __future__ import annotations

import math

import pytest
import torch

from moe_from_scratch.ch02 import (
    REFERENCE_CORPUS,
    BaselineMetrics,
    DenseLM,
    count_parameters,
    estimate_active_parameters,
    format_metrics_table,
    make_split,
    measure_tokens_per_sec,
)


# ---------- count_parameters ----------

def test_count_parameters_matches_direct_sum():
    model = DenseLM(vocab_size=19, d_model=16, n_heads=2,
                    hidden=64, n_layers=2, context_length=8)
    counted = count_parameters(model)
    expected = sum(p.numel() for p in model.parameters())
    assert counted == expected


def test_anchor_param_count_is_7040():
    """The chapter-2 anchor totals 7040 learnable parameters."""
    model = DenseLM(vocab_size=19, d_model=16, n_heads=2,
                    hidden=64, n_layers=2, context_length=8)
    assert count_parameters(model) == 7040


# ---------- estimate_active_parameters ----------

def test_active_equals_total_for_dense_model():
    """For DenseLM every parameter is touched per token."""
    model = DenseLM(vocab_size=19, d_model=16, n_heads=2,
                    hidden=64, n_layers=2, context_length=8)
    assert estimate_active_parameters(model) == count_parameters(model)


# ---------- measure_tokens_per_sec ----------

def test_tokens_per_sec_positive_finite():
    torch.manual_seed(0)
    model = DenseLM(vocab_size=19, d_model=16, n_heads=2,
                    hidden=64, n_layers=2, context_length=8)
    split = make_split(REFERENCE_CORPUS)
    tps = measure_tokens_per_sec(
        model, split.train, batch_size=2, block_size=8, n_iters=5,
        generator=torch.Generator().manual_seed(0),
    )
    assert tps > 0
    assert math.isfinite(tps)


def test_tokens_per_sec_restores_training_mode():
    model = DenseLM(vocab_size=19, d_model=16, n_heads=2,
                    hidden=64, n_layers=2, context_length=8)
    split = make_split(REFERENCE_CORPUS)
    model.train()
    measure_tokens_per_sec(model, split.train, batch_size=2, block_size=8, n_iters=3)
    assert model.training, "measure_tokens_per_sec must restore training mode if it was on"


def test_tokens_per_sec_rejects_nonpositive_iters():
    model = DenseLM(vocab_size=19, d_model=16, n_heads=2,
                    hidden=64, n_layers=2, context_length=8)
    split = make_split(REFERENCE_CORPUS)
    with pytest.raises(ValueError):
        measure_tokens_per_sec(model, split.train, batch_size=2, block_size=8, n_iters=0)


# ---------- BaselineMetrics ----------

def _ok_row(**overrides) -> BaselineMetrics:
    base = dict(
        name="DenseLM-anchor",
        total_params=7040,
        active_params_per_token=7040,
        train_loss=1.0076,
        val_loss=1.0547,
        tokens_per_sec=40000.0,
        sample_prefix="the the car d the og oarn the fat sa",
    )
    base.update(overrides)
    return BaselineMetrics(**base)


def test_metrics_row_holds_expected_anchor_numbers():
    row = _ok_row()
    assert row.total_params == 7040
    assert row.active_params_per_token == 7040
    assert row.sample_prefix.startswith("the the")


def test_metrics_is_frozen_dataclass():
    row = _ok_row()
    with pytest.raises(Exception):  # FrozenInstanceError
        row.train_loss = 0.0  # type: ignore[misc]


def test_metrics_rejects_nonpositive_total():
    with pytest.raises(ValueError):
        _ok_row(total_params=0)
    with pytest.raises(ValueError):
        _ok_row(total_params=-1)


def test_metrics_rejects_nonpositive_active():
    with pytest.raises(ValueError):
        _ok_row(active_params_per_token=0)


def test_metrics_rejects_active_exceeding_total():
    """An MoE variant whose 'active per token' would exceed the bank is a bug."""
    with pytest.raises(ValueError):
        _ok_row(total_params=1000, active_params_per_token=2000)


# ---------- format_metrics_table ----------

def test_format_metrics_table_includes_name_and_numbers():
    row = _ok_row()
    out = format_metrics_table([row])
    assert "DenseLM-anchor" in out
    assert "7040" in out
    assert "1.0076" in out
    assert "the the car d" in out


def test_format_metrics_table_handles_empty():
    assert format_metrics_table([]) == "(no rows)"


def test_format_metrics_table_stacks_multiple_rows():
    """The comparison table is the entire reason the schema exists; verify
    that stacking rows preserves each row's name."""
    row1 = _ok_row(name="DenseLM-anchor")
    row2 = _ok_row(name="MoE-top2-16x")          # what Chapter 3 will produce
    out = format_metrics_table([row1, row2])
    assert "DenseLM-anchor" in out
    assert "MoE-top2-16x" in out
    # Two data rows + header + separator = 4 lines.
    assert out.count("\n") == 3
