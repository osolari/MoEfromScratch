"""Tests for the tiny routing story (Section 1.3)."""

from __future__ import annotations

import pytest
import torch

from moe_from_scratch.ch01 import tiny_routing_story, topk_gates


# ---------- topk_gates ----------

def test_topk_gates_shapes_and_dtypes():
    scores = torch.randn(4, 4)
    idx, g = topk_gates(scores, top_k=2)
    assert idx.shape == (4, 2)
    assert g.shape == (4, 2)
    assert idx.dtype == torch.long
    assert g.dtype == scores.dtype


def test_topk_gates_sum_to_one_per_row():
    """Section 1.3 falsifiable diagnostic."""
    torch.manual_seed(0)
    scores = torch.randn(8, 16)
    _, gates = topk_gates(scores, top_k=4)
    sums = gates.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-6)


def test_topk_gates_picks_largest_scores():
    scores = torch.tensor([[0.1, 0.9, 0.5, 0.0],
                           [0.4, 0.2, 0.8, 0.6]])
    idx, gates = topk_gates(scores, top_k=2)
    assert idx[0].tolist() == [1, 2]
    assert idx[1].tolist() == [2, 3]
    # Gate on the larger score must be larger.
    assert gates[0, 0] > gates[0, 1]
    assert gates[1, 0] > gates[1, 1]


def test_topk_gates_softmax_value():
    """For k=2, gate values match softmax over the two selected scores."""
    scores = torch.tensor([[1.5, 0.5, -1.0, 0.0]])
    idx, gates = topk_gates(scores, top_k=2)
    # selected = [1.5, 0.5]; softmax: e^1 / (e^1 + 1), 1 / (e^1 + 1)
    import math
    e = math.exp(1.0)
    expected = torch.tensor([[e / (e + 1.0), 1.0 / (e + 1.0)]])
    assert torch.allclose(gates, expected, atol=1e-6), (gates, expected)
    assert idx[0].tolist() == [0, 1]


def test_topk_gates_input_validation():
    with pytest.raises(ValueError):
        topk_gates(torch.zeros(4), top_k=2)        # wrong rank
    with pytest.raises(ValueError):
        topk_gates(torch.zeros(4, 3), top_k=4)     # k > E
    with pytest.raises(ValueError):
        topk_gates(torch.zeros(4, 3), top_k=0)     # k <= 0


# ---------- tiny_routing_story ----------

def test_story_shapes():
    s = tiny_routing_story()
    assert s.scores.shape == (4, 4)
    assert s.indices.shape == (4, 2)
    assert s.gates.shape == (4, 2)
    assert s.expert_outputs.shape == (4, 4)
    assert s.combined.shape == (4, 4)
    assert s.tokens == ("cat", "sat", "code", "runs")


def test_story_gates_sum_to_one():
    s = tiny_routing_story()
    sums = s.gates.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-6)


def test_story_indices_match_lab_scores():
    """Check the supplementary logits and gates for the first token."""
    s = tiny_routing_story()
    assert s.gates[0].tolist() == pytest.approx([0.62245933, 0.37754067])
    assert s.indices[0].tolist() == [0, 2]   # cat
    assert s.indices[1].tolist() == [1, 3]   # sat
    assert s.indices[2].tolist() == [2, 1]   # code
    assert s.indices[3].tolist() == [3, 1]   # runs


def test_story_combined_reads_out_gates():
    """combined[t, indices[t, k]] == gates[t, k] (one-hot experts make this exact)."""
    s = tiny_routing_story()
    for t in range(4):
        for k in range(2):
            i = int(s.indices[t, k])
            assert torch.isclose(s.combined[t, i], s.gates[t, k], atol=1e-6)
    # All other entries are zero.
    mask = torch.zeros_like(s.combined, dtype=torch.bool)
    for t in range(4):
        for k in range(2):
            mask[t, int(s.indices[t, k])] = True
    assert torch.all(s.combined[~mask] == 0.0)


def test_story_combined_row_sum_equals_one():
    """Each row of combined is the gate vector spread over K columns; sums to 1."""
    s = tiny_routing_story()
    row_sums = s.combined.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6)
