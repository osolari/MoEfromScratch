"""A tiny, hand-built routing story (Section 1.3).

This module turns the abstract conditional-compute picture from Section 1.2
into a concrete tensor walkthrough: four tokens, four experts, top-2 routing,
softmax-normalized gates, and a weighted combine. No model is trained here —
every tensor is materialised by hand so the shape contract is visible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn.functional as F


def topk_gates(scores: torch.Tensor, top_k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pick top-k experts per token and softmax-normalize the selected scores.

    Args:
        scores: (N, E) real-valued router scores.
        top_k:  number of experts to keep per token.

    Returns:
        indices: (N, K) long, expert IDs sorted by score descending.
        gates:   (N, K) float, softmax over the selected K scores
                 (so gates.sum(dim=-1) == 1 for every row).
    """
    if scores.ndim != 2:
        raise ValueError(f"scores must be (N, E); got shape {tuple(scores.shape)}")
    if top_k > scores.shape[-1]:
        raise ValueError(f"top_k={top_k} exceeds E={scores.shape[-1]}")
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    topk_values, indices = torch.topk(scores, k=top_k, dim=-1)
    gates = F.softmax(topk_values, dim=-1)
    return indices, gates


@dataclass(frozen=True)
class RoutingStory:
    tokens: tuple              # the four words, for prose
    scores: torch.Tensor       # (N, E) router scores
    indices: torch.Tensor      # (N, K) selected expert IDs
    gates: torch.Tensor        # (N, K) gate weights, sum to 1 per row
    expert_outputs: torch.Tensor   # (E, D) hand-crafted "expert outputs"
    combined: torch.Tensor     # (N, D) y_t = sum_i gate_{t,i} * expert_outputs[indices_{t,i}]


def tiny_routing_story() -> RoutingStory:
    """Reproduce the worked example from Section 1.3.

    Tokens: [cat, sat, code, runs]; four experts; top-2 routing.
    Expert outputs are one-hot vectors in R^E so the weighted combine is
    interpretable directly: row i of `combined` is the gate vector for
    token i, written into the columns picked by `indices`.
    """
    tokens = ("cat", "sat", "code", "runs")
    scores = torch.tensor(
        [[ 2.0,  0.3,  1.5, -1.0],   # cat   -> experts 0, 2
         [ 0.5,  2.5,  0.2,  1.0],   # sat   -> experts 1, 3
         [-0.5,  1.2,  2.0,  0.8],   # code  -> experts 2, 1
         [ 0.1,  0.7,  0.4,  1.9]],  # runs  -> experts 3, 1
    )
    indices, gates = topk_gates(scores, top_k=2)

    # Hand-crafted "expert outputs": expert i outputs the i-th basis vector
    # of R^E. That makes `combined` a direct read-out of the gate matrix.
    n_experts = scores.shape[-1]
    expert_outputs = torch.eye(n_experts)                       # (E, E) here D=E
    # combined[t, :] = sum_k gates[t, k] * expert_outputs[indices[t, k]]
    selected = expert_outputs[indices]                          # (N, K, D)
    combined = (gates.unsqueeze(-1) * selected).sum(dim=1)      # (N, D)
    return RoutingStory(
        tokens=tokens,
        scores=scores,
        indices=indices,
        gates=gates,
        expert_outputs=expert_outputs,
        combined=combined,
    )
