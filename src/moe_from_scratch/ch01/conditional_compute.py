"""Conditional compute accounting (Section 1.2).

Build on the dense cost from 1.1: a bank of E expert FFNs lives in the layer,
but only K experts run for any given token. Total parameters scale with E;
activated parameters per token scale with K.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ExpertBankCost:
    n_tokens: int
    d_model: int
    hidden: int
    n_experts: int
    top_k: int
    expert_params: int          # per-expert FFN parameter count
    bank_params: int            # E * expert_params
    active_params_per_token: int  # K * expert_params
    active_fraction: float        # K / E
    bank_mads: int              # cost if every expert ran for every token
    active_mads: int            # actual activated cost: N * K * 2DH


def expert_bank_cost(
    n_tokens: int,
    d_model: int,
    hidden: int,
    n_experts: int,
    top_k: int,
) -> ExpertBankCost:
    """Parameter and multiply-add accounting for an MoE FFN with top-k routing.

    The expert bank holds ``n_experts`` independent dense FFNs (each with the
    same shape as in Section 1.1). For each token the router picks ``top_k``
    of them; only those K experts contribute compute for that token.
    """
    if min(n_tokens, d_model, hidden, n_experts, top_k) <= 0:
        raise ValueError("all sizes must be positive")
    if top_k > n_experts:
        raise ValueError(f"top_k={top_k} cannot exceed n_experts={n_experts}")

    expert_params = 2 * d_model * hidden            # one dense FFN
    bank_params = n_experts * expert_params
    active_params_per_token = top_k * expert_params
    active_fraction = top_k / n_experts
    bank_mads = n_tokens * n_experts * expert_params       # if every expert ran
    active_mads = n_tokens * top_k * expert_params         # what actually runs
    return ExpertBankCost(
        n_tokens=n_tokens,
        d_model=d_model,
        hidden=hidden,
        n_experts=n_experts,
        top_k=top_k,
        expert_params=expert_params,
        bank_params=bank_params,
        active_params_per_token=active_params_per_token,
        active_fraction=active_fraction,
        bank_mads=bank_mads,
        active_mads=active_mads,
    )


def topk_expert_ids(scores: torch.Tensor, top_k: int) -> torch.Tensor:
    """Pick top-k expert IDs per token from a (N, E) score tensor.

    Returns a (N, top_k) long tensor of expert indices, sorted by score
    descending within each row. No softmax, no normalization — this is the
    smallest possible "router output" that conditional compute needs: a list
    of expert IDs per token.
    """
    if scores.ndim != 2:
        raise ValueError(f"scores must be (N, E); got shape {tuple(scores.shape)}")
    if type(top_k) is not int or not 1 <= top_k <= scores.shape[-1]:
        raise ValueError(f"expected integer 1 <= top_k <= E, got {top_k!r}")
    _, indices = torch.topk(scores, k=top_k, dim=-1)
    return indices
