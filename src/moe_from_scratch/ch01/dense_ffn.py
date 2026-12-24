"""Supplementary lab 1.1 counts the two projections of a GELU block."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class DenseFFNCost:
    n_tokens: int
    d_model: int
    hidden: int
    params: int
    mads_per_token: int
    total_mads: int


def dense_ffn_cost(n_tokens: int, d_model: int, hidden: int) -> DenseFFNCost:
    """Parameter and multiply-add count for a dense two-layer FFN.

    The block computes y = GELU(x @ W1) @ W2. Each token contributes
    D*H multiply-adds for the up-projection and H*D for the down-projection.
    The count excludes the activation, just as in the book's ReLU example.
    """
    if min(n_tokens, d_model, hidden) <= 0:
        raise ValueError("n_tokens, d_model, hidden must be positive")
    params = 2 * d_model * hidden
    mads_per_token = 2 * d_model * hidden
    return DenseFFNCost(
        n_tokens=n_tokens,
        d_model=d_model,
        hidden=hidden,
        params=params,
        mads_per_token=mads_per_token,
        total_mads=n_tokens * mads_per_token,
    )


class DenseFFN(nn.Module):
    """The dense FFN block that every decoder layer pays for, every token.

    Shapes:
        input  x: (B, T, D)
        hidden h: (B, T, H)
        output y: (B, T, D)
    """

    def __init__(self, d_model: int, hidden: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.hidden = hidden
        self.up = nn.Linear(d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[-1] == self.d_model, (
            f"expected last dim {self.d_model}, got {x.shape[-1]}"
        )
        return self.down(F.gelu(self.up(x)))
