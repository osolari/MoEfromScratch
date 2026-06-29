"""Dense feed-forward block as the replacement target (Section 2.4).

Section 1.1 declared ``DenseFFN`` with the locked-in signature
``DenseFFN(d_model, hidden)`` and counted its cost. Chapter 2 puts that
exact module into the baseline; Chapter 3 will swap it for ``MoELayer``.
Nothing in the signature, shape contract, or per-token semantics changes
when MoE arrives -- the only thing that changes is which expert FFN runs
for which token.

This module re-exports ``DenseFFN`` from Chapter 1 and adds a
``flatten_tokens`` / ``unflatten_tokens`` helper pair. The dense FFN
applies the same MLP to every token, so the two reshapes are inverses:

    apply(DenseFFN, x)  ==  unflatten(apply(DenseFFN, flatten(x)))

The MoE layer in Chapter 3 dispatches each of those flattened tokens to
a different expert; the (B, T, D) -> (N, D) -> (B, T, D) view is the
mental model the rest of the book uses for dispatch.
"""

from __future__ import annotations

from typing import Tuple

import torch

# Re-export the locked-in Chapter-1 module. Same class, same constructor
# signature; this is what Chapter 3's MoELayer must drop-in replace.
from moe_from_scratch.ch01 import DenseFFN, dense_ffn_cost

__all__ = [
    "DenseFFN",
    "dense_ffn_cost",
    "flatten_tokens",
    "unflatten_tokens",
]


def flatten_tokens(x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """``(B, T, D)`` -> ``(B*T, D)``; returns the flat view and ``(B, T)``.

    Use the returned ``(B, T)`` pair with :func:`unflatten_tokens` to
    restore the original shape. Chapter 6's vectorized dispatch will
    flatten tokens this way before routing.

    Raises:
        ValueError if ``x`` is not 3-D.
    """
    if x.ndim != 3:
        raise ValueError(f"x must be (B, T, D); got shape {tuple(x.shape)}")
    B, T, D = x.shape
    return x.reshape(B * T, D), (B, T)


def unflatten_tokens(flat: torch.Tensor, bt: Tuple[int, int]) -> torch.Tensor:
    """``(B*T, *)`` -> ``(B, T, *)`` (the inverse of :func:`flatten_tokens`)."""
    if flat.ndim != 2:
        raise ValueError(f"flat must be (N, D); got shape {tuple(flat.shape)}")
    B, T = bt
    if flat.shape[0] != B * T:
        raise ValueError(
            f"flat first dim {flat.shape[0]} != B*T = {B*T}"
        )
    return flat.reshape(B, T, flat.shape[-1])
