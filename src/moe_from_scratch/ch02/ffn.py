"""Supplementary lab 2.4 reuses the two-projection GELU block from lab 1.1.

The dense FFN applies the same MLP to every token, so flattening the
batch and time axes leaves its result unchanged after reshaping:

    apply(DenseFFN, x)  ==  unflatten(apply(DenseFFN, flatten(x)))

The published model in book/saim/ch02/01_main-chapter-code/step_04_model.py
uses a gated FFN with three projections.
"""

from __future__ import annotations

from typing import Tuple

import torch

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
    restore the original shape.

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
