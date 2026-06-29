"""Baseline diagnostics and comparison slots (Section 2.6).

The dense baseline is now an anchor. Every later MoE variant must report
the same five numbers --- parameter count, active parameters per token,
train/val loss, throughput, and a sampled continuation --- so the comparison
table in Chapter 11 is apples-to-apples. This module ships the schema
(``BaselineMetrics``), the helpers that fill it (``count_parameters``,
``estimate_active_parameters``, ``measure_tokens_per_sec``), and a small
formatter that prints the comparison table.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable, Optional

import torch
import torch.nn as nn

from .dataset import get_batch


@dataclass(frozen=True)
class BaselineMetrics:
    """One row of the experiment comparison table.

    Every variant (dense, top-1, top-2, shared, bias-balanced, ...) fills
    in the same six fields, so a later table just stacks rows.
    """
    name: str                          # e.g. "DenseLM-anchor"
    total_params: int                  # all learnable parameters
    active_params_per_token: int       # the cost the model actually pays per token
    train_loss: float                  # nats; estimate_loss over N_eval_iters
    val_loss: float                    # nats; estimate_loss over N_eval_iters
    tokens_per_sec: float              # forward-only throughput estimate
    sample_prefix: str                 # first ~32 characters of a sampled continuation

    def __post_init__(self) -> None:
        if self.total_params <= 0:
            raise ValueError(f"total_params must be positive; got {self.total_params}")
        if self.active_params_per_token <= 0:
            raise ValueError(
                f"active_params_per_token must be positive; got {self.active_params_per_token}"
            )
        if self.active_params_per_token > self.total_params:
            raise ValueError(
                f"active_params_per_token ({self.active_params_per_token}) cannot "
                f"exceed total_params ({self.total_params})"
            )


def count_parameters(model: nn.Module) -> int:
    """Total learnable parameter count (all leaves of ``model.parameters()``)."""
    return sum(p.numel() for p in model.parameters())


def estimate_active_parameters(model: nn.Module) -> int:
    """How many parameters one forward pass over one token actually touches.

    For a dense model every parameter is touched per token, so the answer is
    ``count_parameters(model)``. Chapters 3-10 will provide MoE-aware overrides
    that subtract the dormant expert columns.
    """
    return count_parameters(model)


def measure_tokens_per_sec(
    model: nn.Module,
    tokens: torch.Tensor,
    *,
    batch_size: int,
    block_size: int,
    n_iters: int,
    generator: Optional[torch.Generator] = None,
) -> float:
    """Forward-only throughput in tokens / second over ``n_iters`` random batches.

    No backward, no optimizer step --- this is the wall-clock cost of inference
    on the configured shapes. Reported by the same harness that produces the
    train/val loss numbers.
    """
    if n_iters <= 0:
        raise ValueError("n_iters must be positive")
    was_training = model.training
    model.eval()
    tokens_per_batch = batch_size * block_size
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_iters):
            x, _ = get_batch(
                tokens, batch_size=batch_size, block_size=block_size, generator=generator,
            )
            model(x)
    elapsed = time.perf_counter() - start
    if was_training:
        model.train()
    if elapsed <= 0.0:
        raise RuntimeError("measure_tokens_per_sec saw zero elapsed time; raise n_iters")
    return n_iters * tokens_per_batch / elapsed


def format_metrics_table(rows: Iterable[BaselineMetrics]) -> str:
    """Pretty-print a list of metrics rows as a fixed-width comparison table."""
    rows = list(rows)
    if not rows:
        return "(no rows)"
    header = (
        f"{'name':<22}{'total':>10}{'active/tok':>12}{'train':>9}{'val':>8}"
        f"{'tok/s':>10}  sample"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"{r.name:<22}{r.total_params:>10}{r.active_params_per_token:>12}"
            f"{r.train_loss:>9.4f}{r.val_loss:>8.4f}{r.tokens_per_sec:>10.1f}  "
            f"{r.sample_prefix!r}"
        )
    return "\n".join(lines)
