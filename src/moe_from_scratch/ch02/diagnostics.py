"""Baseline diagnostics for the supplementary Section 2.6 lab.

Collect model size, training and validation losses, throughput and a sample
for this lab's toy corpus. Chapter 11 uses its own controlled study and
records in book/saim/reference/ch11/.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable, Optional

import torch
import torch.nn as nn

from .dataset import get_batch
from .model import DenseLM, _evaluating


@dataclass(frozen=True)
class BaselineMetrics:
    """One row of supplementary lab results, including a single-token count."""
    name: str                          # e.g. "DenseLM-anchor"
    total_params: int                  # all learnable parameters
    active_params_per_token: int       # logical count for a single-token input
    train_loss: float                  # nats; estimate_loss over N_eval_iters
    val_loss: float                    # nats; estimate_loss over N_eval_iters
    tokens_per_sec: float              # forward-only throughput estimate
    sample_prefix: str                 # prompt and sampled continuation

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


def estimate_active_parameters(model: DenseLM, input_ids: torch.Tensor | None = None) -> int:
    """Count distinct parameter elements used by this lab's untied dense model.

    A single token uses one row from each embedding table and all dense
    parameters, including the full vocabulary projection. For an explicit
    (B, T) batch, count each distinct token and position row once across the
    batch. This logical count gives no estimate of memory traffic or runtime.
    """
    token = model.embed.token_embed
    position = model.embed.position_embed
    token_rows = position_rows = 1
    if input_ids is not None:
        if input_ids.ndim != 2 or not input_ids.numel() or input_ids.dtype != torch.long:
            raise ValueError("expected a nonempty (B, T) tensor of long token IDs")
        position_rows = input_ids.shape[1]
        if position_rows > position.num_embeddings:
            raise ValueError("input exceeds the context length")
        if (input_ids < 0).any() or (input_ids >= token.num_embeddings).any():
            raise ValueError("token ID outside the vocabulary")
        token_rows = input_ids.unique().numel()
    dense = count_parameters(model) - token.weight.numel() - position.weight.numel()
    return dense + token_rows * token.embedding_dim + position_rows * position.embedding_dim


def measure_tokens_per_sec(
    model: nn.Module,
    tokens: torch.Tensor,
    *,
    batch_size: int,
    block_size: int,
    n_iters: int,
    generator: Optional[torch.Generator] = None,
) -> float:
    """Estimate CPU tokens per second over ``n_iters`` random batches.

    Prepare all batches and warm up once before timing the forward loop.
    This short wall-clock sample depends on the machine and system load.
    """
    if n_iters <= 0:
        raise ValueError("n_iters must be positive")
    if tokens.device.type != "cpu":
        raise ValueError("this wall-clock timer requires CPU tokens")
    batches = [
        get_batch(tokens, batch_size=batch_size, block_size=block_size, generator=generator)[0]
        for _ in range(n_iters)
    ]
    tokens_per_batch = batch_size * block_size
    with _evaluating(model):
        model(batches[0])  # untimed warmup
        start = time.perf_counter()
        for x in batches:
            model(x)
        elapsed = time.perf_counter() - start
    if elapsed <= 0.0:
        raise RuntimeError("measure_tokens_per_sec saw zero elapsed time; raise n_iters")
    return n_iters * tokens_per_batch / elapsed


def format_metrics_table(rows: Iterable[BaselineMetrics]) -> str:
    """Pretty-print a list of metrics rows as a fixed-width comparison table."""
    rows = list(rows)
    if not rows:
        return "(no rows)"
    header = (
        f"{'name':<22}{'stored':>10}{'1 token':>12}{'train':>9}{'val':>8}"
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
