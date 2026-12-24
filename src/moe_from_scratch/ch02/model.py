"""Dense decoder block + dense language model + training/sampling utilities (2.5).

The supplementary dense model combines the components from labs 2.1–2.4.
Its toy corpus and model settings are independent of the published baseline.

    embed (token + position)  ─►  [ LN -> attention -> residual
                                     LN -> dense FFN -> residual ] x n_layers
                              ─►  LN -> linear (D -> V) -> logits (B, T, V)

The dense FFN is the replacement point for a mixture of experts.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import CausalSelfAttention
from .dataset import get_batch
from .embedding import TokenPositionEmbedding
from .ffn import DenseFFN


@contextmanager
def _evaluating(model: nn.Module) -> Iterator[None]:
    """Temporarily disable training and gradients, preserving mixed submodule modes."""
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        for module, training in modes:
            module.training = training


class DenseDecoderBlock(nn.Module):
    """Pre-norm decoder block: LN -> attention -> residual; LN -> FFN -> residual."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        hidden: int,
        context_length: int,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, context_length)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = DenseFFN(d_model, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class DenseLM(nn.Module):
    """Dense decoder-only language model."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        hidden: int,
        n_layers: int,
        context_length: int,
    ) -> None:
        super().__init__()
        if min(vocab_size, d_model, n_heads, hidden, n_layers, context_length) <= 0:
            raise ValueError("all sizes must be positive")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.context_length = context_length
        self.embed = TokenPositionEmbedding(vocab_size, d_model, context_length)
        self.blocks = nn.ModuleList([
            DenseDecoderBlock(d_model, n_heads, hidden, context_length)
            for _ in range(n_layers)
        ])
        self.ln_final = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """(B, T) long -> logits (B, T, V)."""
        x = self.embed(input_ids)
        for block in self.blocks:
            x = block(x)
        x = self.ln_final(x)
        return self.lm_head(x)

    def loss(self, input_ids: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        """Next-token cross-entropy averaged over B*T."""
        if input_ids.shape != target_ids.shape:
            raise ValueError(
                f"input/target shape mismatch: {tuple(input_ids.shape)} "
                f"vs {tuple(target_ids.shape)}"
            )
        logits = self(input_ids)                                         # (B, T, V)
        return F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),                        # (B*T, V)
            target_ids.reshape(-1),                                      # (B*T,)
        )

    def sample(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Multinomial sampling. ``prompt_ids``: (1, T_p) long; returns (1, T_p + max_new_tokens)."""
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1:
            raise ValueError(f"prompt_ids must be (1, T_p); got {tuple(prompt_ids.shape)}")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        with _evaluating(self):
            ids = prompt_ids.clone()
            for _ in range(max_new_tokens):
                ids_cond = ids[:, -self.context_length:]                 # crop to context
                logits = self(ids_cond)                                  # (1, T, V)
                probs = F.softmax(logits[:, -1, :], dim=-1)              # (1, V)
                next_id = torch.multinomial(probs, num_samples=1, generator=generator)
                ids = torch.cat([ids, next_id], dim=1)
            return ids


def train_step(
    model: DenseLM,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    grad_clip: Optional[float] = 1.0,
) -> float:
    """One forward / backward / clip / step. Returns scalar loss."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = model.loss(input_ids, target_ids)
    loss.backward()
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
    optimizer.step()
    return float(loss.detach())


def estimate_loss(
    model: DenseLM,
    tokens: torch.Tensor,
    *,
    batch_size: int,
    block_size: int,
    n_iters: int,
    generator: Optional[torch.Generator] = None,
) -> float:
    """Average next-token loss over ``n_iters`` random batches."""
    if n_iters <= 0:
        raise ValueError("n_iters must be positive")
    with _evaluating(model):
        total = 0.0
        for _ in range(n_iters):
            x, y = get_batch(
                tokens, batch_size=batch_size, block_size=block_size, generator=generator,
            )
            total += float(model.loss(x, y))
        return total / n_iters
