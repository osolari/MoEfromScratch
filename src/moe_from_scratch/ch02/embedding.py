"""Token and position embeddings (Section 2.2).

The chapter-2 baseline turns a (B, T) tensor of integer token IDs into a
(B, T, D) tensor of dense vectors by summing two table lookups:

    x[b, t]  =  E_tok[input_ids[b, t]]  +  E_pos[t]

The two embedding tables are independent learnable parameters; the
chapter-level invariant requires the output to land at shape (B, T, D)
so the rest of the decoder block (attention, FFN, MoE replacements) can
consume it without further reshaping.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TokenPositionEmbedding(nn.Module):
    """Sum of a token-ID embedding and a position-index embedding.

    Args:
        vocab_size:     ``V`` — number of distinct token IDs.
        d_model:        ``D`` — embedding dimension (model width).
        context_length: ``T_max`` — maximum sequence length supported;
                        forward raises if ``T > T_max``.

    Shapes:
        input  ``input_ids``: ``(B, T)`` long.
        output ``x``:         ``(B, T, D)`` float.
    """

    def __init__(self, vocab_size: int, d_model: int, context_length: int) -> None:
        super().__init__()
        if min(vocab_size, d_model, context_length) <= 0:
            raise ValueError("vocab_size, d_model, context_length must be positive")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.context_length = context_length
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.position_embed = nn.Embedding(context_length, d_model)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError(
                f"input_ids must be (B, T) long; got shape {tuple(input_ids.shape)}"
            )
        if input_ids.dtype != torch.long:
            raise TypeError(f"input_ids must be long; got {input_ids.dtype}")
        T = input_ids.shape[1]
        if T > self.context_length:
            raise ValueError(
                f"sequence length {T} exceeds context_length {self.context_length}"
            )
        positions = torch.arange(T, device=input_ids.device)        # (T,)
        return self.token_embed(input_ids) + self.position_embed(positions)  # (B, T, D)

    @property
    def num_parameters(self) -> int:
        """Total parameters across both embedding tables: (V + T_max) * D."""
        return (self.vocab_size + self.context_length) * self.d_model
