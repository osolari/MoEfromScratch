"""Multi-head causal self-attention (Section 2.3).

The chapter-2 baseline reuses the (B, T, D) sequence from Section 2.2 and
mixes positions through scaled dot-product attention with a causal mask:

    scores[b, h, t, s] = (q[b, h, t, :] . k[b, h, s, :]) / sqrt(d_head)
    scores            <- masked_fill(scores, ~causal_mask, -inf)
    attn              = softmax(scores, dim=-1)             # (B, nh, T, T)
    head_out          = attn @ v                            # (B, nh, T, d_head)
    y                 = out_proj(merge_heads(head_out))     # (B, T, D)

The mask is registered as a buffer (not a parameter) so it moves with
``.to(device)`` but is not learned. The decoder-interface invariant
``(B, T, D) -> (B, T, D)`` from Chapter 1 still holds.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """Compact multi-head causal self-attention.

    Args:
        d_model:        D. Must be divisible by ``n_heads``.
        n_heads:        number of parallel attention heads; ``d_head = D / n_heads``.
        context_length: T_max; the (T_max, T_max) lower-triangular mask buffer.
    """

    def __init__(self, d_model: int, n_heads: int, context_length: int) -> None:
        super().__init__()
        if min(d_model, n_heads, context_length) <= 0:
            raise ValueError("d_model, n_heads, context_length must be positive")
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.context_length = context_length
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        causal_mask = torch.tril(
            torch.ones(context_length, context_length, dtype=torch.bool)
        )
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"x must be (B, T, D); got shape {tuple(x.shape)}")
        B, T, D = x.shape
        if D != self.d_model:
            raise ValueError(f"expected last dim {self.d_model}, got {D}")
        if T > self.context_length:
            raise ValueError(
                f"sequence length {T} exceeds context_length {self.context_length}"
            )

        # Project to Q, K, V in one matmul, then split.
        qkv = self.qkv(x)                                            # (B, T, 3D)
        q, k, v = qkv.chunk(3, dim=-1)                               # each (B, T, D)

        # Split heads:  (B, T, D)  ->  (B, nh, T, d_head)
        def split_heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        q, k, v = split_heads(q), split_heads(k), split_heads(v)

        # Scaled dot-product attention with a causal mask.
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B, nh, T, T)
        mask = self.causal_mask[:T, :T]                              # (T, T)
        scores = scores.masked_fill(~mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)                             # (B, nh, T, T)
        head_out = attn @ v                                          # (B, nh, T, d_head)

        # Merge heads:  (B, nh, T, d_head)  ->  (B, T, D)
        merged = head_out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(merged)                                 # (B, T, D)

    def attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Return the attention probability tensor ``(B, nh, T, T)``.

        Provided for diagnostics: row sums must equal 1 and the strict upper
        triangle must be exactly zero.
        """
        if x.ndim != 3:
            raise ValueError(f"x must be (B, T, D); got {tuple(x.shape)}")
        B, T, D = x.shape
        if D != self.d_model:
            raise ValueError(f"expected last dim {self.d_model}, got {D}")
        if T > self.context_length:
            raise ValueError(
                f"sequence length {T} exceeds context_length {self.context_length}"
            )
        qkv = self.qkv(x)
        q, k, _ = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        mask = self.causal_mask[:T, :T]
        scores = scores.masked_fill(~mask, float("-inf"))
        return F.softmax(scores, dim=-1)
