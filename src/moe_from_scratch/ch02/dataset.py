"""Character-level dataset and next-token batch loader (Section 2.1).

The dense Transformer baseline needs a small, deterministic, end-to-end
pipeline: text -> token IDs -> randomly-sliced (B, T) input batches with
matching (B, T) targets shifted by one position. Every later model variant
(top-1, top-2, shared experts, MiniDeepSeekMoE) consumes the same batches.

The reference corpus deliberately reuses the four words from the Chapter 1
routing story (cat, sat, code, runs) so the reader can carry the same
worked example forward.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch


# A short, repetitive corpus. Lowercase ASCII letters and spaces only.
# 27-char vocabulary; long enough for B=2, T=8 batches with a train/val split.
REFERENCE_CORPUS = (
    "the cat sat on the mat the dog ran on the road "
    "code runs fast and the bat flies far the cat "
    "and the dog and the bat all sat on the mat "
    "code and run and sat and flew and ran and the"
)


@dataclass(frozen=True)
class CharTokenizer:
    """Reversible character-level tokenizer.

    ``vocab`` is the sorted list of unique characters in the source text;
    the token ID of a character is its position in that list.
    """
    vocab: tuple
    stoi: dict          # char -> id
    itos: dict          # id   -> char

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        chars = tuple(sorted(set(text)))
        stoi = {ch: i for i, ch in enumerate(chars)}
        itos = {i: ch for i, ch in enumerate(chars)}
        return cls(vocab=chars, stoi=stoi, itos=itos)

    def encode(self, s: str) -> torch.Tensor:
        return torch.tensor([self.stoi[ch] for ch in s], dtype=torch.long)

    def decode(self, ids) -> str:
        # Accepts a 1-D tensor or any iterable of ints.
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return "".join(self.itos[int(i)] for i in ids)


@dataclass(frozen=True)
class TextSplit:
    """A train/val split of token IDs."""
    train: torch.Tensor       # (n_train,) long
    val: torch.Tensor         # (n_val,)   long
    tokenizer: CharTokenizer


def make_split(text: str, val_fraction: float = 0.1) -> TextSplit:
    """Tokenize ``text`` and split tail ``val_fraction`` for validation."""
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1); got {val_fraction}")
    tok = CharTokenizer.from_text(text)
    ids = tok.encode(text)
    n_val = max(1, int(len(ids) * val_fraction))
    n_train = len(ids) - n_val
    if n_train <= 0:
        raise ValueError(f"text too short: {len(ids)} tokens leaves 0 for train")
    return TextSplit(train=ids[:n_train], val=ids[n_train:], tokenizer=tok)


def get_batch(
    tokens: torch.Tensor,
    *,
    batch_size: int,
    block_size: int,
    generator: torch.Generator | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample a next-token training batch from a 1-D token stream.

    Args:
        tokens:      shape ``(N_tokens,)``, dtype long.
        batch_size:  number of independent samples ``B``.
        block_size:  context length ``T``.
        generator:   optional ``torch.Generator`` for reproducibility.

    Returns:
        ``(input_ids, target_ids)`` both of shape ``(B, T)``. For every row,
        ``target_ids[t] == tokens[start + 1 + t]``, so ``target_ids[t] ==
        input_ids[t+1]`` for ``t = 0, 1, ..., T-2`` (the next-token relation
        Section 2.1 verifies).
    """
    if tokens.ndim != 1:
        raise ValueError(f"tokens must be 1-D; got shape {tuple(tokens.shape)}")
    if batch_size <= 0 or block_size <= 0:
        raise ValueError("batch_size and block_size must be positive")
    # We need T+1 tokens to form one (input, target) pair.
    n = tokens.shape[0]
    if n < block_size + 1:
        raise ValueError(
            f"need at least block_size+1 = {block_size + 1} tokens; got {n}"
        )

    high = n - block_size
    starts = torch.randint(0, high, (batch_size,), generator=generator)
    input_ids  = torch.stack([tokens[s:s + block_size]           for s in starts])
    target_ids = torch.stack([tokens[s + 1:s + 1 + block_size]   for s in starts])
    return input_ids, target_ids
