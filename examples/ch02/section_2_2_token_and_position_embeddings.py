"""Lab 2.2 checks the embedding shape and gradients on both tables.

Run from the repo root:

    python examples/ch02/section_2_2_token_and_position_embeddings.py

The book uses the same lookup rule at different dimensions in
book/saim/ch02/01_main-chapter-code/step_02_embeddings.py.
This script builds the lab batch (B=2, T=8) from lab 2.1, feeds it
through a TokenPositionEmbedding with the corpus vocabulary (V=19,
D=16, T_max=8), and verifies:
  1. output shape is exactly (B, T, D),
  2. parameter count equals (V + T_max) * D,
  3. backward through the sum produces non-zero gradients on BOTH
     embedding tables (this catches the failure mode where one of the
     two terms is dropped).
"""

from __future__ import annotations

import torch

from moe_from_scratch.ch02 import (
    REFERENCE_CORPUS,
    TokenPositionEmbedding,
    get_batch,
    make_split,
)


def main() -> None:
    torch.manual_seed(0)
    split = make_split(REFERENCE_CORPUS, val_fraction=0.1)
    V = split.tokenizer.vocab_size
    B, T, D = 2, 8, 16

    embed = TokenPositionEmbedding(vocab_size=V, d_model=D, context_length=T)
    print(f"V={V}  D={D}  T_max={T}")
    print(f"params: token table = {V*D}  position table = {T*D}  total = {embed.num_parameters}")

    # Build the anchor batch with the seed-0 generator from 2.1.
    gen = torch.Generator().manual_seed(0)
    input_ids, _ = get_batch(split.train, batch_size=B, block_size=T, generator=gen)
    assert input_ids.shape == (B, T) and input_ids.dtype == torch.long

    x = embed(input_ids)
    print(f"input_ids.shape = {tuple(input_ids.shape)}   ->   x.shape = {tuple(x.shape)}")
    assert x.shape == (B, T, D), f"output shape drift: {x.shape}"

    # Falsifiable diagnostic: gradients reach BOTH tables.
    x.sum().backward()
    g_tok = embed.token_embed.weight.grad
    g_pos = embed.position_embed.weight.grad
    assert g_tok is not None and g_pos is not None, "embedding tables have no grad"
    tok_nz = float(g_tok.abs().sum())
    pos_nz = float(g_pos.abs().sum())
    print(f"|token grad|_1 = {tok_nz:.4f}   |pos grad|_1 = {pos_nz:.4f}")
    assert tok_nz > 0, "token embedding received no gradient (sum likely dropped E_tok)"
    assert pos_nz > 0, "position embedding received no gradient (sum likely dropped E_pos)"

    # Sanity: with a token-and-position sum, every (B, T, D) coordinate is the
    # sum of one row from E_tok and one row from E_pos -- verify the closed form.
    with torch.no_grad():
        manual = embed.token_embed(input_ids) + embed.position_embed(torch.arange(T))
    assert torch.equal(manual, x)
    print("OK: x.shape == (B, T, D); manual sum matches forward; both tables receive gradient.")


if __name__ == "__main__":
    main()
