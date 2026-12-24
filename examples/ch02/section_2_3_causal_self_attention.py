"""Section 2.3 diagnostic: no future-token information leak.

Run from the repo root:

    python examples/ch02/section_2_3_causal_self_attention.py

Builds a multi-head causal self-attention block with the supplementary lab
shape (B=2, T=8, D=16, n_heads=2 so d_head=8), runs the seed-0 embedded
batch through it, then verifies the central property of causal attention:
**perturbing the input at position t cannot change the output at any
position s < t**. The book checks causality in
book/saim/ch02/01_main-chapter-code/step_03_attention.py.
"""

from __future__ import annotations

import torch

from moe_from_scratch.ch02 import (
    REFERENCE_CORPUS,
    CausalSelfAttention,
    TokenPositionEmbedding,
    get_batch,
    make_split,
)


def main() -> None:
    torch.manual_seed(0)
    B, T, D, n_heads = 2, 8, 16, 2

    # Pipeline so far: text -> tokens -> batch -> embeddings -> attention.
    split = make_split(REFERENCE_CORPUS, val_fraction=0.1)
    V = split.tokenizer.vocab_size
    embed = TokenPositionEmbedding(vocab_size=V, d_model=D, context_length=T)
    attn  = CausalSelfAttention(d_model=D, n_heads=n_heads, context_length=T)

    gen = torch.Generator().manual_seed(0)
    input_ids, _ = get_batch(split.train, batch_size=B, block_size=T, generator=gen)
    with torch.no_grad():
        x = embed(input_ids)                                  # (B, T, D)

    print(f"D={D}  n_heads={n_heads}  d_head={attn.d_head}  T_max={T}")
    print(f"attn input shape:  {tuple(x.shape)}")
    with torch.no_grad():
        y = attn(x)
    print(f"attn output shape: {tuple(y.shape)}")
    assert y.shape == x.shape, f"shape drift: {y.shape}"

    # Attention probabilities: row sums == 1, strict upper triangle == 0.
    with torch.no_grad():
        weights = attn.attention_weights(x)                   # (B, nh, T, T)
    row_sums = weights.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)
    upper = torch.triu(weights, diagonal=1)
    assert float(upper.abs().sum()) == 0.0, "non-zero attention weight in upper triangle"
    print("Each row sums to one within tolerance. All future positions have zero weight.")

    # Falsifiable diagnostic: perturb only position T-1 of the input; outputs
    # at positions 0..T-2 must be byte-for-byte identical.
    perturbed = x.clone()
    perturbed[:, T - 1, :] = torch.randn(B, D, generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        y_p = attn(perturbed)
    max_drift_past = float((y[:, : T - 1, :] - y_p[:, : T - 1, :]).abs().max())
    last_drift     = float((y[:, T - 1, :]    - y_p[:, T - 1, :]   ).abs().max())
    print(f"max |y - y'| at positions 0..T-2: {max_drift_past:.3e}   "
          f"(must be 0; future cannot leak into past)")
    print(f"max |y - y'| at position T-1:     {last_drift:.3e}   "
          f"(non-zero; the perturbation actually moves something)")
    assert max_drift_past == 0.0, "BROKEN CAUSAL MASK: perturbing position T-1 changed earlier outputs"
    assert last_drift > 0.0, "attention is collapsing onto a constant; perturbation should be felt at T-1"

    print()
    print("OK: causal mask holds; tokens cannot attend to future positions.")


if __name__ == "__main__":
    main()
