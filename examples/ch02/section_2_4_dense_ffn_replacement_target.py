"""Section 2.4 diagnostic: the dense FFN preserves the (B, T, D) interface and
is mathematically per-token (so the flatten / unflatten view is exact).

Run from the repo root:

    python examples/ch02/section_2_4_dense_ffn_replacement_target.py

The published FFN in book/saim/ch02/01_main-chapter-code/step_04_model.py
has three projections and a SiLU gate. This lab reuses the two-projection
GELU block from lab 1.1,
threads the seed-0 anchor batch (B=2, T=8, D=16) through embed -> attention,
then runs the FFN with H=64. Verifies three things:

  1. Output shape is exactly (B, T, D) for the anchor and a second
     configuration (D=32, H=128).
  2. Parameter count matches the lab formula 2*D*H.
  3. The FFN is per-token: dense_ffn(x) is byte-identical to
     unflatten(dense_ffn(flatten(x))). This is the property MoE will
     preserve when it dispatches each flattened token to its experts.
"""

from __future__ import annotations

import torch

from moe_from_scratch.ch02 import (
    REFERENCE_CORPUS,
    CausalSelfAttention,
    DenseFFN,
    TokenPositionEmbedding,
    dense_ffn_cost,
    flatten_tokens,
    get_batch,
    make_split,
    unflatten_tokens,
)


def main() -> None:
    torch.manual_seed(0)

    # Lab configuration
    B, T, D, H, n_heads = 2, 8, 16, 64, 2
    split = make_split(REFERENCE_CORPUS, val_fraction=0.1)
    embed = TokenPositionEmbedding(vocab_size=split.tokenizer.vocab_size,
                                   d_model=D, context_length=T)
    attn  = CausalSelfAttention(d_model=D, n_heads=n_heads, context_length=T)
    ffn   = DenseFFN(d_model=D, hidden=H)

    gen = torch.Generator().manual_seed(0)
    input_ids, _ = get_batch(split.train, batch_size=B, block_size=T, generator=gen)
    with torch.no_grad():
        x_embed = embed(input_ids)
        x_mixed = attn(x_embed)
        x_ffn   = ffn(x_mixed)

    print(f"GELU lab: D={D}  H={H}  T={T}  B={B}")
    print(f"embed (B,T,D)     = {tuple(x_embed.shape)}")
    print(f"attn  (B,T,D)     = {tuple(x_mixed.shape)}")
    print(f"ffn   (B,T,D)     = {tuple(x_ffn.shape)}")
    assert x_ffn.shape == (B, T, D)

    # Parameter accounting matches dense_ffn_cost from Section 1.1.
    cost = dense_ffn_cost(n_tokens=B * T, d_model=D, hidden=H)
    counted = sum(p.numel() for p in ffn.parameters())
    print(f"params: 2*D*H = {cost.params}    counted = {counted}    "
          f"MADs/token = {cost.mads_per_token}    total MADs = {cost.total_mads}")
    assert counted == cost.params == 2 * D * H == 2048
    assert cost.total_mads == 2 * (B * T) * D * H == 32768

    # The dense FFN is per-token: flatten -> apply -> unflatten is byte-identical.
    flat, bt = flatten_tokens(x_mixed)
    with torch.no_grad():
        x_via_flat = unflatten_tokens(ffn(flat), bt)
    assert torch.equal(x_ffn, x_via_flat), \
        "the dense FFN must be exactly per-token (no cross-token mixing)"
    print("per-token equivalence: dense_ffn(x) == unflatten(dense_ffn(flatten(x)))")

    # Second configuration (D=32, H=128) preserves the interface invariant.
    D2, H2 = 32, 128
    ffn2 = DenseFFN(d_model=D2, hidden=H2)
    x2 = torch.randn(3, 4, D2)
    y2 = ffn2(x2)
    assert y2.shape == x2.shape
    params2 = sum(p.numel() for p in ffn2.parameters())
    print(f"sanity: D={D2}, H={H2} -> params = {params2} = 2*D*H = {2*D2*H2}; "
          f"shape preserved: {tuple(x2.shape)} -> {tuple(y2.shape)}")
    assert params2 == 2 * D2 * H2 == 8192

    print()
    print("OK: dense FFN preserves (B,T,D), 2*D*H param count holds, and the "
          "block is per-token (no cross-token mixing).")


if __name__ == "__main__":
    main()
