# 1.1 The dense FFN bottleneck

A dense decoder layer has a sub-layer that almost every paper draws as a small unmarked box: the feed-forward network. It is a two-matrix block that lifts each token from width $D$ to a wider hidden space $H$ and projects it back. Once you count what that block actually does, it is the most expensive part of the layer, and it is the part that has nothing to do with the token's identity. Self-attention reuses information across positions. The dense FFN, by contrast, runs the same heavy computation for every token independently. That is the cost we want to make visible before we propose any sparsity.

> **Figure 1.1** — Dense decoder block with the FFN path highlighted as the always-on compute region. Self-attention mixes context (muted); the dense FFN multiplies every token by both $W_1$ and $W_2$, so every token pays for every hidden unit. Rendered via TikZ in the PDF version.

```text
tokens (B,T,D) ──► self-attention ──► [ Dense FFN: W1 (D×H), W2 (H×D) ] ──► output (B,T,D)
                                       ▲
                                       every token → all H hidden units
                                       cost per token = 2·D·H MADs
```

Fix the smallest example that still has the bottleneck in it. Take a four-token batch with $D = 8$ and an FFN expansion factor of $4$, so $H = 32$. Each token enters the FFN as a length-$8$ vector and walks through a $D \times H = 8 \times 32$ matrix, becomes a length-$32$ activation, and walks back through an $H \times D = 32 \times 8$ matrix. Count the multiply-adds along that walk and you are counting how much compute the layer charges this batch.

Before writing the cost down, name the tensors. Let $B$ be the batch size, $T$ the sequence length, $D$ the model width, and $H$ the FFN hidden width. Flatten the batch and the sequence into a single token axis of length $N = B\,T$, so the block sees a token matrix of shape $(N, D)$. The up-projection $W_1$ has shape $(D, H)$ and the down-projection $W_2$ has shape $(H, D)$. The hidden activation is $h = \mathrm{GELU}(x W_1) \in \mathbb{R}^{N \times H}$; the output is $y = h W_2 \in \mathbb{R}^{N \times D}$. Everything stays in the decoder's $(B, T, D)$ interface, which is the invariant we promised to keep all the way to the end of the build ladder.

**Table 1.1 — Shape and cost contract for the dense FFN block.** Every token traverses every hidden unit, so cost scales with the product $N \cdot D \cdot H$.

| Concept              | Local definition                                                | Shape / code object                       | Why it matters / check                                                            |
|----------------------|-----------------------------------------------------------------|-------------------------------------------|-----------------------------------------------------------------------------------|
| Block input $x$      | Hidden state arriving at the FFN sub-layer of a decoder block.  | $(B, T, D)$; `x: Tensor`                  | Decoder interface stays $x \to y$ with shape $(B,T,D)$.                           |
| Up-projection $W_1$  | Maps each token from width $D$ to the wider hidden space $H$.   | $(D, H)$; `DenseFFN.up.weight`            | Cost grows linearly in $H$: increase $H$ and every token pays more.               |
| Hidden activation $h$| The expanded representation $h = \mathrm{GELU}(x W_1)$.         | $(B, T, H)$; `F.gelu(self.up(x))`         | Materialised for every token, even when most coordinates are tiny.                |
| Down-projection $W_2$| Projects $h$ back to model width.                               | $(H, D)$; `DenseFFN.down.weight`          | Doubles the per-token MAD count; symmetric partner of $W_1$.                      |
| Per-token cost       | MADs paid by one token to traverse $W_1$ then $W_2$.            | $2 D H$; `cost.mads_per_token`            | Falsifiable: `dense_ffn_cost` reports $512$ for $D=8, H=32$.                      |
| Failure mode         | Treating $H$ as "free" because parameters look small.           | —                                         | Doubling $H$ doubles compute for *every* token in the batch.                      |

The accounting is now mechanical. The up-projection costs $N D H$ multiply-adds (one for every entry of an $N \times H$ output, each accumulating $D$ products). The down-projection costs the symmetric $N H D$. Their sum is the cost of the block.

$$
\mathrm{MADs}_{\text{dense FFN}}(N, D, H)
\;=\;
\underbrace{N \cdot D \cdot H}_{\text{up-projection } x W_1}
\;+\;
\underbrace{N \cdot H \cdot D}_{\text{down-projection } h W_2}
\;=\;
2 \, N \, D \, H .
$$

Two things in the equation matter. First, the cost is the product of three independent knobs: the token count $N$, the model width $D$, and the hidden width $H$. Touching any of them moves cost linearly. Second, the cost has no token-specific term. There is no $i$ in the expression, no notion of "which token is this". The block charges the same compute for a punctuation token as for a high-information word.

We can turn this into a tiny piece of runnable code that we will rely on across the book whenever we need to compare a dense baseline against a routed alternative. The function below mirrors the cost formula one-for-one; the matching PyTorch `DenseFFN` module lives next to it under `src/moe_from_scratch/ch01/` and is the block we will literally replace in Chapter 3.

```python
def dense_ffn_cost(n_tokens, d_model, hidden):
    # W1: (D, H) and W2: (H, D); biases ignored.
    params         = 2 * d_model * hidden          # storage
    mads_per_token = 2 * d_model * hidden          # x @ W1  +  h @ W2
    total_mads     = n_tokens * mads_per_token     # linear in N and in H
    return params, mads_per_token, total_mads

# Mini-example: a 4-token batch, d_model = 8, FFN expansion factor 4 (so H = 32).
params, per_tok, total = dense_ffn_cost(n_tokens=4, d_model=8, hidden=32)
assert (params, per_tok, total) == (512, 512, 2048)
```

The `assert` is the section's falsifiable check: for the mini-example, the block stores $512$ parameters, spends $512$ multiply-adds per token, and $2048$ multiply-adds in total. Break the cost formula — swap $2 D H$ for $D H$, say, or forget the down-projection — and the assertion fails. The companion script under `examples/ch01/` repeats the mini-example, then sweeps $H \in \{16, 32, 64, 128, 256\}$ and prints a small table; the total MAD column strictly increases, with each doubling of $H$ doubling the total. That is the bottleneck made explicit: the dense FFN's cost goes up linearly with $H$, and every token in the batch pays the same multiplier.

> **Diagnostic.** A small cost table proving that increasing $H$ increases every token path. Run `python examples/ch01/section_1_1_dense_ffn_cost.py` and verify that the printed MAD totals satisfy $1024 < 2048 < 4096 < 8192 < 16384$ for $H \in \{16, 32, 64, 128, 256\}$, and that `pytest tests/ch01/ -q` reports 11 passing tests.

Once the bottleneck is visible, the next question is whether every token really needs the same FFN.
