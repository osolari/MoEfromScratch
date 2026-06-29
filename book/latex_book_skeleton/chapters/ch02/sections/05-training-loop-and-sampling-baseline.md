# 2.5 Training loop and sampling baseline

Sections 2.1–2.4 produced every piece the dense baseline needs: a $(B, T)$ batch loader with the shift identity, a $(B, T, D)$ embedding, a causally-masked $(B, T, D) \to (B, T, D)$ attention block, and the dense FFN sub-layer Chapter 3 will replace. The pieces have to actually *train* before we can use them as a comparison anchor; until the dense model's loss curve and a sampled continuation exist, every MoE number later in the book is unmoored. This section wires the four pieces into a single `DenseLM`, runs the training loop for 200 steps, and produces the first sample.

> **Figure 2.5** — Top row: each training step pulls a $(B,T)$ batch, runs the dense LM forward, computes next-token cross-entropy, backpropagates, clips the gradient norm, and steps AdamW. Bottom row: sampling crops the running prompt to $T_{\max}$, runs the same forward, draws the next token via softmax + multinomial, and appends. Rendered via TikZ in the PDF version.

```text
training loop  (repeat 200 steps, seed 0, clip = 1.0)
  ┌──────────┐    ┌────────────┐    ┌──────────────┐    ┌──────────────┐    ┌────────────┐
  │ get_batch│──► │ DenseLM    │──► │ cross-entropy│──► │ backward +   │──► │ AdamW step │
  │  (B,T)   │    │  forward   │    │   loss       │    │ clip_grad    │    │  η=1e-2    │
  └────▲─────┘    └────────────┘    └──────────────┘    └──────────────┘    └─────┬──────┘
       │                                                                         │
       └─────────────────────────────────────────────────────────────────────────┘

sampling   (after training, prompt = "the ")
  ┌──────────┐    ┌─────────────┐    ┌──────────────┐    ┌────────────────┐
  │ prompt   │──► │ DenseLM     │──► │ softmax +    │──► │ append, repeat │
  │ "the "   │    │ crop to T_max│   │ multinomial  │    │   32 times     │
  └────▲─────┘    └─────────────┘    └──────────────┘    └────────┬───────┘
       │                                                          │
       └──────────────────────────────────────────────────────────┘
   output: "the the car d the og oarn the fat sa"
```

Take the chapter-2 anchor mini-example: $B = 2$, $T = 8$, $D = 16$, $H = 64$, $n_h = 2$ heads, $n_{\text{layers}} = 2$ decoder blocks, vocabulary $V = 19$ from the reference corpus. With those sizes the full `DenseLM` carries $7{,}040$ parameters: embedding tables $304 + 128 = 432$; per block, one QKV projection at $3 D^2 = 768$ plus one output projection at $D^2 = 256$ ($1024$ for attention) plus one FFN pair at $2 D H = 2048$ plus two LayerNorms at $2 D = 32$ each ($64$); two blocks give $2 \cdot 3{,}136 = 6{,}272$; the final LayerNorm adds $32$; the language-model head adds $D V = 304$. Summing: $432 + 6{,}272 + 32 + 304 = 7{,}040$.

Name the new objects. We keep $B, T, D, H, V, T_{\max}$ from earlier sections. New here: $n_{\text{layers}}$, the number of decoder blocks; $\mathcal{L}(\theta)$, the next-token cross-entropy averaged over the $B \cdot T$ positions; $\eta$, the AdamW learning rate; and the gradient-norm clip $c$. Two helper functions support the loop: `train_step(model, x, y, optimizer, grad_clip)` performs one forward / backward / clip / step and returns the scalar loss, and `estimate_loss(model, tokens, ...)` averages the loss over a few random batches with the model in eval mode.

**Table 2.5 — Training and sampling contract for the dense baseline.** The numbers in the right column are what the seed-0 smoke run produces after 200 AdamW steps with $\eta = 10^{-2}$.

| Component                          | Shape / type            | Role                                                                          | Anchor number (seed 0)                                                  |
|------------------------------------|-------------------------|-------------------------------------------------------------------------------|-------------------------------------------------------------------------|
| `DenseLM`                          | $\sim 7{,}040$ params   | Full model: embed → $n_{\text{layers}}$ decoder blocks → LN → linear $D \to V$. | $7{,}040$ (V=19, D=16, H=64, $n_h$=2, $n_{\text{layers}}$=2).           |
| `logits`                           | $(B, T, V)$             | `DenseLM(input_ids)`.                                                         | Shape preserved by the decoder interface.                               |
| $\mathcal{L}(\theta)$ initial      | scalar                  | Cross-entropy averaged over $B\cdot T$ positions at random init.              | $\approx \ln V = 2.94$ nats (measured $3.19$).                          |
| $\mathcal{L}(\theta)$ after 200 steps | scalar                | Same loss after AdamW + grad-clip at $1.0$.                                   | Train $1.01$, val $1.05$ (drop $\approx 2.2$ nats).                     |
| `sample(prompt, 32)`               | $(1, |\text{prompt}|+32)$ long | Multinomial sampling with crop to `context_length`.                    | From `"the "`, seed 7: `"the the car d the og oarn the fat sa"`.        |
| Failure mode                       | —                       | forgetting `optimizer.zero_grad()` or the grad clip.                          | Loss plateaus or diverges; the smoke-train assertion fires.             |
| **Diagnostic**                     | —                       | *Falsifiable:* initial loss $\approx \ln V$; after 200 steps train loss drops by ≥ $0.5$ nats; sampled chars stay in the training vocabulary. | Failures land in the assertions of the example and the pytest.  |

The loss is the standard next-token cross-entropy.

$$
\mathcal{L}(\theta)
\;=\;
-\,\frac{1}{B\,T}\sum_{b=1}^{B}\sum_{t=1}^{T}
   \log p_\theta\!\bigl(\mathrm{target}_{b,t}\,\bigm|\,\mathrm{input}_{b,:t}\bigr),
\qquad
p_\theta(\cdot \mid x)
\;=\;
\operatorname{softmax}\bigl(\mathrm{DenseLM}(x)\bigr)
\;\in\; \mathbb{R}^{V}.
$$

The equation has one subtlety worth flagging: the average is over $B \cdot T$ positions, not over $B$. Every position predicts a next token, so an $8$-step batch produces $16$ supervision signals per row, not one. With $V = 19$ vocabulary characters and a freshly initialised model, the logits are near-uniform and the loss starts at roughly $\ln V \approx 2.94$ nats; a working training loop pushes it well below that within a few hundred steps.

The listing assembles the model and the training routine. The decoder block follows the standard pre-norm pattern (LayerNorm → attention → residual; LayerNorm → FFN → residual); the model stacks $n_{\text{layers}}$ of them between the embedding and the LM head. The single line worth circling is `self.ffn = DenseFFN(d_model, hidden)` inside the block — the Chapter-3 patch replaces *only that line* with `self.ffn = MoELayer(d_model, hidden, n_experts, top_k)`.

```python
class DenseDecoderBlock(nn.Module):
    """Pre-norm: LN -> attn -> +residual; LN -> FFN -> +residual."""
    def __init__(self, d_model, n_heads, hidden, context_length):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(d_model), CausalSelfAttention(d_model, n_heads, context_length)
        self.ln2, self.ffn  = nn.LayerNorm(d_model), DenseFFN(d_model, hidden)   # <- swap for MoELayer in Ch.3
    def forward(self, x):                                                       # (B, T, D)
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

class DenseLM(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, hidden, n_layers, context_length):
        super().__init__()
        self.embed    = TokenPositionEmbedding(vocab_size, d_model, context_length)
        self.blocks   = nn.ModuleList([DenseDecoderBlock(d_model, n_heads, hidden, context_length)
                                       for _ in range(n_layers)])
        self.ln_final = nn.LayerNorm(d_model)
        self.lm_head  = nn.Linear(d_model, vocab_size, bias=False)
        self.context_length = context_length
    def forward(self, input_ids):                                               # (B, T) -> (B, T, V)
        x = self.embed(input_ids)
        for block in self.blocks: x = block(x)
        return self.lm_head(self.ln_final(x))
    def loss(self, input_ids, target_ids):
        logits = self(input_ids)                                                # (B, T, V)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                               target_ids.reshape(-1))

def train_step(model, x, y, optimizer, grad_clip=1.0):
    optimizer.zero_grad(set_to_none=True)
    loss = model.loss(x, y); loss.backward()
    if grad_clip is not None:
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
    optimizer.step()
    return float(loss.detach())

# Smoke train (seed 0, 200 AdamW steps, lr=1e-2): 3.19 -> 1.01 nats;
# sample("the ") -> "the the car d ..."
```

The example script under `examples/ch02/` runs the full anchor: it builds the model ($7{,}040$ parameters), prints the initial train and val loss (close to $\ln V = 2.94$; measured $3.19$ and $3.16$ on this run), runs $200$ AdamW steps with seed-1 batches, and prints the train-step loss every $50$ steps. At step $200$ the train loss settles at $1.01$ nats and the validation loss at $1.05$ — the model has not memorised but has clearly learned the chapter's letter statistics. Sampling $32$ characters from the prompt `"the "` with sample-seed $7$ produces `"the the car d the og oarn the fat sa"`: the model has picked up the corpus's habit of starting clauses with `the`, and every emitted character lives inside the $19$-character training vocabulary.

> **Diagnostic.** Track train and validation loss plus samples at fixed intervals. Run `python examples/ch02/section_2_5_training_loop_and_sampling.py` and verify the printed numbers: `model parameters: 7040`; `step 0: train_loss = 3.1894    val_loss = 3.1622    (ln(V) = 2.9444)`; `step 200: train_loss = 1.0076    val_loss = 1.0547`; the sample line starts with `"the the"` and contains 36 characters total. Then `pytest tests/ch02/ -q` should add 19 new tests (ch02 72/72) covering decoder-block shape and causality, full-model forward shape, initial-loss-near-ln-V, the single-batch overfit sanity, sampling-respects-context, deterministic `estimate_loss`, and the end-to-end smoke-train drop on the reference corpus.

Now that the dense baseline works, the next chapter isolates the expert and router pieces.
