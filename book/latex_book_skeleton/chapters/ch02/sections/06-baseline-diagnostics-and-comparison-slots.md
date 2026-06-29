# 2.6 Baseline diagnostics and comparison slots

Section 2.5 trained the dense baseline and printed two numbers — a train loss and a sampled continuation. Two numbers is not yet a baseline: a baseline is the row of a comparison table whose schema every later variant agrees to fill in. Without that shared schema, the Chapter 11 ablation matrix becomes a pile of ad-hoc print statements, and the central MoE claim — *total* parameters grow with $E$, *active* parameters per token stay near the dense number — has no consistent column to live in. This section locks the schema, fills its first row, and ships the chapter-2 glossary.

> **Figure 2.6** — On the left, the seven fields of `BaselineMetrics`. On the right, the first row, filled by the chapter-2 anchor: $7{,}040$ total parameters; the same $7{,}040$ active per token (dense ⇒ every parameter is touched per token); train loss $1.0076$, val loss $1.0547$; a positive throughput; the sampled continuation from 2.5. Below, the empty rows Chapters 3–10 will fill. Rendered via TikZ in the PDF version.

```text
schema                                     ──fill──►  first row (DenseLM-anchor)
  ┌──────────────────────────────────┐                ┌────────────────────────────────────┐
  │ name                             │                │ total = 7040                       │
  │ total_params                     │                │ active/token = 7040  (= total)     │
  │ active_params_per_token          │                │ L_train = 1.0076                    │
  │ train_loss                       │                │ L_val   = 1.0547                    │
  │ val_loss                         │                │ ρ = positive & finite              │
  │ tokens_per_sec                   │                │ 'the the car d the og oarn the...' │
  │ sample_prefix                    │                └────────────────────────────────────┘
  └──────────────────────────────────┘
                                                          ▼
                                rows added by Chapters 3-10 (stack below):
                                  MoE-top1-naive       total ↑    active/token ↓
                                  MoE-top2-naive       total ↑    active/token ↓
                                  MoE-top2-capacity    total ↑    active/token ↓
                                  MoE-top2-aux-loss    total ↑    active/token ↓
                                  MoE-top2-shared      total ↑    active/token ↓
                                  MoE-bias-balanced    total ↑    active/token ↓
```

Take the chapter-2 anchor mini-example: the model is the $7{,}040$-parameter `DenseLM` from Section 2.5, trained for $200$ seed-1 AdamW steps. The new symbols in this section are field names rather than tensor dimensions: $P_{\text{total}}$ for total parameters, $P^{\text{token}}_{\text{active}}$ for parameters touched per token, $\rho$ for forward-only throughput in tokens / second, $s$ for the sampled prefix string. For a dense model $P^{\text{token}}_{\text{active}} = P_{\text{total}}$ exactly; the Chapter 3 MoE rows will be the first time the two columns diverge.

**Table 2.6 — The comparison-row schema for the rest of the book.** Every variant in Chapters 3–10 produces one row with these six fields, then Chapter 11 stacks them into the ablation matrix.

| Field (schema)                  | Filled by                                | Why it matters                                                                                              | First row (DenseLM)                                |
|---------------------------------|------------------------------------------|-------------------------------------------------------------------------------------------------------------|----------------------------------------------------|
| `name`                          | caller (variant tag)                     | Identifies the row in Ch. 11's ablation matrix.                                                            | `"DenseLM-anchor"`                                  |
| `total_params`                  | `count_parameters(model)`                | Memory cost; grows with $E$ when MoE arrives.                                                              | $7{,}040$                                           |
| `active_params_per_token`       | `estimate_active_parameters(model)`      | What the model actually pays per token; *this* is what MoE shrinks while `total_params` grows.              | $7{,}040$ (dense $=$ total)                         |
| `train_loss`                    | `estimate_loss(..., train)`              | Anchor for fit quality on the chapter-2 corpus.                                                            | $1.0076$ nats                                       |
| `val_loss`                      | `estimate_loss(..., val)`                | Anchor for generalisation; flags overfit.                                                                  | $1.0547$ nats                                       |
| `tokens_per_sec`                | `measure_tokens_per_sec(...)`            | Wall-clock throughput; MoE may or may not improve it (Chapter 12 says when).                                | positive & finite (machine-dependent)               |
| `sample_prefix`                 | `model.sample("the ", 32, ...)`          | Qualitative read-out: vocabulary use, repetition, on-corpus.                                              | `"the the car d the og oarn the fat sa"`            |
| Invariant                       | `active_params_per_token ≤ total_params` | Enforced in `BaselineMetrics.__post_init__`; an MoE row reporting otherwise is wrong.                       | Holds with equality for dense.                      |

A row of the comparison table is just the tuple of fields with one invariant.

$$
\text{row}_{\text{variant}}
\;=\;
\bigl(
   \underbrace{P_{\text{total}}}_{\text{count\_parameters}},
   \underbrace{P_{\text{active}}^{\text{token}}}_{\text{estimate\_active\_parameters}},
   \underbrace{\mathcal{L}_{\text{train}}}_{\text{estimate\_loss(train)}},
   \underbrace{\mathcal{L}_{\text{val}}}_{\text{estimate\_loss(val)}},
   \underbrace{\rho}_{\text{tokens / sec}},
   \underbrace{s}_{\text{sample prefix}}
\bigr),
\qquad
P_{\text{active}}^{\text{token}} \;\le\; P_{\text{total}}.
$$

The equation writes the schema as a tuple and ends with the only invariant that survives across all variants: $P^{\text{token}}_{\text{active}} \le P_{\text{total}}$. The dataclass constructor refuses any row that violates it; an MoE row that reports more active per-token compute than the bank itself stores is a bug, not a configuration. The full row for the dense baseline has $P^{\text{token}}_{\text{active}} = P_{\text{total}}$ as a tight equality, which is what makes the baseline "the most expensive everything is active" anchor.

The listing implements the schema and the three helpers that fill it. The `estimate_active_parameters` body is one line today — it returns the total — but the comment flags the MoE override that lands in Chapter 3.

```python
@dataclass(frozen=True)
class BaselineMetrics:
    name: str
    total_params:            int           # all learnable parameters
    active_params_per_token: int           # what one token actually pays
    train_loss:    float
    val_loss:      float
    tokens_per_sec: float                  # forward-only throughput
    sample_prefix: str                     # first ~32 chars of a sampled continuation
    # invariant: active_params_per_token <= total_params

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())

def estimate_active_parameters(model):
    # Dense: every parameter is touched per token. MoE chapters override.
    return count_parameters(model)

def measure_tokens_per_sec(model, tokens, *, batch_size, block_size, n_iters, generator=None):
    model.eval()
    tokens_per_batch = batch_size * block_size
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_iters):
            x, _ = get_batch(tokens, batch_size=batch_size, block_size=block_size, generator=generator)
            model(x)
    return n_iters * tokens_per_batch / (time.perf_counter() - start)

# First row of the comparison table (chapter-2 dense baseline):
#   DenseLM-anchor   total=7040  active/tok=7040  train=1.0076  val=1.0547   tok/s=...
#                    sample = 'the the car d the og oarn the fat sa'
```

The example script under `examples/ch02/` runs the chapter-2 anchor end-to-end one more time, fills out `BaselineMetrics`, asserts the deterministic fields (total = $7040$, active = total, train ≈ $1.0076$, val ≈ $1.0547$, sample begins with `"the the"`), and prints the formatted single-row table. That printed line is literally the first row of every comparison table the rest of the book will produce.

Before the chapter closes, write the new vocabulary down. Chapter 1's glossary covered $\{B, T, D, H, N, E, K, S, \alpha, x, s, \mathcal{T}_t, g, b, y\}$; Chapter 2 added the following:

| Symbol                          | Meaning                                            | Shape                       | Code object                                  |
|---------------------------------|----------------------------------------------------|-----------------------------|----------------------------------------------|
| $V$                             | vocabulary size                                    | scalar                      | `tokenizer.vocab_size`                       |
| $N_{\text{train}}, N_{\text{val}}$ | train / val token-stream lengths               | scalars                     | `split.train.numel()`                        |
| $T_{\max}$                      | maximum context length                             | scalar                      | `config.context_length`                      |
| $n_h$                           | number of attention heads                          | scalar                      | `config.n_heads`                             |
| $d_{\text{head}}$               | per-head channel width $D / n_h$                   | scalar                      | `attn.d_head`                                |
| $M$                             | additive causal mask ($-\infty$ above diagonal)   | $(T_{\max}, T_{\max})$ bool | `attn.causal_mask`                           |
| $n_{\text{layers}}$             | number of decoder blocks                           | scalar                      | `config.n_layers`                            |
| $\mathcal{L}(\theta)$           | next-token cross-entropy averaged over $B \cdot T$ | scalar                      | `model.loss(x, y)`                           |
| $\eta$                          | AdamW learning rate                                | scalar                      | `optimizer.defaults["lr"]`                   |
| $c$                             | gradient-norm clip                                 | scalar                      | `grad_clip`                                  |
| $P_{\text{total}}$              | total learnable parameters                         | scalar                      | `count_parameters(model)`                    |
| $P^{\text{token}}_{\text{active}}$ | parameters touched per token                    | scalar                      | `estimate_active_parameters(model)`          |
| $\rho$                          | forward-only throughput                            | scalar (tok/s)              | `measure_tokens_per_sec(...)`                |
| $s$                             | sampled continuation prefix                        | string                      | `tokenizer.decode(model.sample(...))`        |

> **Diagnostic.** Write the first baseline row in the experiment comparison table. Run `python examples/ch02/section_2_6_baseline_diagnostics.py` and verify the printed row: `DenseLM-anchor    7040    7040    1.0076  1.0547   ρ   'the the car d the og oarn the fat sa'`. Then `pytest tests/ch02/ -q` should add 14 new tests (ch02 86/86) covering parameter counting, active-equals-total for dense, throughput positivity and training-mode restoration, the dataclass invariant ($P^{\text{token}}_{\text{active}} \le P_{\text{total}}$), and the multi-row stacking that lets later chapters extend the table.

The next chapter replaces the dense FFN with a small expert bank and a router.
