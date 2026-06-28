# 1.3 A tiny routing story

Section 1.2 ended with a slogan — run $K$ of $E$ experts per token — but the slogan did not say what data flows between the router, the experts, and the combine. Before we open any model code, walk one batch through that picture by hand. Use four tokens, four experts, and the smallest non-trivial setting, top-$K = 2$. Every number in this section is materialised; the section's contract is the resulting set of tensor shapes.

> **Figure 1.3** — A storyboard of one MoE layer step: the four tokens \{cat, sat, code, runs\} produce a $(4,4)$ router-score matrix; the two highest scores per row (green) are selected; their softmax values become the gate matrix (gold, rows sum to 1); the gates weight the selected expert outputs to form $y_t$. Rendered via TikZ in the PDF version.

```text
tokens                scores (N,E)              top-K picks                gates (N,K)            output
                  ┌─────────────────┐     ┌─────────────────┐     ┌──────────┐
cat   ─► │ 2.0  0.3  1.5 -1.0 │ ─► │ ●            ● │ ─► │ 0.62  0.38 │
sat   ─► │ 0.5  2.5  0.2  1.0 │ ─► │     ●         ● │ ─► │ 0.82  0.18 │ ─► y = Σ g · expert
code  ─► │-0.5  1.2  2.0  0.8 │ ─► │     ●  ●       │ ─► │ 0.69  0.31 │
runs  ─► │ 0.1  0.7  0.4  1.9 │ ─► │     ●         ● │ ─► │ 0.77  0.23 │
                  └─────────────────┘     └─────────────────┘     └──────────┘
                                              K = 2 per row              rows sum to 1
```

Pick four words: `[cat, sat, code, runs]`. They are stand-ins, so we will not embed them; instead we hand-code a $(4, 4)$ router-score matrix that says how much each word "wants" each expert. The dense FFN of Section 1.1 had no such matrix: every token went through the same block. The MoE layer needs one, and Figure 1.3 shows where it sits in the data flow.

Name the tensors before we start writing them. Let $N$ be the flattened token count and $E$ the expert count (here $N = E = 4$). The router emits a score tensor $s \in \mathbb{R}^{N \times E}$ with $s_{t,i}$ the score of token $t$ for expert $i$. Apply $\operatorname{top}{-}K$ over the last axis to get a selection $\mathcal{T}_t \subset \{1, \dots, E\}$ of size $K = 2$ per token; that gives an index tensor of shape $(N, K)$ and a values tensor of the same shape. Run softmax over only the selected values (not all $E$) and you have a gate tensor $g \in \mathbb{R}^{N \times K}$ whose rows sum to one. The combine $y_t = \sum_{i \in \mathcal{T}_t} g_{t,i} \, \mathrm{expert}_i(x_t)$ then produces an output of shape $(N, D)$. The decoder interface $(B, T, D)$ is intact.

**Table 1.3 — Tensor contract for one MoE layer step.** The toy story instantiates this with $N=4$, $E=4$, $K=2$, and hand-coded scores.

| Concept                                | Local definition                                                            | Shape / code object                            | Why it matters / check                                                                          |
|----------------------------------------|-----------------------------------------------------------------------------|------------------------------------------------|-------------------------------------------------------------------------------------------------|
| Router scores $s$                      | Real-valued affinity of token $t$ for expert $i$.                          | $(N, E)$; `story.scores`                       | Whatever produces these, the rest of the layer treats them as opaque.                           |
| Top-$K$ index set $\mathcal{T}_t$       | Indices of the $K$ largest entries of row $s_t$.                            | $(N, K)$; `story.indices` from `torch.topk`    | Selects which experts run; everything outside $\mathcal{T}_t$ is dropped.                       |
| Selected scores                        | Values of $s_{t,i}$ at $i \in \mathcal{T}_t$, in descending order.          | $(N, K)$; first return of `torch.topk`         | Input to the gate softmax; sorted so gate[0] is the largest.                                    |
| Gates $g_{t,i}$                        | Softmax over selected scores, $i \in \mathcal{T}_t$.                       | $(N, K)$; `story.gates`                        | *Falsifiable:* $\sum_{i \in \mathcal{T}_t} g_{t,i} = 1$ for every token.                        |
| Expert output $\mathrm{expert}_i(x_t)$ | What expert $i$ would emit if it ran on token $t$.                         | $(D,)$ per call; later $(N, D)$ when batched   | Only $K$ of these are computed per token; the rest are skipped.                                 |
| Combined output $y_t$                  | Weighted combine $\sum_{i \in \mathcal{T}_t} g_{t,i} \, \mathrm{expert}_i(x_t)$. | $(N, D)$; `story.combined`                     | Reads out the gate matrix into the chosen columns when experts are one-hot.                     |
| Failure mode                           | Softmax taken over *all* $E$ scores before top-$K$.                         | —                                              | Gates would no longer sum to 1 on the selected $K$ alone; the diagnostic catches this.          |

The equation is the only thing the rest of the book needs to remember from this section.

$$
\mathcal{T}_t = \operatorname*{top\,K}_{i \in \{1,\dots,E\}} s_{t,i},
\qquad
g_{t,i} = \frac{\exp(s_{t,i})}{\sum_{j \in \mathcal{T}_t} \exp(s_{t,j})}
\;\;\text{for}\;\; i \in \mathcal{T}_t,
\qquad
y_t = \sum_{i \in \mathcal{T}_t} g_{t,i} \, \mathrm{expert}_i(x_t) .
$$

The equation has three steps in one line. The first picks indices; nothing has been weighted yet. The second normalises the $K$ selected scores into a per-token probability distribution; the unselected $E - K$ experts contribute zero. The third combines the chosen experts' outputs with those weights. The crucial detail is that the softmax is taken *after* top-$K$, only over the selected entries. Taking the softmax first and then sub-selecting would leave the gates summing to something less than one, which is the failure mode the table calls out.

The listing below realises the equation as a handful of lines of PyTorch and matches `src/moe_from_scratch/ch01/routing_story.py`. The experts are kept deliberately fake — one-hot vectors $e_i \in \mathbb{R}^E$ — so that $y_t$ literally writes the gate vector into the columns chosen by $\mathcal{T}_t$, and the diagnostic is a single `allclose`.

```python
import torch
import torch.nn.functional as F

# Step 1: hand-coded router scores for 4 tokens over 4 experts.
scores = torch.tensor(
    [[ 2.0,  0.3,  1.5, -1.0],     # cat
     [ 0.5,  2.5,  0.2,  1.0],     # sat
     [-0.5,  1.2,  2.0,  0.8],     # code
     [ 0.1,  0.7,  0.4,  1.9]],    # runs
)                                  # shape: (N=4, E=4)

# Step 2: top-K selection.
topk_values, indices = torch.topk(scores, k=2, dim=-1)   # both (N, K)

# Step 3: softmax over the K selected scores only.
gates = F.softmax(topk_values, dim=-1)                   # (N, K), rows sum to 1

# Step 4: weighted combine over the selected experts.
expert_outputs = torch.eye(scores.shape[-1])             # (E, D=E) one-hot stand-in
selected = expert_outputs[indices]                       # (N, K, D)
y = (gates.unsqueeze(-1) * selected).sum(dim=1)          # (N, D)

# Diagnostic: gates sum to 1 per token; combine reads out the gate matrix.
assert torch.allclose(gates.sum(dim=-1), torch.ones(4))
assert torch.isclose(y[0, 0], gates[0, 0]) and torch.isclose(y[0, 2], gates[0, 1])
```

Running the script under `examples/ch01/` prints the score matrix, the top-$K$ indices, and the gate matrix:

| token  | indices |     | gates  |        |
|-------:|:-------:|:---:|:------:|:------:|
| `cat`  |   0     | 2   | 0.622  | 0.378  |
| `sat`  |   1     | 3   | 0.818  | 0.182  |
| `code` |   2     | 1   | 0.690  | 0.310  |
| `runs` |   3     | 1   | 0.769  | 0.231  |

Every row of the gate column sums to one. With one-hot expert outputs, the combined tensor is the same matrix rewritten into the columns named by `indices`; rows still sum to one. That last property is the section's diagnostic: any error in the softmax-over-selected step (taking it over all $E$, normalising twice, forgetting to gather the selected values) breaks it.

> **Diagnostic.** Check that gates for each token sum to one after top-$K$ normalization. Run `python examples/ch01/section_1_3_a_tiny_routing_story.py` and verify the printed "Row sums of gates" line is all ones, then `pytest tests/ch01/ -q` should report at least 10 new tests covering shape, sum-to-one, top-$K$ identity, and the combine read-out.

This toy flow becomes the shape contract for every later implementation.
