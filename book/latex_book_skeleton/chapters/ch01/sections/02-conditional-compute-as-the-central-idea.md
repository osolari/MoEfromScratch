# 1.2 Conditional compute as the central idea

Section 1.1 ended on an uncomfortable number: every token in the batch pays $2 D H$ multiply-adds, and the only way to make the FFN "smarter" was to push $H$ up and pay more. Conditional compute attacks that constraint directly. Instead of one fixed FFN, place a bank of $E$ small FFNs inside the layer and choose, per token, which $K$ of them to run. The model now has many more parameters than before, but any individual token still pays for only $K$ of those experts. MoE is not a new model family — it is a selective FFN.

> **Figure 1.2** — Conditional compute schematic. Four tokens flow through a router that emits a score vector of length $E$; only the top-$K$ experts per token (drawn as solid green routes) run their FFN. The expert bank grows with $E$, but every token still pays only for $K$ experts. Rendered via TikZ in the PDF version.

```text
t1 ─┐                              ┌── expert 1 ──┐
t2 ─┤    ┌─────────────────────┐   ├── expert 2 ──┤
t3 ─┼───►│ router: scores (N,E)│──►├── expert 3 ──┼──► output (B,T,D)
t4 ─┘    └─────────────────────┘   └── expert 4 ──┘
              top-K = 2 per token        bank of E = 4 experts
              active fraction α = K / E = 0.5
```

Figure 1.2 shows the picture in one frame: tokens enter, the router emits a score row per token, the top-$K$ routes are highlighted in green, and the unchosen routes stay muted. Take the same mini-example we used to measure the dense block ($N = 4$ tokens, $D = 8$, $H = 32$) and replace its single FFN with a bank of $E = 4$ experts. Each expert is a dense FFN of exactly the shape we already counted: $2 D H = 512$ parameters. Pick $K = 2$ experts per token and you have run two dense FFNs for each of the four tokens. Compare that against making the bank bigger ($E = 16$, $K = 2$ unchanged) and a useful asymmetry appears: the bank quadruples, but each token's compute does not move.

Three numbers carry this section. The token count $N = B\,T$ and the FFN shape constants $D$ and $H$ are inherited from Section 1.1. The two new constants are $E$, the number of experts in the bank, and $K$, the number of experts each token activates. The router's output is a tensor of shape $(N, E)$ of real-valued scores; selecting the top-$K$ entries per row produces an index tensor of shape $(N, K)$ that names which experts run for each token. The decoder interface $(B, T, D) \to (B, T, D)$ is untouched.

**Table 1.2 — Dense baseline versus conditional-compute MoE** for $N=4$ tokens, $D=8$, $H=32$. Growing the expert bank $E$ inflates total parameters but leaves per-token compute pinned to $K \cdot 2 D H$.

| Quantity                          | Dense baseline       | MoE path                                                                            | Caveat                                                                                                 | Measurement                       |
|-----------------------------------|----------------------|-------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------|-----------------------------------|
| Total FFN parameters $P_{\text{bank}}$  | $2 D H = 512$        | $E \cdot 2 D H$: *grows with the expert count* ($E{=}4 \to 2048$; $E{=}16 \to 8192$) | MoE does *not* reduce parameters. It enlarges the bank.                                                | `cost.bank_params`                |
| Activated params / token $P^{\text{token}}_{\text{active}}$ | $2 D H = 512$        | $K \cdot 2 D H$: depends on $K$ only; $K{=}2 \to 1024$                              | Equal to running $K$ dense FFNs for that token.                                                        | `cost.active_params_per_token`    |
| Active fraction $\alpha$                | $1.0$                | $K / E$ ($\tfrac{2}{4}=0.5$ or $\tfrac{2}{16}=0.125$)                              | Shrinks as you scale $E$; the bank gets sparser, not the compute per token.                            | `cost.active_fraction`            |
| Per-batch active MADs                   | $N \cdot 2 D H = 2048$ | $N \cdot K \cdot 2 D H = 4096$                                                     | Compute per token is fixed; the bank size $E$ has no effect on this column.                            | `cost.active_mads`                |
| Failure mode                            | —                    | Confusing $\alpha$ shrink with a wall-clock speedup.                                | Reduced activated compute is not automatic wall-clock speedup; dispatch overhead lives in later chapters. | Watch FLOPs vs runtime in Ch.11/12 |

The accounting follows from the picture. The expert bank stores $E$ copies of the dense FFN, so its parameter count is $E$ times the dense number. For any one token, only $K$ of those experts contribute compute, so the activated parameter count per token is $K$ times the dense number. The ratio of these two quantities is the section's headline number, the *active fraction* $\alpha = K/E$.

$$
\underbrace{P_{\text{bank}} = E \cdot (2 D H)}_{\text{total expert parameters}}
\qquad
\underbrace{P_{\text{active}}^{\text{token}} = K \cdot (2 D H)}_{\text{activated per token}}
\qquad
\underbrace{\alpha = \tfrac{K}{E}}_{\text{active fraction}} .
$$

The equation is deliberately small because the trade it encodes is the central one. The total parameter bank $P_{\text{bank}}$ grows linearly in $E$; the activated parameters per token $P^{\text{token}}_{\text{active}}$ grow linearly in $K$. Set $K$ small and $E$ large and $\alpha$ shrinks: the bank gets sparser, not the per-token compute. Notice what the equation does *not* promise. It does not promise wall-clock speedup — that depends on dispatch and is the subject of Chapters 6 and 12. It does not promise fewer total parameters — $E$ multiplies them. It promises one thing: per-token compute is decoupled from total parameter count.

The cost formula has a one-line code analogue, and the smallest possible router output is one line of PyTorch. Both fragments below are in `src/moe_from_scratch/ch01/conditional_compute.py` as `expert_bank_cost` and `topk_expert_ids`; the example script under `examples/ch01/` drives them with the mini-example.

```python
def expert_bank_cost(n_tokens, d_model, hidden, n_experts, top_k):
    expert_params           = 2 * d_model * hidden        # one dense FFN
    bank_params             = n_experts * expert_params   # E experts in the bank
    active_params_per_token = top_k * expert_params       # only K run per token
    active_fraction         = top_k / n_experts           # K / E
    active_mads             = n_tokens * top_k * expert_params
    return bank_params, active_params_per_token, active_fraction, active_mads

# Smallest possible "router output": top-k expert IDs per token.
def topk_expert_ids(scores, top_k):
    # scores: (N, E) real numbers; one row per token, one column per expert.
    _, indices = torch.topk(scores, k=top_k, dim=-1)
    return indices                                         # (N, K) long

# Mini-example: E = 4, K = 2 vs. E = 16, K = 2, with N = 4, D = 8, H = 32.
small = expert_bank_cost(4, 8, 32, n_experts=4,  top_k=2)
big   = expert_bank_cost(4, 8, 32, n_experts=16, top_k=2)
assert small[2] == 0.5   and small[3] == 4096   # K/E = 1/2, 4096 active MADs
assert big[2]   == 0.125 and big[3]   == 4096   # K/E = 1/8, same active MADs
```

The two `assert`s are the section's falsifiable check. With $E = 4$, $K = 2$, the active fraction is $0.5$; with $E = 16$, $K = 2$, it is $0.125$; and in both cases the activated MAD total is $4096$. Break the link between $\alpha$ and $K/E$ — replace `top_k / n_experts` with `top_k / n_tokens`, say — and the assertion fails immediately. The companion script prints both rows side by side, then samples random scores and routes the four tokens through `topk_expert_ids` so the reader sees that "the router" is, at this stage of the book, two lines of PyTorch returning a $(N, K)$ index tensor.

> **Diagnostic.** Compute the active fraction for $E = 4,\,K = 2$ and $E = 16,\,K = 2$. Run `python examples/ch01/section_1_2_conditional_compute.py` and verify $\alpha = 0.5$ in the first row, $\alpha = 0.125$ in the second, and `active_mads` identical at $4096$ in both. Then run `pytest tests/ch01/ -q` and expect at least 14 additional tests covering the cost formulas and the top-$K$ chooser.

Selective compute creates a new component: the router, which needs its own tensor contract.
