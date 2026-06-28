# 1.5 The MiniDeepSeekMoE build ladder

Section 1.4 declared four skeleton classes and an interface invariant; what it did not do is name the order in which we fill them in or the model we are aiming at. This section does both. The target model is **MiniDeepSeekMoE-16x2**: six decoder layers, model width $256$, sixteen routed experts per MoE layer with top-$K=2$, one shared expert that always runs. We will not write that model first. We will start from a much smaller smoke configuration — two layers, four routed experts, one shared expert — and grow it one rung at a time, keeping a runnable diagnostic at every rung.

> **Figure 1.5** — The build ladder. Twelve rungs from the dense baseline (Ch. 2) up to inference and scaling (Ch. 12). Colour groups: dense (gray), routed top-$K$ (purple), capacity / load (gold), shared experts and bias balancing (green), evaluation (red). Smoke config runs from Ch. 3; MiniDeepSeekMoE-16x2 is operational at Ch. 10. Rendered via TikZ in the PDF version.

```text
  Ch.12  Inference, performance, scaling                              ◄─ MiniDeepSeekMoE-16x2
  Ch.11  Training, diagnostics, ablation matrix                          fully operational
  Ch.10  Assemble MiniDeepSeekMoE end-to-end                          ◄──┘
  Ch. 9  Auxiliary-loss-free balancing  (biased select, unbiased combine)
  Ch. 8  Shared + fine-grained routed experts
  Ch. 7  Router training: aux + z loss
  Ch. 6  Vectorized dispatch + capacity
  Ch. 5  Top-2 routing, weighted combine
  Ch. 4  Top-1 routing, Switch-style dispatch
  Ch. 3  First MoE layer: Router, ExpertMLP, naive dispatch           ◄─ Smoke config
  Ch. 2  Dense Transformer baseline (attention + dense FFN)              runs from here
  Ch. 1  (here)  shapes, contract, build ladder
```

Figure 1.5 colours the rungs by build phase: gray for the dense baseline, purple for routed top-$K$, gold for capacity and load, green for shared experts and bias balancing, red for evaluation and inference. Begin at the bottom of the ladder. Chapter 2 builds the dense Transformer baseline: tokenizer, embeddings, causal self-attention, the dense FFN whose cost we already counted in Section 1.1, and a training loop that runs on a laptop. The MoE layer has nowhere to live without that scaffold, and Chapter 2's diagnostic — a loss curve that decreases on a tiny dataset — becomes the comparison point for every later experiment. From there the ladder climbs through routed experts (Ch. 3–6), training stabilisers (Ch. 7), shared and fine-grained experts (Ch. 8), and auxiliary-loss-free balancing (Ch. 9) before the full model is assembled in Chapter 10. Chapters 11 and 12 are evaluation and inference rather than construction; they consume the model rather than add to it.

The notation does not change at the top of the ladder; it only adds two symbols. We keep $B, T, D, N, E, K$ from earlier sections. Chapter 8 introduces $S$, the number of shared experts (always $\ge 0$; the book uses $S=1$). Chapter 9 introduces a router-bias buffer $b \in \mathbb{R}^E$ that nudges expert selection without entering the gate-weighted combine. The full forward equation for one MoE layer follows.

$$
y_t
\;=\;
\underbrace{x_t}_{\text{residual (Ch.\,2)}}
\;+\;
\underbrace{\sum_{j=1}^{S} \mathrm{shared}_j(x_t)}_{\text{shared experts (Ch.\,8)}}
\;+\;
\underbrace{\sum_{i \in \mathcal{T}_t} g_{t,i}\, \mathrm{routed}_i(x_t)}_{\text{top-}K\text{ routed experts (Ch.\,3-6)}},
$$

$$
\mathcal{T}_t \;=\; \operatorname*{top\,K}_i\,(s_{t,i} + b_i),
\qquad
g_{t,i} \;=\; \operatorname{softmax}_{i \in \mathcal{T}_t}(s_{t,i})
\quad \text{(unbiased, Ch.\,9).}
$$

The equation packs the entire build into one line. The residual $x_t$ comes from Chapter 2. The shared-expert sum $\sum_{j=1}^{S} \mathrm{shared}_j(x_t)$ comes online in Chapter 8 and runs for every token regardless of routing. The routed-expert combine $\sum_{i \in \mathcal{T}_t} g_{t,i}\,\mathrm{routed}_i(x_t)$ is built up across Chapters 3–6, weighted by gates that we already computed by hand in Section 1.3. The two annotations under $\mathcal{T}_t$ and $g_{t,i}$ are the only subtle part: the top-$K$ selection uses the *biased* score $s_{t,i} + b_i$ (Chapter 9), but the gates are softmax over the *unbiased* selected scores $s_{t,i}$. That asymmetry is the MiniDeepSeekMoE invariant we will protect for the rest of the book.

**Table 1.5 — Chapter-by-chapter milestones for MiniDeepSeekMoE.** Each row names the build step, what it adds to the layer, and the falsifiable diagnostic that lands in that chapter (mirrored in `chapter_milestones()`).

| Ch. | Build step                              | What enters the model                                   | Diagnostic that lands                                                  |
|----:|-----------------------------------------|---------------------------------------------------------|------------------------------------------------------------------------|
| 1   | From dense to conditional compute       | Notation, ladder, contract.                             | $\alpha = K/E$ matches book equation; shapes pass.                     |
| 2   | Dense Transformer baseline              | Tokenizer, embeddings, attention, dense FFN.            | Generation runs; loss decreases on tiny dataset.                       |
| 3   | Experts, routers, first MoE layer       | `ExpertMLP`, `Router`, naive dispatch.                  | Naive MoE matches a hand-built routing-story tensor.                   |
| 4   | Top-1 routing, Switch-style dispatch    | Assignment masks, expert buckets, capacity drops.       | Load histogram + dropped-token count reported.                         |
| 5   | Top-2 routing, weighted combine         | Two-expert paths, normalized gates.                     | Per-token gates sum to $1$; top-2 beats top-1 on toy loss.             |
| 6   | Vectorized dispatch + capacity          | Flattened token batch, capacity factor, overflow.       | Vectorized layer matches naive layer within tolerance.                 |
| 7   | Router training, load-balancing losses  | Auxiliary load loss, z-loss, dashboards.                | Aux+z-loss reduce expert-load variance during training.                |
| 8   | Shared + fine-grained routed experts    | Shared expert path, segmented routed experts.           | Shared-only ablates against routed-only; both contribute.              |
| 9   | Auxiliary-loss-free balancing           | Router bias buffer; biased select, unbiased combine.    | Bias affects selection only; combine stays unbiased.                   |
| 10  | Assembling end-to-end                   | Config object, decoder block, training/sampling.        | Full forward $(B,T,D) \to (B,T,D)$; loss-dict keys stable.             |
| 11  | Training, diagnostics, experiments      | Ablation matrix, loss curves, expert-behaviour plots.   | Ablation produces consistent loss-curve dashboard.                     |
| 12  | Inference, performance, scaling         | Active-parameter accounting, expert parallelism map.    | Active-parameter accounting matches measured FLOPs/token.              |

The table maps each chapter to its build step and its falsifiable diagnostic. The diagnostic column matters: Section 1.4 promised that every section ships a runnable check, and the build ladder promises that every chapter ships one of these milestone diagnostics on top of the section-level ones.

Both configurations are declared today. The smoke configuration is what the example script for this section instantiates so we can read off the active fraction and the activated-parameter count; `MiniDeepSeekMoE-16x2` is declared alongside it as a forward reference.

```python
@dataclass(frozen=True)
class MiniDeepSeekMoEConfig:
    name: str
    d_model: int           # D
    hidden: int            # H
    n_layers: int
    n_heads: int
    n_routed_experts: int  # E
    top_k: int             # K
    n_shared_experts: int  # S  (>= 0)
    vocab_size: int
    context_length: int

    @property
    def active_fraction(self) -> float:     # K / E (Section 1.2)
        return self.top_k / self.n_routed_experts

SMOKE_CONFIG = MiniDeepSeekMoEConfig(
    name="MiniDeepSeekMoE-Smoke",
    d_model=64,  hidden=128,  n_layers=2, n_heads=4,
    n_routed_experts=4, top_k=2, n_shared_experts=1,
    vocab_size=2048, context_length=64,
)

MAIN_CONFIG_16X2 = MiniDeepSeekMoEConfig(
    name="MiniDeepSeekMoE-16x2",
    d_model=256, hidden=512, n_layers=6, n_heads=8,
    n_routed_experts=16, top_k=2, n_shared_experts=1,
    vocab_size=8192, context_length=256,
)

assert SMOKE_CONFIG.active_fraction      == 0.5     # K=2, E=4
assert MAIN_CONFIG_16X2.active_fraction  == 0.125   # K=2, E=16
```

The constructor enforces every constraint Section 1.4 said the interface needs: positive sizes, $K \le E$, $S \ge 0$, $D$ divisible by the number of attention heads. The example script under `examples/ch01/` prints both configurations, the active fraction $K/E$, and the chapter milestones in order; the matching tests under `tests/ch01/` pin those numbers down so a future config edit cannot silently drift.

> **Diagnostic.** Milestone checklist that marks which diagnostics appear by each chapter. Run `python examples/ch01/section_1_5_build_ladder.py` and verify the printed active fractions ($0.5$ for the smoke config; $0.125$ for `MiniDeepSeekMoE-16x2`), the activated expert-parameter counts $(K+S)\cdot 2 D H$ for both, and the twelve milestone rows in chapter order $1 \to 12$. Then `pytest tests/ch01/ -q` should add at least 20 new tests covering config invariants, parameter-scaling properties, and milestone integrity.

The first build step is a dense Transformer baseline that gives the MoE layer somewhere to live.
