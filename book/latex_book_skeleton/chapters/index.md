# MoE Models from Scratch

A LaTeX-first technical book that builds a Mixture-of-Experts language model — **MiniDeepSeekMoE-16x2** — from scratch in PyTorch, one runnable section at a time.

Every chapter is the same shape:

> problem opening → visual anchor → tensor / math mechanics → implementation listing → falsifiable diagnostic → bridge

Each section ships a `.tex` file (the production source), a co-located `.md` (this site), four standalone artifact wrappers (figure, table, listing, equation), and a runnable Python module + example script + pytest under `src/`, `examples/`, `tests/`.

## The build ladder

1. **From dense compute to conditional compute** — why the dense FFN is the bottleneck and what MoE actually replaces. *(complete)*
2. **A dense Transformer baseline from scratch** — embeddings, attention, dense FFN, training loop.
3. **Experts, routers, and the first MoE layer** — the naive routed FFN.
4. **Top-1 routing and Switch-style dispatch** — assignment masks, capacity, dropped tokens.
5. **Top-2 routing and weighted expert combination** — normalized gates, the routing story made vectorized.
6. **Vectorized dispatch, capacity, and routing efficiency** — flattened batches, equivalence tests against the naive layer.
7. **Router training and load-balancing losses** — auxiliary loss, z-loss, routing dashboards.
8. **Shared experts and fine-grained routed experts** — the DeepSeekMoE-style expert structure.
9. **Auxiliary-loss-free load balancing** — the router-bias mechanism: biased selection, unbiased combine.
10. **Assembling MiniDeepSeekMoE end to end** — config object, full forward pass, training and sampling scripts.
11. **Training, diagnostics, and controlled experiments** — ablation matrix, loss curves, expert behaviour.
12. **Inference, performance, and scaling beyond the toy model** — active-parameter accounting, expert parallelism.

## The invariant the whole book protects

```text
router bias affects expert selection only;
final combine weights are computed from unbiased selected scores.
```

The decoder interface stays $(B, T, D) \to (B, T, D)$ at every step of the ladder.

## Where the code lives

- Companion package: [`src/moe_from_scratch/`](https://github.com/osolari/MoEfromScratch/tree/main/src/moe_from_scratch)
- Runnable per-section diagnostics: [`examples/chXX/`](https://github.com/osolari/MoEfromScratch/tree/main/examples)
- Pytest suite: [`tests/chXX/`](https://github.com/osolari/MoEfromScratch/tree/main/tests)

Install with:

```bash
pip install -e ".[dev]"
pytest -q
```

## Reading order

Start with [Chapter 1](ch01/chapter.md). Within a chapter, follow the section list; the bridge sentence at the end of each section names the next unresolved question.
