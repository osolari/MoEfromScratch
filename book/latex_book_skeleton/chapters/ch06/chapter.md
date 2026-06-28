# Chapter 6 — Vectorized dispatch, capacity, and routing efficiency

**This chapter covers**

- How flattened tokens and expert batches make MoE dispatch vectorizable.
- How capacity limits create predictable tensor sizes and overflow behavior.
- How to test equivalence between naive and vectorized implementations.

Move from readable loops to scalable tensor operations without changing the MoE math.

## Sections

- [6.1 Flattened tokens as the dispatch unit](sections/01-flattened-tokens-as-the-dispatch-unit.md)
- [6.2 Expert batch construction](sections/02-expert-batch-construction.md)
- [6.3 Capacity factors and overflow policy](sections/03-capacity-factors-and-overflow-policy.md)
- [6.4 Unpacking and weighted combine](sections/04-unpacking-and-weighted-combine.md)
- [6.5 Equivalence tests against the naive layer](sections/05-equivalence-tests-against-the-naive-layer.md)
- [6.6 Chapter summary and handoff](sections/06-chapter-summary-and-handoff.md)
