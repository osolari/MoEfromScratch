# Chapter 3 — Experts, routers, and the first MoE layer

**This chapter covers**

- How an expert is just an FFN with an expert identity.
- How a router turns token states into expert scores.
- How a naive loop implementation clarifies dispatch before optimization.

Introduce the MoE layer as a transparent replacement for the dense FFN.

## Sections

- [3.1 Expert MLPs as named FFNs](sections/01-expert-mlps-as-named-ffns.md)
- [3.2 Router scores and tensor shapes](sections/02-router-scores-and-tensor-shapes.md)
- [3.3 Top-k selection without dispatch](sections/03-top-k-selection-without-dispatch.md)
- [3.4 Naive token-by-token dispatch](sections/04-naive-token-by-token-dispatch.md)
- [3.5 Shape and gradient checks](sections/05-shape-and-gradient-checks.md)
- [3.6 Chapter summary and handoff](sections/06-chapter-summary-and-handoff.md)
