# Chapter 12 — Inference, performance, and scaling beyond the toy model

**This chapter covers**

- How MoE affects inference flow, batching, and active-parameter accounting.
- Why expert parallelism and all-to-all communication appear at larger scale.
- How to map MiniDeepSeekMoE concepts to production-scale MoE models responsibly.

Connect the from-scratch implementation to systems concerns without turning the book into a distributed-systems text.

## Sections

- [12.1 Autoregressive inference with sparse FFNs](sections/01-autoregressive-inference-with-sparse-ffns.md)
- [12.2 Batching routed tokens at inference](sections/02-batching-routed-tokens-at-inference.md)
- [12.3 Compute, memory, and active-parameter accounting](sections/03-compute-memory-and-active-parameter-accounting.md)
- [12.4 Expert parallelism and all-to-all communication](sections/04-expert-parallelism-and-all-to-all-communication.md)
- [12.5 Mapping the book model to production MoE families](sections/05-mapping-the-book-model-to-production-moe-families.md)
- [12.6 Book summary and next steps](sections/06-book-summary-and-next-steps.md)
