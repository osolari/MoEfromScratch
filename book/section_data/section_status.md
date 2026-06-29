# Section status

Per-section progress for *MoE Models from Scratch*. Update this file at the end of every section task with: `.tex` ✓ / `.md` ✓ / code ✓ / tests N/M / validator ✓ / commit short-sha (YYYY-MM-DD).

**Legend:** `[ ]` planned · `[~]` in progress · `[x]` drafted and validated · `[R]` integrated/reviewed

## Chapter 1 — From dense compute to conditional compute
- [x] 1.1 The dense FFN bottleneck — tex ✓ · md ✓ · code ✓ · tests 11/11 · validator ✓ · commit `55150d4` (2026-06-27)
- [x] 1.2 Conditional compute as the central idea — tex ✓ · md ✓ · code ✓ · tests 14/14 (ch01 25/25) · validator ✓ · commit `f9f3955` (2026-06-27)
- [x] 1.3 A tiny routing story — tex ✓ · md ✓ · code ✓ · tests 10/10 (ch01 35/35) · validator ✓ · commit `265e448` (2026-06-27)
- [x] 1.4 What from scratch means for this book — tex ✓ · md ✓ · code ✓ · tests 21/21 (ch01 56/56) · validator ✓ · commit `8c8c95f` (2026-06-28)
- [x] 1.5 The MiniDeepSeekMoE build ladder — tex ✓ · md ✓ · code ✓ · tests 22/22 (ch01 78/78) · validator ✓ · commit `7043398` (2026-06-28)
- [x] 1.6 Chapter summary and handoff — tex ✓ · md ✓ · code ✓ · tests 11/11 (ch01 89/89) · validator ✓ · commit `b620ab0` (2026-06-28)

## Chapter 2 — A dense Transformer baseline from scratch
- [x] 2.1 Dataset and token batches — tex ✓ · md ✓ · code ✓ · tests 11/11 (ch02 11/11) · validator ✓ · commit `b325945` (2026-06-28)
- [x] 2.2 Token and position embeddings — tex ✓ · md ✓ · code ✓ · tests 12/12 (ch02 23/23) · validator ✓ · commit `2a7a728` (2026-06-28)
- [x] 2.3 Causal self-attention as the context path — tex ✓ · md ✓ · code ✓ · tests 18/18 (ch02 41/41) · validator ✓ · commit `d4c44e7` (2026-06-29)
- [x] 2.4 Dense feed-forward block as the replacement target — tex ✓ · md ✓ · code ✓ · tests 12/12 (ch02 53/53) · validator ✓ · commit `554e206` (2026-06-29)
- [x] 2.5 Training loop and sampling baseline — tex ✓ · md ✓ · code ✓ · tests 19/19 (ch02 72/72) · validator ✓ · commit `20486ec` (2026-06-29)
- [x] 2.6 Baseline diagnostics and comparison slots — tex ✓ · md ✓ · code ✓ · tests 14/14 (ch02 86/86) · validator ✓ · commit `7eeb2f4` (2026-06-29)

## Chapter 3 — Experts, routers, and the first MoE layer
- [x] 3.1 Expert MLPs as named FFNs — tex ✓ · md ✓ · code ✓ · tests 17/17 (ch03 17/17) · validator ✓ · commit `b7221db` (2026-06-29)
- [ ] 3.2 Router scores and tensor shapes
- [ ] 3.3 Top-k selection without dispatch
- [ ] 3.4 Naive token-by-token dispatch
- [ ] 3.5 Shape and gradient checks
- [ ] 3.6 Chapter summary and handoff

## Chapter 4 — Top-1 routing and Switch-style dispatch
- [ ] 4.1 Why top-1 routing is the simplest sparse case
- [ ] 4.2 Assignment masks and expert buckets
- [ ] 4.3 Dispatching tokens to selected experts
- [ ] 4.4 Capacity and dropped tokens
- [ ] 4.5 Load histograms and failure modes
- [ ] 4.6 Chapter summary and handoff

## Chapter 5 — Top-2 routing and weighted expert combination
- [ ] 5.1 Why top-2 changes the routing story
- [ ] 5.2 Normalizing selected router scores
- [ ] 5.3 Dispatch for two expert paths per token
- [ ] 5.4 Comparing top-1 and top-2 diagnostics
- [ ] 5.5 Numerical stability in top-k gates
- [ ] 5.6 Chapter summary and handoff

## Chapter 6 — Vectorized dispatch, capacity, and routing efficiency
- [ ] 6.1 Flattened tokens as the dispatch unit
- [ ] 6.2 Expert batch construction
- [ ] 6.3 Capacity factors and overflow policy
- [ ] 6.4 Unpacking and weighted combine
- [ ] 6.5 Equivalence tests against the naive layer
- [ ] 6.6 Chapter summary and handoff

## Chapter 7 — Router training and load-balancing losses
- [ ] 7.1 Expert imbalance as a training problem
- [ ] 7.2 Auxiliary load-balancing loss
- [ ] 7.3 Integrating auxiliary loss into training
- [ ] 7.4 Router score scale and z-loss
- [ ] 7.5 Routing dashboards and training logs
- [ ] 7.6 Chapter summary and handoff

## Chapter 8 — Shared experts and fine-grained routed experts
- [ ] 8.1 The role of shared experts
- [ ] 8.2 Fine-grained routed expert segmentation
- [ ] 8.3 The MiniDeepSeekMoE layer contract
- [ ] 8.4 Combining shared and routed outputs
- [ ] 8.5 Specialization diagnostics
- [ ] 8.6 Chapter summary and handoff

## Chapter 9 — Auxiliary-loss-free load balancing
- [ ] 9.1 The limitation of auxiliary balancing
- [ ] 9.2 Router bias as non-trainable state
- [ ] 9.3 Biased selection and unbiased combine
- [ ] 9.4 Dynamic bias update from expert load
- [ ] 9.5 Comparing balancing methods
- [ ] 9.6 Chapter summary and handoff

## Chapter 10 — Assembling MiniDeepSeekMoE end to end
- [ ] 10.1 Configuration objects and model variants
- [ ] 10.2 Decoder block with dense prefix and MoE layers
- [ ] 10.3 Forward pass outputs and loss dictionary
- [ ] 10.4 Training and sampling scripts
- [ ] 10.5 Full-model smoke tests
- [ ] 10.6 Chapter summary and handoff

## Chapter 11 — Training, diagnostics, and controlled experiments
- [ ] 11.1 Experiment design for a from-scratch book
- [ ] 11.2 Dataset preparation and reproducibility
- [ ] 11.3 Loss curves and routing dashboards
- [ ] 11.4 Ablation matrix: dense, top-1, top-2, shared, and bias-balanced
- [ ] 11.5 Interpreting expert behavior carefully
- [ ] 11.6 Chapter summary and handoff

## Chapter 12 — Inference, performance, and scaling beyond the toy model
- [ ] 12.1 Autoregressive inference with sparse FFNs
- [ ] 12.2 Batching routed tokens at inference
- [ ] 12.3 Compute, memory, and active-parameter accounting
- [ ] 12.4 Expert parallelism and all-to-all communication
- [ ] 12.5 Mapping the book model to production MoE families
- [ ] 12.6 Book summary and next steps

## Totals

| Drafted | Reviewed | Remaining | Total |
|--------:|---------:|----------:|------:|
| 13      | 0        | 59        | 72    |
