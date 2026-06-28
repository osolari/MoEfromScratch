# Chapter 2 — A dense Transformer baseline from scratch

**This chapter covers**

- The tensor path through embeddings, causal attention, dense FFN, residuals, and logits.
- A compact PyTorch baseline that trains and samples on a small dataset.
- The baseline diagnostics needed to compare dense and sparse variants later.

Build a minimal decoder-only language model before replacing the FFN with MoE.

## Sections

- [2.1 Dataset and token batches](sections/01-dataset-and-token-batches.md)
- [2.2 Token and position embeddings](sections/02-token-and-position-embeddings.md)
- [2.3 Causal self-attention as the context path](sections/03-causal-self-attention-as-the-context-path.md)
- [2.4 Dense feed-forward block as the replacement target](sections/04-dense-feed-forward-block-as-the-replacement-target.md)
- [2.5 Training loop and sampling baseline](sections/05-training-loop-and-sampling-baseline.md)
- [2.6 Baseline diagnostics and comparison slots](sections/06-baseline-diagnostics-and-comparison-slots.md)
