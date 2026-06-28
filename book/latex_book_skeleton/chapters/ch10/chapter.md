# Chapter 10 — Assembling MiniDeepSeekMoE end to end

**This chapter covers**

- How configuration objects control dense, top-k, shared expert, and balancing options.
- How the decoder block returns logits, losses, and routing metrics cleanly.
- How smoke tests protect the full model from hidden routing regressions.

Integrate the final MoE layer into a complete decoder-only language model.

## Sections

- [10.1 Configuration objects and model variants](sections/01-configuration-objects-and-model-variants.md)
- [10.2 Decoder block with dense prefix and MoE layers](sections/02-decoder-block-with-dense-prefix-and-moe-layers.md)
- [10.3 Forward pass outputs and loss dictionary](sections/03-forward-pass-outputs-and-loss-dictionary.md)
- [10.4 Training and sampling scripts](sections/04-training-and-sampling-scripts.md)
- [10.5 Full-model smoke tests](sections/05-full-model-smoke-tests.md)
- [10.6 Chapter summary and handoff](sections/06-chapter-summary-and-handoff.md)
