---
hide:
  - navigation
  - toc
---

<div class="book-cover" markdown>

# MoE Models from Scratch

### A LaTeX-first technical book that builds **MiniDeepSeekMoE-16x2** in PyTorch, one runnable section at a time.

<figure class="book-cover-illustration" markdown>
  ![Tokens flow into a router which selects two of four experts per token](assets/cover.svg)
</figure>

<div class="book-authors" markdown>
  <div class="book-author-card" markdown>
    <div class="book-author-avatar">OS</div>
    <div class="book-author-meta">
      <div class="book-author-name">Omid Solari</div>
      <div class="book-author-role">Maintainer</div>
      <a class="book-author-link" href="https://github.com/osolari" target="_blank" rel="noopener">github.com/osolari</a>
    </div>
  </div>
</div>

</div>

<div class="book-cover-sub" markdown>

Every section is a self-contained build step:

> **problem opening** → **visual anchor** → **tensor / math mechanics** → **implementation listing** → **falsifiable diagnostic** → **bridge**

Each ships a `.tex` (production), a `.md` (this site), four standalone artifact wrappers (figure, table, listing, equation), and a runnable Python module + example script + pytest suite. The invariant the whole book protects:

```text
router bias affects expert selection only;
final combine weights are computed from unbiased selected scores.
```

The decoder interface stays $(B, T, D) \to (B, T, D)$ at every step.

</div>

## Table of contents

<div class="grid cards" markdown>

-   __Chapter 1__ — From dense compute to conditional compute

    Why the dense FFN is the bottleneck; what MoE actually replaces. **Complete.**

    [:octicons-arrow-right-24: Read chapter 1](ch01/chapter.md)

    - [1.1 The dense FFN bottleneck](ch01/sections/01-the-dense-ffn-bottleneck.md)
    - [1.2 Conditional compute as the central idea](ch01/sections/02-conditional-compute-as-the-central-idea.md)
    - [1.3 A tiny routing story](ch01/sections/03-a-tiny-routing-story.md)
    - [1.4 What from scratch means for this book](ch01/sections/04-what-from-scratch-means-for-this-book.md)
    - [1.5 The MiniDeepSeekMoE build ladder](ch01/sections/05-the-minideepseekmoe-build-ladder.md)
    - [1.6 Chapter summary and handoff](ch01/sections/06-chapter-summary-and-handoff.md)

-   __Chapter 2__ — A dense Transformer baseline from scratch

    Embed, attention, dense FFN, training loop, comparison-table schema. **Complete.**

    [:octicons-arrow-right-24: Read chapter 2](ch02/chapter.md)

    - [2.1 Dataset and token batches](ch02/sections/01-dataset-and-token-batches.md)
    - [2.2 Token and position embeddings](ch02/sections/02-token-and-position-embeddings.md)
    - [2.3 Causal self-attention as the context path](ch02/sections/03-causal-self-attention-as-the-context-path.md)
    - [2.4 Dense FFN as the replacement target](ch02/sections/04-dense-feed-forward-block-as-the-replacement-target.md)
    - [2.5 Training loop and sampling baseline](ch02/sections/05-training-loop-and-sampling-baseline.md)
    - [2.6 Baseline diagnostics and comparison slots](ch02/sections/06-baseline-diagnostics-and-comparison-slots.md)

-   __Chapter 3__ — Experts, routers, and the first MoE layer

    Expert MLPs, router scores, naive dispatch. **In progress.**

    [:octicons-arrow-right-24: Read chapter 3](ch03/chapter.md)

    - [3.1 Expert MLPs as named FFNs](ch03/sections/01-expert-mlps-as-named-ffns.md)
    - 3.2 Router scores and tensor shapes _(planned)_
    - 3.3 Top-k selection without dispatch _(planned)_
    - 3.4 Naive token-by-token dispatch _(planned)_
    - 3.5 Shape and gradient checks _(planned)_
    - 3.6 Chapter summary and handoff _(planned)_

-   __Chapter 4__ — Top-1 routing and Switch-style dispatch

    Assignment masks, capacity, dropped tokens, load histograms.

    [:octicons-arrow-right-24: Read chapter 4](ch04/chapter.md)

-   __Chapter 5__ — Top-2 routing and weighted expert combination

    Two-expert paths, normalized gates, comparing top-1 and top-2.

    [:octicons-arrow-right-24: Read chapter 5](ch05/chapter.md)

-   __Chapter 6__ — Vectorized dispatch, capacity, and routing efficiency

    Flattened tokens, expert batches, equivalence tests against the naive layer.

    [:octicons-arrow-right-24: Read chapter 6](ch06/chapter.md)

-   __Chapter 7__ — Router training and load-balancing losses

    Auxiliary load loss, z-loss, routing dashboards.

    [:octicons-arrow-right-24: Read chapter 7](ch07/chapter.md)

-   __Chapter 8__ — Shared experts and fine-grained routed experts

    The DeepSeekMoE-style structure. Shared always-on path; segmented routed experts.

    [:octicons-arrow-right-24: Read chapter 8](ch08/chapter.md)

-   __Chapter 9__ — Auxiliary-loss-free load balancing

    The router-bias mechanism: biased selection, unbiased combine.

    [:octicons-arrow-right-24: Read chapter 9](ch09/chapter.md)

-   __Chapter 10__ — Assembling MiniDeepSeekMoE end-to-end

    Config object, full forward pass, training and sampling scripts.

    [:octicons-arrow-right-24: Read chapter 10](ch10/chapter.md)

-   __Chapter 11__ — Training, diagnostics, and controlled experiments

    Ablation matrix, loss curves, expert behaviour.

    [:octicons-arrow-right-24: Read chapter 11](ch11/chapter.md)

-   __Chapter 12__ — Inference, performance, and scaling beyond the toy model

    Active-parameter accounting, expert parallelism, all-to-all communication.

    [:octicons-arrow-right-24: Read chapter 12](ch12/chapter.md)

</div>

## Where the code lives

- Companion package: [`src/moe_from_scratch/`](https://github.com/osolari/MoEfromScratch/tree/main/src/moe_from_scratch)
- Per-section runnable diagnostics: [`examples/chXX/`](https://github.com/osolari/MoEfromScratch/tree/main/examples)
- Pytest suite: [`tests/chXX/`](https://github.com/osolari/MoEfromScratch/tree/main/tests)

```bash
pip install -e ".[dev]"   # one-time
pytest -q                  # all chapters
```

[Begin with Chapter 1 →](ch01/chapter.md){ .md-button .md-button--primary }
