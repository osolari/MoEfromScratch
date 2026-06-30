---
hide:
  - navigation
  - toc
---

<div class="book-cover" markdown>

# MoE Models from Scratch

### A LaTeX-first technical book that builds **MiniDeepSeekMoE-16x2** in PyTorch, one runnable section at a time.

<figure class="book-cover-illustration">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 320" role="img" aria-labelledby="cover-title cover-desc">
<title id="cover-title">MoE Models from Scratch — cover illustration</title>
<desc id="cover-desc">Four tokens flow into a router which selects two of four experts.</desc>
<defs>
<marker id="arrow-blue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#141464"/></marker>
<marker id="arrow-muted" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#A0A0B0"/></marker>
<marker id="arrow-active" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#5cb83a"/></marker>
</defs>
<rect x="0" y="0" width="900" height="320" rx="14" fill="#fbfbfe"/>
<g transform="translate(50,40)">
<text x="0" y="0" font-family="Inter, system-ui, sans-serif" font-size="13" font-weight="600" fill="#141464">N tokens</text>
<circle cx="20" cy="40"  r="14" fill="#C060E0" stroke="#7a3aa0" stroke-width="1.5"/>
<circle cx="20" cy="90"  r="14" fill="#C060E0" stroke="#7a3aa0" stroke-width="1.5"/>
<circle cx="20" cy="140" r="14" fill="#C060E0" stroke="#7a3aa0" stroke-width="1.5"/>
<circle cx="20" cy="190" r="14" fill="#C060E0" stroke="#7a3aa0" stroke-width="1.5"/>
<text x="50" y="44"  font-family="Inter, system-ui, sans-serif" font-size="12" fill="#5a5a6a">t₀</text>
<text x="50" y="94"  font-family="Inter, system-ui, sans-serif" font-size="12" fill="#5a5a6a">t₁</text>
<text x="50" y="144" font-family="Inter, system-ui, sans-serif" font-size="12" fill="#5a5a6a">t₂</text>
<text x="50" y="194" font-family="Inter, system-ui, sans-serif" font-size="12" fill="#5a5a6a">t₃</text>
<text x="0" y="240" font-family="Inter, system-ui, sans-serif" font-size="11" fill="#7a7a8a" font-style="italic">shape (B, T, D)</text>
</g>
<g transform="translate(280,80)">
<rect x="0" y="0" width="200" height="120" rx="10" fill="#00A7C1" fill-opacity="0.16" stroke="#007a92" stroke-width="2"/>
<text x="100" y="42" text-anchor="middle" font-family="Inter, system-ui, sans-serif" font-size="20" font-weight="700" fill="#005266">Router</text>
<text x="100" y="70" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="14" fill="#005266">s ∈ ℝᴺˣᴱ</text>
<text x="100" y="92" text-anchor="middle" font-family="Inter, system-ui, sans-serif" font-size="12" fill="#005266" font-style="italic">scores → top-K</text>
<text x="100" y="108" text-anchor="middle" font-family="Inter, system-ui, sans-serif" font-size="11" fill="#005266">+ softmax over selected</text>
</g>
<g transform="translate(600,40)">
<text x="0" y="0" font-family="Inter, system-ui, sans-serif" font-size="13" font-weight="600" fill="#141464">E experts</text>
<rect x="0" y="20" width="200" height="36" rx="6" fill="#9050FF" fill-opacity="0.10" stroke="#9050FF" stroke-width="1.5"/>
<text x="14" y="44" font-family="Inter, system-ui, sans-serif" font-size="13" fill="#5a3a8a">Expert 0</text>
<text x="186" y="44" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="11" fill="#7a7a8a">W₁⁽⁰⁾, W₂⁽⁰⁾</text>
<rect x="0" y="65" width="200" height="36" rx="6" fill="#70D050" fill-opacity="0.28" stroke="#5cb83a" stroke-width="2"/>
<text x="14" y="89" font-family="Inter, system-ui, sans-serif" font-size="13" font-weight="600" fill="#2a6b1a">Expert 1</text>
<text x="186" y="89" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="11" fill="#2a6b1a">W₁⁽¹⁾, W₂⁽¹⁾</text>
<rect x="0" y="110" width="200" height="36" rx="6" fill="#70D050" fill-opacity="0.28" stroke="#5cb83a" stroke-width="2"/>
<text x="14" y="134" font-family="Inter, system-ui, sans-serif" font-size="13" font-weight="600" fill="#2a6b1a">Expert 2</text>
<text x="186" y="134" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="11" fill="#2a6b1a">W₁⁽²⁾, W₂⁽²⁾</text>
<rect x="0" y="155" width="200" height="36" rx="6" fill="#9050FF" fill-opacity="0.10" stroke="#9050FF" stroke-width="1.5"/>
<text x="14" y="179" font-family="Inter, system-ui, sans-serif" font-size="13" fill="#5a3a8a">Expert 3</text>
<text x="186" y="179" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="11" fill="#7a7a8a">W₁⁽³⁾, W₂⁽³⁾</text>
<text x="0" y="220" font-family="Inter, system-ui, sans-serif" font-size="11" fill="#7a7a8a" font-style="italic">top-K = 2 active per token</text>
</g>
<g stroke="#141464" stroke-width="1.5" fill="none" marker-end="url(#arrow-blue)">
<line x1="84" y1="80"  x2="278" y2="120"/>
<line x1="84" y1="130" x2="278" y2="140"/>
<line x1="84" y1="180" x2="278" y2="160"/>
<line x1="84" y1="230" x2="278" y2="180"/>
</g>
<g stroke="#A0A0B0" stroke-width="1.2" fill="none" stroke-dasharray="3,3" marker-end="url(#arrow-muted)">
<line x1="482" y1="130" x2="598" y2="78"/>
<line x1="482" y1="170" x2="598" y2="213"/>
</g>
<g stroke="#5cb83a" stroke-width="2.2" fill="none" marker-end="url(#arrow-active)">
<line x1="482" y1="140" x2="598" y2="123"/>
<line x1="482" y1="160" x2="598" y2="168"/>
</g>
<g transform="translate(450,290)">
<text x="0" y="0" text-anchor="middle" font-family="Inter, system-ui, sans-serif" font-size="13" fill="#141464"><tspan font-weight="700">router bias</tspan><tspan dx="6">affects expert selection only;</tspan><tspan dx="6" font-weight="700">final combine weights</tspan><tspan dx="6">use unbiased selected scores.</tspan></text>
</g>
</svg>
</figure>

<div class="book-authors">
<div class="book-author-card">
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
