# MoE Models from Scratch · C028 review

All 72 sections in Chapters 1–12 received a technical and editorial pass. This edition also revises the preface, Introduction and selected solutions. The reader scripts retain their original computations. The new companion programs reproduce the examples below from the supplied weights. Page references use the printed numbers.

## Three places to start

**Page xi · What survives a full expert?** In Figure I.4, two requests select the same experts in both cases. When both run, the routed contribution is [66, 26]/17. When expert 0 is full, expert 2 keeps its original weight of 8/17 and contributes [48, 8]/17. Renormalizing after rejection would give [6, 1]. The admission counts alone cannot distinguish those two policies. Table I.2 identifies the four decoder configurations and explains which experiments share training data and weights.

**Pages 119 and 125 · Which change increases loss?** Table 4.6 holds the Chapter 2 weights fixed and changes one routing decision at a time. The comparison scores 10,288 target occurrences in 643 overlapping validation windows. Each window has its own capacity counters. A lower mean negative log-likelihood (NLL) corresponds to a higher geometric mean of the probabilities assigned to the correct targets.

| Final feedforward branch | Mean NLL in nats per target | Rejected requests |
|---|---:|---:|
| Dense baseline | 0.301959 | No routing |
| Identical copies with a unit gate | 0.301959 | 0 |
| Selected probability retained | 0.309845 | 0 |
| Same probability, four slots per expert per window | 0.345692 | 2,011 |

The final comparison isolates the effect of capacity. All 8,277 admitted positions kept the same loss. Among the rejected positions, loss rose at 1,890 and fell at 121. To measure the cost of those rejections, sum the loss changes at the rejected positions and divide by all 10,288 targets. This gives the same increase of 0.035847 nats per target as the difference between the last two rows.

**Page 189 · Can one extra slot make the mean worse?** Moving from 14 to 15 slots per expert in the top-two experiment restores five requests for expert 1. Four target losses fall by a combined 0.03290 nats. In zero-based window 489 at position 14, loss on the character `b` rises by 0.177959 nats. Over all 10,288 targets, the mean increases by 1.410 × 10⁻⁵ nats per target. This is a counterexample for one frozen model. It gives no general ranking of capacities.

## Changes across the book

| Chapter | What a reader can now check |
|---|---|
| 1 | Translate row numbers to Python indices and include router work in the operation count. |
| 2 | Trace the effect of overlapping windows on positions and target weights. Find the leak caused by masking after softmax. |
| 3 | Bound a score perturbation that preserves top-two membership and identify dispatch errors that preserve every expert count. |
| 4 | Separate the effect of the gate from the effect of a capacity limit using frozen weights. |
| 5 | Explain how demand share can halve at constant load and how a rejected route can still affect a gate derivative. |
| 6 | Follow the grouping key through dispatch and trace every changed prediction after increasing a quota. |
| 7 | Separate the effect of a changed decision from the effect of a changed weight on a fixed route. |
| 8 | Split a projection with a bias and check why two individual ablations need not add up to the joint loss change. |
| 9 | Decompose rejected requests into pooled excess and the extra cost of keeping quotas separate. |
| 10 | Locate a causality failure in admission order and check the lower bound on rejected requests. |
| 11 | Distinguish mean per-token entropy from normalized entropy of pooled requests and compare two orders of intervention. |
| 12 | Track capacity counters through generation. Summing the busier device’s load at each step gives 60 idealized units. Taking the larger device total gives 56 and misses the cost of waiting at each step. |

## Verification

- Two builds of the 448-page manuscript and the 26-page guide agree in text, word positions, rendered pages and navigation. The Section 1.4 bookmark now lands on its heading. All 180 exercise and solution pairs link both ways. The visual index reaches all 227 schematics, 29 plots and 79 tables. The guide groups 52 diagrams into 26 worked comparisons.
- The source checks cover 364 listings, 4,347 lines of reader code, 151 numbered equations, 96 output blocks and 13 bibliography entries. The checks detected all 162 deliberate changes in the negative tests.
- The extracted companion passed 156 tool tests, 13 decoder tests and 30 Chapter 11–12 practice checks. All 70 scalar section and solution transcripts for Chapters 3–12 matched on Python 3.12.16 and 3.13.5. This transcript check covers 70 of the 96 printed output blocks.
- Reruns reproduced 65 data files byte for byte and 29 plots pixel for pixel. All 35 Chapter 11 training runs matched the saved results. Full-prefix and incremental generation agreed on 480 decisions and 13,920 logits. New timings were checked separately. The manuscript retains the previous timing sample.

**Remaining verification.** This host had neither Conda nor PyTorch installed. The package endpoints for Miniconda, conda-forge, PyPI and PyTorch returned HTTP 403. The setup script passed shell syntax checks. All 12 tensor runners stopped at the dependency check. Live creation of the `moefs` environment and the PyTorch forward, backward and comparison runs remain unverified here.

## Reproduce the new calculations

Use Python 3.12 or later from the companion root. These commands use only the standard library.

~~~bash
python tools/top1_audit.py
python tools/quota_change.py
python tools/check_examples.py
~~~

Use `--json` on either audit for unrounded values. The cumulative archive includes `C028_EDITORIAL.diff` and the evidence under `validation/C028/`. Start with `verified_build.json`, `book_check.json`, `code_verification.json`, `top1_result.json`, `quota_change.json` and `package_access.log`.
