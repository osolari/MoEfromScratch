# C032 · What the fixed decoder comparisons establish

The strongest additions for readers are the real unit of overlap in Chapter 2, the sign change when adding the fourth objective in Chapter 7 and the zero association after grouping identical functions in Chapter 8. The Chapter 4 position curves and Chapter 9 histories explain two cases where a rejection count alone would mislead.

[Declared protocol](protocol.md) · [Source, environment and replay manifest](data/manifest.json)

## Chapter 2 · How much supervision recurs?

A 17-character match requires all 16 inputs plus the last target. An earlier prediction only uses its own visible prefix. At visible lengths 1 through 12 **every** held-out prefix paired with its next character occurs in the training pool. The documents themselves are disjoint.

| Training source | Whole matches / 643 | Matched pairs / 10,288 | Matched NLL | Unmatched NLL |
|---|---:|---:|---:|---:|
| All 2,301 windows | 411 | 9,883 | 0.279562 | 0.848519 |
| 3,200 replayed draws | 388 | 9,732 | 0.278288 | 0.716296 |

The last two columns group individual prefix-target pairs. The 151 pairs available in the pool but absent from the draws average 0.361656 nats. The draws replay the seed-22 sampler with replacement. The original training log did not store the batch indices. The 643 validation occurrences represent 465 distinct strings, of which 239 occur in the pool.

| Visible characters | 1–10, each | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pool matches / 643 | 643 | 643 | 643 | 638 | 604 | 514 | 411 |
| Draw matches / 643 | 643 | 631 | 620 | 608 | 569 | 486 | 388 |

Weighting each group's NLL by its target count recovers **0.301959304** at the frozen weights, within 6.1 × 10⁻⁹ of the original single-precision score. Scoring each noninitial document character once with its longest available history up to 16 inputs gives **0.270103067** over 2,323 targets. That changes history, position and weighting together. The groups also differ in content and prefix length, so their difference cannot identify the causal effect of prior exposure.

| Split seed | Held-out windows | Prefix-target count | Pool matches | Draw matches |
|---:|---:|---:|---:|---:|
| 17 | 643 | 10,288 | 9,883 | 9,732 |
| 29 | 636 | 10,176 | 9,698 | 9,600 |
| 43 | 649 | 10,384 | 9,993 | 9,902 |
| 61 | 644 | 10,304 | 9,905 | 9,774 |
| 83 | 639 | 10,224 | 9,814 | 9,678 |

Pool exposure ranges from 95.30% to 96.23% on this grammar. Only seed 17 uses the frozen decoder for scoring. Each other split is a counting exercise. [Exposure plot](data/ch02/ch02-prefix-exposure.pdf) · [All strata](data/ch02/summary.json)

## Chapter 4 · Frequency and cost of a refusal

| Gate | Unlimited NLL | Quota four NLL | Cap penalty |
|---|---:|---:|---:|
| Unit | 0.301959304 | 0.340450615 | +0.038491311 |
| Retained | 0.309845281 | 0.345692059 | +0.035846778 |

With unchanged requests and the same 2,011 refusals in the two capped runs, retained minus unit cap penalty is **−0.002644533** nats per target. Scaling the final dense branch independently reproduces all five sets of logits including the baseline within 8.0 × 10⁻¹⁵. Each window resets its four queues. With retained gates, 1,890 target losses rise and 121 fall. Admitted rows remain unchanged within tolerance.

At positions 13 and 15, 381 and 367 of the 643 requests fail, yet the paired mean increases are 0.151921 and 0.033760 nats across all 643 targets at those positions. Under independent uniform routing the probability of rejection at position t is the chance of at least four earlier arrivals for the chosen ID, a binomial tail with t trials and success probability ¼. It averages 16.89% against the observed 19.55%. The reference omits the correlations of grammar and hidden states. [Position plot](data/ch04/ch04-overflow-by-position.pdf) · [All positions](data/ch04/positions.csv)

## Chapter 7 · The other penalty changes the answer

| Balance weight | Partition weight | State 20 validation NLL | Rejected / 256 |
|---:|---:|---:|---:|
| 0 | 0 | 0.290229214 | 38 |
| 0 | .01 | 0.291588367 | 37 |
| .1 | 0 | 0.291602642 | 37 |
| .1 | .01 | 0.290938788 | 36 |

Adding the partition penalty raises NLL by **0.001359154** without balancing and lowers it by **0.000663854** with balancing. Each comparison removes one rejection. The interaction is −0.002023008 nats. Conversely, adding balance changes NLL by +0.001373428 with no partition penalty and −0.000649579 with it. The task-only arm has the lowest NLL here.

The packed and scalar implementations agree on every ordered ID and admission over all 168 records. The maximum absolute metric discrepancy is 2.23 × 10⁻¹⁵ or less. Each state reuses eight windows per split, with no identical complete strings between panels. Seven of eight validation strings occur in the original dense training pool. This experiment cannot rank penalties on new data. [Factorial plot](data/ch07/ch07-objectives.pdf) · [Contrasts](data/ch07/summary.json)

## Chapter 8 · ID usage, function usage and gate mass

The construction places copies of function A at IDs 0 and 1 and copies of B at 2 and 3. All 10,288 validation positions select exactly one of each and serve both. On the original panel, category-weighted total variation is **0.171021 by ID, 0.244507 by unordered pair and zero by function**. On all windows the corresponding values are 0.159533, 0.261061 and zero.

| Panel category | A requests | B requests | Mean gate on A |
|---|---:|---:|---:|
| Space | 27 | 27 | 0.478273 |
| Vowel | 39 | 39 | 0.493260 |
| Other | 62 | 62 | 0.500067 |

The fixed coordinate router produces an ID association even when every category requests the same two functions. The gate mass still varies. These experts were copied from fixed channel groups, so this panel offers no evidence of learned semantic specialization.

| Validation subset | Targets | Ordinary NLL | Exchanged NLL | Paired difference |
|---|---:|---:|---:|---:|
| Eight selected windows | 128 | 0.282502388 | 0.280396319 | +0.002106069 |
| All 643 windows | 10,288 | 0.302419761 | 0.301794987 | +0.000624774 |
| 411 full matches | 6,576 | 0.262876307 | 0.262376934 | +0.000499373 |
| 232 misses | 3,712 | 0.372473033 | 0.371626106 | +0.000846927 |

Exchange preserves the shared contribution, ordered IDs, original gates and masks. Equal weighting and the midpoint reconstruct the dense branch within 8.89 × 10⁻¹⁵. The effect shrinks on the larger panel. At panel row 6, raw validation window 66, position 12, the prefix `eli finds a g` predicts `r`. Its probability rises from 0.188707 to 0.239572 under exchange. Removing this entire window reverses the panel gap to −0.000604050. Every single-target deletion retains a positive gap of at least 0.000243471. [Incidence and exchange plot](data/ch08/ch08-functions.pdf) · [Full sensitivity](data/ch08/summary.json) · [17-point sweep](data/ch08/interpolation.csv)

## Chapter 9 · Two adjacent states reverse the ranking

| Feedback rate | Drops at 19 | Drops at 20 | Mean drops, 15–20 | Range, 15–20 | NLL at 20 |
|---:|---:|---:|---:|---:|---:|
| 0 | 38 | 38 | 38.00 | 38–38 | 0.281171 |
| .001 | 36 | 36 | 36.00 | 36–36 | 0.282357 |
| .005 | 22 | 21 | 22.17 | 20–25 | 0.283854 |
| .01 | 20 | 22 | 21.33 | 20–23 | 0.283730 |
| .02 | 20 | 22 | 21.17 | 20–23 | 0.284241 |
| .05 | 26 | 22 | 24.17 | 22–26 | 0.283758 |

Every count is out of **256 requests** and every validation NLL averages **128 targets**. Comparing .005 minus .01 gives +2 drops at state 19 and −1 at 20. Their NLL differences remain positive at +0.000446 and +0.000125. Across states 15–20 the mean difference is +0.833 drops and +0.000179 nats. These six correlated states diagnose sensitivity to the stopping point. They are not independent trials.

Resetting offsets at the .01 endpoint changes 22 selected sets, raises rejections from 22 to 38 and lowers NLL by 0.002621 at fixed router weights. The separately trained zero-rate endpoint reaches 0.281171, versus 0.281109 after the offset reset. All 294 scalar and packed records, including the auxiliary-only comparator, have identical ordered decisions. Metric errors stay below 2.23 × 10⁻¹⁶. [History plot](data/ch09/ch09-feedback-history.pdf) · [Rates and ablations](data/ch09/summary.json)

## Reproduction

From the repository root in the moefs environment, use a fresh output path.

```bash
python -B book/saim/tools/c032_early.py build/c032/early/reproduction
```

Each chapter runs in its own process, then repeats in another. The manifest records the seeded draws of split 43, the dense baseline, balance alone, the eight-window panel and the auxiliary-only comparator. The replay checks every cell, including that draw. All plots and raw results are under `first/` and `replay/`. The compact copy [here](data/manifest.json) retains the first set and verification hashes only. All CSVs use zero-based indices. Compressed files are ordinary gzip CSVs with unrounded floats.

- Chapter 2 stores one ID row and 16 losses per held-out window. Each length column records the longest matching visible prefix plus target. A match at a longer length implies a match at each shorter length. The sampler file records training-window indices per seed, update and batch slot.
- Chapters 4 and 8 use the same held-out order. Join their per-target CSVs to Chapter 2 on window number. Chapter 8 stores the gate of the first ID, with the other gate its complement to rounding.
- Chapters 7 and 9 save input panels, both sets of trajectories, initial and final routers, and one byte per target encoded as hexadecimal in window and position order. A byte equals 16 × first ID + 4 × second ID + 2 × first admission + second admission. Admissions use zero or one. The two weights in each settings pair are balance and partition for Chapter 7, balance and feedback for Chapter 9.

Sensitivity across overlapping splits, deletion of windows and variation across consecutive states each answer a different question. None estimates uncertainty for independent corpora or new trained models.
