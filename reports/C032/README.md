# C032 · What the experiments establish

[Seven-page review](C032_experiment_review.pdf) · [Validation record](C032_VALIDATION_RESULTS.json) · [Page and link checks](checks/proof.json) · [Offline Overleaf file preview](checks/offline_preview.txt)

**Feedback reduced rejected requests in all twelve seed averages. The evidence for lower prediction loss is inconclusive.** In a separate test, swapping the functions assigned to experts increased loss even when routing was held fixed. These findings concern this decoder, grammar and training budget.

C032 is a local review of the [master plan](../C030/C030_10_MASTER_IMPROVEMENT_PLAN.md) based on C031 revision `4e8b4914854a04e77f895587822da2c32d46ab36`. The book uses one new figure, Figure 11.22, and selected examples from the controls. The companion retains the full distributions, interventions, negative results and timing samples. The 16×2 preset remains an accounting example.

## Where to read

Page numbers in this table count from the first page of the PDF, including front matter.

| PDF pages | Question | Evidence |
|---|---|---|
| 85, 153 | How much supervision recurs, and what does a refusal cost? | [Exposure and position curves](early/README.md) |
| 250, 253, 277, 287, 314 | Can changing one control reverse the interpretation? | [Objective, function and feedback comparisons](early/README.md#chapter-7--the-other-penalty-changes-the-answer) |
| 389–391 | Does better admission imply better prediction? | [Paired results](A/paired.csv) and [Figure 11.22](A/rotations.pdf) |
| 397, 412, 420 | Which positions and bytes does a call require? | [Greedy text](inference/completions.csv) and [counts](inference/traffic.csv) |

The local book and companion are `build/review/MoE_Chapters_01_12_C032_SAIM_local.pdf` and `build/review/MoE_Schematics_C032_local.pdf`. The review archive `build/review/C032_local_review.zip` also contains the source changes against C031, reports, checksums and local training checkpoints. No publication is part of this review.

## Fixed decoder controls

Of 643 complete validation windows in Chapter 2, 411 occur in the training pool. At the level of the actual predictions, 9,883 of 10,288 visible prefixes paired with their next characters recur. Reconstructing the sampler gives 9,732 such matches. The original run did not log batch indices. The frozen evaluation is unchanged.

Chapter 4 holds the 2,011 rejections fixed and measures how the surviving branch affects the loss. Chapter 7 shows that adding the partition penalty raises loss without balance and lowers it with balance. In Chapter 8, grouping identical functions removes the apparent association between expert ID and input category. Chapter 9 shows a ranking reversal at adjacent updates. The [early chapter report](early/README.md) records denominators, sensitivity analyses, all five protocols and their independent process replays.

## A · Rotate the held-out sentences

The [protocol](A/protocol.md) fixes four rotations, twelve paired seeds, five arms and update 48. Each triple is held out once. The fits use 552,960 training targets. The 20 overlapping archived states supply a cross-check. Varying the quota after training gives 816 final scores across the 240 checkpoints.

| Quota six | Mean NLL in nats per target | Rejected requests |
|---|---:|---:|
| Dense | 1.274837 | No requests |
| Shared | 1.291976 | 21.67% |
| Auxiliary | 1.293417 | 16.85% |
| Feedback (Bias) | 1.290078 | 12.15% |
| Both | 1.294848 | 12.59% |

Bias minus Shared averaged **−0.001898 nats** with a sample SD of 0.012896 and a 95% seed bootstrap interval of **[−0.008011, +0.005793]**. Eight seed averages favored Bias and four favored Shared. Rejection fell by **9.52 percentage points** with an interval of [−11.33, −7.68] points. The calculation first averages folds within each seed and then resamples twelve means 10,000 times. Training sets overlap. These intervals describe initialization variation conditional on the four folds.

With position and the last two characters, a smoothed [count model](A/counts.csv) achieves 0.251497 nats per target on this grammar. For the initial of the noun, Bias assigns the four legal initials a mean total mass of 0.37282. The mean costs of reaching that set and choosing the correct member given the set are 1.01254 and 1.45033 nats. Uniform choice within the set costs 1.38629. These scores limit what low whole-sentence loss can establish about held-out combinations.

[Arm means](A/levels.csv) · [Individual seeds](A/seed_effects.csv) · [3,840 noun observations](A/nouns.csv) · [Distributions](A/nouns.pdf) · [Full records](A/observations.jsonl.gz) · [Split definitions](A/splits.json) · [Manifest](A/manifest.json)

## B · Retrieve a distant cue

All 15 visible-cue fits reached 100% validation accuracy by update 32. At the final checkpoint they scored 100% on the disjoint test fillers and 0% after rotation with targets fixed. The five masked fits stayed at 25%. This is an integration check. Accuracy reached its ceiling too early to rank the architectures. See the [curves, test losses and controls](B/README.md), [protocol](B/PROTOCOL.md) and [raw records](B/raw.json.gz).

## C · Change expert functions after routing

For 96 Shared and Bias checkpoints, two quotas and six pairs, the [protocol](C/protocol.md) keeps ordered requests, gates, admissions and the shared contribution fixed. The mean of the six swap effects in Bias at quota six was **+0.018571 nats** with a 95% seed interval of **[+0.014698, +0.022837]**. All twelve seed averages increased. Identity, joint relabeling and identical-function controls passed. The fitted model depends on which function it calls. Stable semantic labels and the effect of retraining remain open.

The verb breakdown groups rows by the complete sentence, including at positions before the verb was observable. Interpret those early groups retrospectively. Input position t predicts target t + 1. Cosines compare the two expert outputs on the same normalized rows. Pair tables report excluded zero norms.

[Annotated matrices](C/swaps.pdf) · [Pair effects](C/pairs.csv) · [Seeds](C/seed_effects.csv) · [Verb and position](C/by_verb_and_position.csv) · [Demand](C/demand.csv) · [Interventions](C/interventions.jsonl.gz) · [Independent full-decoder verification](checks/independent_ac.json)

## D · Time the feed-forward layer

Values and gradients passed the equivalence checks before a 1,110-call pilot and 33,966 measurements in three single-thread CPU processes. For Shared, batch four and quota six, the median grouped-to-padded inference ratio was 0.9882. Two within-launch 10th–90th percentile ranges crossed one. No sparse implementation beat dense at the same batch size on this processor. These results cover this layer, host and implementation. [Timings, cost accounting and plots](D/README.md) · [Protocol](D/protocol.md)

## Inference and communication

Thirty paired calls reproduced the greedy strings. Across five seeds and 16 prompts with four generated characters, six completions matched the held-out sentence, 19 matched a training sentence and 55 fell outside the grammar. For seed 17, 16 prompts and experts 0 and 1 on the first device, the frontier admitted 103 of 128 requests across 64 positions. Including prefill in the cached call gave 359 of 384 across 192 positions. Round-trip vector bytes rose from 3,072 to 11,584. Combining traffic by destination reduced the latter to 8,832. The six placements simulate payload only. Network throughput was not measured.

[Protocol](inference/protocol.md) · [Per-call records](inference/calls.jsonl.gz) · [Chart](inference/calls.pdf) · [Placement table](inference/traffic.csv)

## Verification and reproduction

Use the `moefs` environment. The [runtime inventory](checks/reproduction.json) includes versions and the reference rerun commands. Each new protocol has a separate manifest. The deterministic studies replayed complete cells in fresh processes. Chapter 2, 4, 7, 8 and 9 repeated all cells. The designated repeats were fold 2 / seed 149 / Bias in A, seed 83 / Dense in B, fold 0 / seed 199 / Bias in C and seed 17 / batch 4 / length 4 for inference.

Use the [early instructions](early/README.md#reproduction), [Chapter 11 commands](../../book/saim/ch11/README.md#repeat-the-c032-controls-in-section-116), [timing commands](D/README.md) and [Chapter 12 commands](../../book/saim/ch12/README.md#count-the-complete-call) with unused destinations. The original run stored A, B, C, D, early and inference separately under `build/c032/`. The analysis scripts placed compact evidence here. Run the following from the repository root to check saved evidence and regenerate supplementary plots in a fresh folder.

~~~bash
python reports/C032/checks/verify_evidence.py
python book/saim/tools/compare_inference.py book/saim/reference/ch12 reports/C032/inference --c032
python book/saim/tools/plot_c032.py reports/C032 build/c032-check-plots
~~~

The [independent check](checks/independent_ac.py) uses the saved `build/c032/A/states` files to rescore all 816 endpoints and physically swap functions in the ordinary decoder for 1,152 evaluations. The maximum discrepancies were 1.34 × 10⁻¹⁵ or less. The [handout renderer](checks/review_pdf.py) uses the saved vector charts.

The reference suite repeated 35 Chapter 11 runs and checked 65 deterministic files. All 30 manuscript plots regenerated from the saved records matched at 144 dpi. With fresh data the Chapter 2 training curve differed by nine pixels and Chapter 12 wall times changed. The original series remain intact. No archived reference inputs were replaced.

Two clean builds matched on every page, word position, link, bookmark and destination. The PDF byte hashes differ between builds. The [proof](checks/proof.json) gives both hashes and [the input list](checks/inputs.json) pins the 1,258 source files. An initial offline preview detected an edit during its run and stopped. The final preview after the edits completed on a disposable copy with two additions, eleven modifications and zero deletions. C031 remains the published edition.
