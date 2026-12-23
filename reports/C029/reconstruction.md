# C029 reconstruction ledger

C029 builds on the accepted C027 manuscript at `9c3d24e45a014f5e439e24775cf236b4dc24da97`. The available [C028 review](../../book/saim/C028_REVIEW.md) describes the intended results, but the original C028 manuscript, editorial diff and verification bundle were unavailable. The wording, diagram, examples and solution revisions in this ledger are a new reconstruction. The historical C028 test counts and page numbers are not evidence for C029.

## Review the changes

These page numbers refer to the locally compiled C029 reading edition. PDF pages count the front cover as page 1.

| Printed page | PDF page | Where to look |
| --- | --- | --- |
| iv–v | 5–6 | The preface starts with a full expert, names the companion directory and separates the original training environment from the current installation. |
| xi | 12 | [Figure I.4](../../book/saim/latex_book_skeleton/figures/intro/fig-routed-row.tex) and [Table I.2](../../book/saim/latex_book_skeleton/tables/intro/tab-decoders.tex) pair an admission example with the four decoder scales. |
| 20 | 46 | Section 1.4 opens with a gate swap that changes the first coordinate from 66/17 to 70/17. |
| 119, 125 | 145, 151 | [Table 4.6](../../book/saim/latex_book_skeleton/tables/ch04/tab-chapter-summary-and-handoff.tex) and the per-position comparison separate scaling from capacity. |
| 190 | 216 | Figure 6.20 and the five restored paths explain the reversal between quotas 14 and 15. |
| 243 | 269 | The ablation example compares the vector sum with the loss after softmax. |
| 336, 354 | 362, 380 | Section 11.3 compares the two entropy measures. Section 11.6 follows both intervention orders. |
| 362, 378 | 388, 404 | Section 12.1 follows the counters through generation. Section 12.4 accounts for per-step waiting. |

## What was reconstructed

All 72 numbered sections received edits. This table identifies the main technical changes and the affected solutions. The review did not enumerate the original solution edits. These 13 revisions clarify specific calculations or assumptions while keeping all exercise numbers, reader scripts and transcripts intact.

| Chapter | Technical and editorial work | Revised solution |
| --- | --- | --- |
| 1 | Translate one-based rows and slots to Python indices while preserving zero-based IDs. Distinguish stored linear weights from the transposes used with row inputs. With two selected experts, increasing the bank from four to sixteen adds 96 router MACs per token. | 1.4 |
| 2 | Slide a three-input window over five IDs. The target weights become (1, 2, 2, 1)/6. A future score changed from 0 to log 3 changes the value from 3/4 to 1/2 if we mask only after softmax. | 2.7 |
| 3 | Apply the strict half-margin bound to a gap of 0.6 and construct a tie at 0.3. Check row, slot and ID to detect a swapped dispatch with identical expert counts. | 3.6 |
| 4 | Distinguish an ID, its gate and its admission. Compare all four frozen controls and compute the geometric mean target probability. Retain every target in the evaluation. | 4.15 |
| 5 | Three requests still reach expert 1 when its share falls from 3/4 to 3/8. Differentiate the surviving gate with respect to the rejected score before normalization. The derivative at the worked point is −0.30. | 5.8 |
| 6 | Carry requests 8 and 9 through grouping, ranking, packing and return. Trace the loss change at every position that gains a path when a place is added. | 6.15 |
| 7 | Use the original training trace at states 10 and 11. Reweighting the old routes changes loss by −2.82309 × 10⁻⁶. Changing decisions at the new logits adds 2.93116 × 10⁻⁴ nats per target. Position 12 gains a place because position 4 changed. | 7.11 |
| 8 | Split the input projections by row and output projection by column. Add the output bias once. For two illustrative class logits, the two individual removal costs sum to 0.75255 nats while joint removal costs 1.18633. | 8.3 |
| 9 | Separate the 22 local rejections into 14 pooled excess requests and eight that could fit only by moving places across windows. Distinguish an adjustment to an affinity from a logit intercept. | 9.12 |
| 10 | Translate queue ranks across indexing conventions. Reverse admission to see a future suffix move an earlier rank from four to five at quota four. Verify that the three pooled excess requests are a lower bound for eight actual failures. | 10.11 |
| 11 | Distinguish the full softmax on each token from the histogram of requested IDs. Evaluate both orders of changing weights and offsets. Keep held-out sentence counts distinct from repeated evaluations. | 11.10 |
| 12 | Track per-sequence occupied places and rebuild them on a context shift. Distinguish stored, selected and touched weights from MACs. Compute device maxima separately at each prediction. Preserve the original CPU timing sample and label its platform. | 12.1, 12.11 |

The values in the hand examples are instructional constructions. The following checks identify the measurements from saved model states separately.

## Numerical evidence

Run these programs from `book/saim/`. They use Python's standard library. See the [experiment report](experiments/README.md) for the separate framework runs and the fresh timing measurements.

- [Opening row, entropy and generation](checks/check_examples.json) from `python tools/check_examples.py --json`. Both paths yield [66, 26]/17. Expert 2 alone retains [48, 8]/17. Renormalizing would give [6, 1]. Repeating a token's full probability vector leaves the mean row entropy at 0.160769065 nats while normalized pooled request entropy drops from 1 to 0.5. The four predictions require 42 replay inputs or 12 cached inputs. A and B serve (15, 12, 14, 6) and (16, 16, 10, 14) rows. Per-step synchronization takes 60 idealized units, four beyond the maximum total.
- [Chapter 4 controls](checks/top1_audit.json) from `python tools/top1_audit.py --json`. The 643 independent validation windows contribute 10,288 target occurrences. Dense and unit-gate copies score 0.3019593041, retaining the winner gives 0.3098452814 and applying the four-slot quota gives 0.3456920592 nats per target. The 8,277 admitted positions are unchanged. Of the 2,011 others, 1,890 losses rise and 121 fall. Their signed sum divided by the full target count gives +0.0358467778 nats per target.
- [Chapter 6 quota change](checks/quota_change.json) from `python tools/quota_change.py --json`. Every restored request goes to expert 1. Four gains total 0.03290048 nats. One loss rises by 0.17795896. The mean therefore increases by 1.40997748 × 10⁻⁵ nats per target on this checkpoint.

| Window | Position | Choice, zero-based | Target | Loss at 15 minus loss at 14, nats |
| ---: | ---: | ---: | :---: | ---: |
| 165 | 15 | 1 | g | −0.010920187 |
| 292 | 15 | 1 | d | −0.001587809 |
| 447 | 14 | 0 | d | −0.010196241 |
| 489 | 14 | 1 | b | +0.177958960 |
| 492 | 14 | 0 | d | −0.010196241 |

For Chapter 11, a separate check reloaded the final Shared and Bias states from [the five paired runs](../../book/saim/reference/ch11/README.md). Each weight set was evaluated on the 16 validation sentences with zero offsets and with the saved Bias offsets for the corresponding seed. The model implementation is [Trial](../../book/saim/ch11/01_main-chapter-code/engine.py). The four means below were computed before rounding.

| Weights | Offsets | Mean NLL | Rejected out of 1,920 | Uncovered out of 960 |
| --- | --- | ---: | ---: | ---: |
| Shared | Zero | 1.2449347341 | 406 | 69 |
| Shared | Saved | 1.2477182328 | 214 | 32 |
| Bias | Zero | 1.2600151250 | 416 | 70 |
| Bias | Saved | 1.2516011045 | 224 | 28 |

Changing the weights first gives +0.0150803910 followed by −0.0084140205 nats per target. Applying the offsets first gives +0.0027834988 followed by +0.0038828717. Both paths end 0.0066663704 nats per target above the starting loss. Rounding the table cells before subtraction can change the final digit.

## Editorial proof

The [reading edition](../../book/saim/latex_book_skeleton/main.tex) retains the SAIM style, publisher artwork, Candidate A palette and native TikZ. The new figure and table use separate wrappers. The C029 proof has 452 pages, five more than the accepted C027 PDF. The extra material changes pagination. No attempt was made to force the historical C028 page count.

| Compiled labels | C027 | C029 |
| --- | ---: | ---: |
| Numbered sections | 72 | 72 |
| Exercises and solutions | 180 each | 180 each |
| Numbered equations | 151 | 151 |
| Reader listings | 364 | 364 |
| Figures including plots | 255 | 256 |
| Tables | 78 | 79 |

The local pdfLaTeX proof used TeX Live 2024, BibTeX and disabled shell escape. The final pass had no undefined references or overfull boxes. The epstopdf package reported the disabled shell escape. Visual inspection covered the preface, Figure I.4, Table I.2, Section 1.4, Table 4.6, the quota counterexample, the ablation example, entropy, intervention order, generation counters and device loads.

The earlier C027 proof already placed Section 1.4 on its heading page. C029 reserves space before Sections 1.3, 1.4 and 11.5 to keep their anchors with the headings after pagination changes. All 72 numbered bookmarks resolve to pages containing their titles, with destinations within 14 points of the title text. The three guarded sections open on PDF pages 40, 46 and 373. The companion listings, transcript inputs, figure style and numbered equation sources remained unchanged during the editorial reconstruction.
