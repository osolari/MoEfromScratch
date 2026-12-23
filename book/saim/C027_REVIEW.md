# MoE Models from Scratch · C027 review

**23 December 2026** · Chapter 11 revised · Chapter 12 ready for author review

The 447-page review manuscript includes the introduction, all twelve chapters, 180 worked solutions and the references. The two chapter PDFs retain the printed folios, solution links and return links. The 26-page companion guide pairs 52 diagrams.

## 1. Where to look

| Printed page | Question | Evidence |
|---|---|---|
| 348 | How much does a score of 45 out of 48 tell us about an expert? | Three identical scores give three different results under relabeling. |
| 351 | Should generation discard the offsets learned during training? | Table 11.6 scores both sets of weights again with and without the saved bias. |
| 359 | What changes after the decoder reads the letter `d`? | Expert 0 fills its sixth slot. The next two requests for it fail. |
| 373–374 | Which device should own each expert? | All six placements preserve the predictions. Two have distinct advantages on the longer trace. |
| 380 | Could faulty cache code pass a text comparison? | One faulty eviction changes all 16 logit vectors and leaves all winners unchanged. |
| 382 | When is reusing the cache useful? | The four-character calls fit the original window. Two further emissions each trigger a rebuild. |

## 2. Chapter 11

The supplied 34-page PDF matched the C026 chapter in text, rendered pages, navigation and page labels. It had no annotations. The revision covers the opening, all six sections, figures, tables, exercises and corresponding solutions.

The training split now accounts for the three observed completions of `ada sees `. The diagnostics derive the lower bound for request entropy when each token must choose two distinct experts and distinguish a rejected gate's weight from a rejection count.

The specialization example corrects a count. **Three** Bias models agree on 45 of 48 comparisons at the first noun letter. At seeds 17, 29 and 83, respectively, 13,824, 8 and 192 of the 13,824 within-verb relabelings match or exceed that score. At seed 17 the score cannot distinguish the observed noun labels from any rearrangement of them.

### Fixed weights and changed offsets

Each cell pools the same five seeds at 48 updates. In each seed, use the offsets from its Bias model or a vector of zeros. Keep each weight set fixed while switching offsets. Across seeds there are 960 prediction positions and 1,920 requests per condition. Loss is mean negative log likelihood in nats per character.

| Weights | Offsets | Loss | Rejections | Uncovered positions |
|---|---|---:|---:|---:|
| Shared | Zero | 1.24493 | 406 | 69 |
| Shared | Saved | 1.24772 | 214 | 32 |
| Bias | Zero | 1.26002 | 416 | 70 |
| Bias | Saved | 1.25160 | 224 | 28 |

Both sets of weights reject 192 fewer requests with the saved offsets. Mean loss rises by 0.00278 on Shared weights and falls by 0.00841 on Bias weights, computed before rounding. Restoring the offsets improves four of five Bias runs. Seed 61 is the exception. This intervention answers a different question from comparing the two training procedures. The latter gives a mean change of +0.00667 nats per target. The decoder in Chapter 12 retains the saved offsets.

## 3. Chapter 12

The chapter follows one sentence from the final prompt space through the last generated period. It adds 17 TikZ diagrams, four plots, seven tables, 15 numbered equations, 36 listings covering all 312 lines of the six reader programs, eight recorded outputs and 15 exercises with linked solutions.

- The two attention blocks retain separate keys and values. Each sequence keeps four admission counters. At the first window shift the program recomputes the surviving twelve characters with new position indices and fresh counters.
- At position ten, four sequences make eight requests and receive six assignments. A surviving second choice keeps its original gate of about 0.424. Compact dispatch and return preserve the row's contribution.
- The example distinguishes 11,072 stored weights, 9,536 selected under full admission and 8,144 touched by one input with one admitted route. At length eleven that input takes 8,656 matrix multiply-accumulates. Two-byte storage is an illustrative accounting assumption.
- The device experiment runs locally. Placing experts 0 and 3 on A gives a 3–3 split for the six assignments and a 74–29 split over 103 assignments. Moving to experts 0 and 2 on A gives 47–56 for 192 additional activation bytes. The model excludes protocol overhead and does not measure network time.
- The architecture comparison separates shared widths, selected routed widths and the number of dense blocks. It identifies which parts of the teaching model can help a reader interpret Switch Transformer, DeepSeekMoE and DeepSeek-V3.
- Two faulty decoders show why a matching completion is insufficient. At step three, clearing only the counters changes eleven admission lists without changing any winner. At the first crop, discarding only the oldest key and value per layer changes all sixteen logit vectors. The largest absolute error is 1.7884.

### Timing protocol

The scalar run used CPython 3.13.5 on Linux x86-64, pinned to one logical CPU of an AMD EPYC 9V74. Each cell uses two warmup pairs and eleven measured pairs in alternating order. Timings include prefill, greedy choices, cache construction and window rebuilds. Both paths process one position at a time across sequences. Loading, correctness checks and logging are outside the timed call.

| Emissions per sequence | Positions per sequence, replay / cached | Median speedup for 1 sequence | 4 sequences | 16 sequences |
|---|---|---:|---:|---:|
| 4 | 42 / 12 | 3.53× | 3.56× | 3.61× |
| 6 | 66 / 36 | 1.86× | 1.75× | 1.87× |

Each speedup is the median of the eleven within-pair ratios. Each additional emission past the limit adds twelve input positions to both paths. The ratio of work approaches one for long continuations under this policy. A different window policy or a parallel kernel needs its own experiment.

## 4. Verification

| Check | Result |
|---|---|
| Earlier work | 417 programs, records and code or output copies for Chapters 1–11 matched C026. Printed pages 1–323 matched above the footer. |
| Chapter 11 | The 35 saved checkpoints reproduced 16,240 prefix logits and 4,320 routed positions. All 26 directional derivative checks and eight Chapter 10 comparisons reproduced the prior results. The new 20 evaluations of saved and zero offsets are in `validation/C027/offsets.json`. |
| Chapter 12 | Across five Bias models, sixteen prompts and six predictions, all 480 routing records and 13,920 scalar logits agreed with full Chapter 11 windows. Maximum absolute logit discrepancy was `0.00e+00`. Training seed 17 for 48 steps recovered the saved weights and offsets exactly. |
| Companion ZIP | The extracted code reproduced `study.json` and `replay.json` byte for byte. Both sets of timing summaries were recomputed independently. All eight printed transcripts and all four rendered plots matched. All 146 offline tool tests, 13 inference tests and 15 exercise tests passed. |
| Book sources | The audit covered 72 sections, 4,347 reader lines and 948 wrappers. The manuscript contains 226 native schematics, 29 plots, 151 equations, 78 tables, 364 listings and 96 transcripts. All 162 deliberately corrupted cases were rejected. |
| PDFs | The two builds matched in rendered pages, text, word placement, bookmarks and link destinations. The book has 101 bookmarks and 1,299 internal links. All 180 exercise and solution pairs work in both directions. The final TeX logs have no warnings or bad boxes. The guide passed all 26 worked examples. |

### Reproduce the checks

From the cumulative archive root, use Python 3.12 or later. These runs used Python 3.13.5. Use a new output directory. From the standalone companion archive, start with the first `python ch12/` command.

~~~bash
python scripts/check_study_offsets.py
python scripts/check_study_prefix.py
python scripts/check_book.py
python scripts/check_worked_examples.py
cd final_audited_artifacts
python ch12/01_main-chapter-code/check_math.py
python ch12/01_main-chapter-code/experiments.py --output runs/replay12
python tools/compare_inference.py reference/ch12 runs/replay12
python ch12/01_main-chapter-code/exercise_solutions.py
python -m unittest discover -s tools
(cd ch12/01_main-chapter-code && python -m unittest discover -s tests -p test_inference.py)
~~~

With Matplotlib installed, regenerate the published plots using `python tools/plot_ch12.py reference/ch12 runs/plots12`. The recorded samples are in `reference/ch12/timings.json`. Fresh timings depend on the machine and competing work.

### Runtime limits

The scalar code and all checks listed above ran. Conda, PyTorch and pytest were absent. Fresh package requests to PyPI, the PyTorch CPU index and the Miniconda distribution endpoint returned HTTP 403. See `validation/C027/package_access.log`. The installer checks used simulated Conda commands. The live installation, end-to-end tensor runner and PyTorch agreement remain unverified. The included `setup_env.sh` creates or updates `moefs` and installs the dependencies. The model exercises require no manual NumPy switch.

The Chapter 12 review boundary completes the twelve planned chapters. The reading edition includes Appendix A. The optional appendices in the planning build remain outside this review.
