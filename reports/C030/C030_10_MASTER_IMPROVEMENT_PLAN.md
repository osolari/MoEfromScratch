# 10  Master improvement plan

## Proposed decision sequence

Approve one milestone at a time. The highest return comes from fixing the effective training settings and gradient path before spending time on additional training. Next make a small number of experimental decisions, then write against the frozen evidence and perform one production pass. The four scopes below include author review. Estimates are focused person-days for one developer and technical editor working sequentially. They exclude waiting for reader feedback and access to additional hardware.

In the paths below B means `book/saim`, L means `book/saim/latex_book_skeleton`, and Cnn means `book/saim/chNN/01_main-chapter-code` for the indicated chapter. Preserve checkpoint and transcript provenance. Every edition should identify the effective program revision and its input records.

## C031 · Correctness before further training

**Goal and boundary.** Approve a narrow repair of mathematical, numerical and experimental contracts. Reproduce every default before accepting changed records. No redesign, new dataset or claims of improved quality. Estimated 6–10 days. Starts only after review of C030.

- Begin with C030-11-02 and C030-SW-04. Trace `C11/step_01_plan.py`, `experiments.py`, `torch_engine.py`, the scalar update, `C10/step_04_train.py` and `B/tools/compare_study.py` from declared coefficients through updates and serialization. Include the real revision, effective settings and unique run keys. Prevent use of a validation or consumed record. Test wrong quota metadata and duplicate seed rows.
- Address C030-03-01 and C030-08-03 in `C03/step_03_select.py`, `C08/step_03_layer.py` and the scalar and tensor consumers through Chapter 12. Preserve membership, tie and selection-bias units. Test the current supported moderate range, one underflowed numerator, a tiny positive denominator, zero rounded mass, saturated ties, and finite gradients in float32 and float64. Specify the supported precision for Chapter 7 and temperature handling in 10. Sample derivatives only inside a fixed decision region.
- In `C01/step_04_trace.py` and its independent checker, enforce exact selected values. In Chapters 2, 4–6 and 9–12 address exceptional mode restoration, complete permutations, stale pack plans, record comparisons, restart data, iterator inputs and quota serialization. Use explicit exercise failures under optimized Python. Sweep the associated C030-SW and chapter test cases. Keep supplementary lab corrections separate from the reader model.
- Correct the categorical claim in `L/chapters/00-introduction.tex`, the shared-quota row in `L/figures/ch10/fig-full-model-smoke-matrix.tex`, the Chapter 2 launch root and the Chapter 1.14 driver. Regenerate only changed mirrors and records. Review the numerical content and type layout of every changed listing.

**Required evidence.** Repeat the four α and γ settings from study A with the original split and seed 17 in both backends. Require equality of the effective settings, unchanged offsets at zero, matching discrete states and absolute loss/gradient discrepancy below 10⁻¹⁰ in double away from ties. Repeat the complete published matrix, the 72 programs, all 96 transcript producers, repository and chapter tests, mutations, all existing plots and dual clean builds. Require a reason for every diff. Reject a fix that changes rankings because it moves bias inside the sigmoid or combines adjusted scores.

**Review package.** One patch series, before/after counterexamples, tests, resulting source and proof diff. Approve the scientific behavior and updated run identity before moving to C032. Do not update either remote as a side effect of acceptance.

## C032 · Establish the limits of the experiments

**Goal and boundary.** Prepare evidence that changes what a reader can infer. Depends on C031. Estimated 7–11 days. All new experiments use separate versioned output paths, manifests and saved controls. Keep the 16×2 preset an accounting example.

- In Chapters 2, 4, 7–9 add seen-prefix strata, unit versus retained capped controls, position curves, the fourth objective, function-collapsed incidence, the larger validation panel and cycle-sensitive history summaries. Use the existing `B/tools/plot_chNN.py` generators and corresponding chapter experiment drivers. Preserve the frozen Chapter 2 evaluation.
- Implement studies A and B exactly as in 06 under Chapter 11's companion experiments. Preserve paired inputs, checkpoints, negative controls, split rotations, terminal endpoint and predeclared analysis. Include the count reference, full distributions of the two legal-initial terms and per-seed differences. Use the current split once as the verification case. Label the new task independently.
- Use the resulting checkpoints for C in 06. Extend `C12/experiments.py` and `B/tools/compare_inference.py` with full-call versus frontier counts, unaltered greedy examples and coalescing. Run D only after numerical equivalence and a first timing pilot. It is the first scope reduction if runtime work crowds out the controlled comparisons.

**Required evidence.** Deliver generated data protocols, compact raw records, scripts, environment inventory, tabulated treatment effects, uncertainty and plots. Recompute a random complete cell in a separate process for each new deterministic protocol. Check split independence at the declared unit, exact requests, manifest uniqueness, denominators and missing data. Require observed patterns to survive their stated controls before generalizing. Report null and negative results alongside favorable ones. A saturated task should be labeled an integration check. No claim of distributed throughput can pass on simulation alone.

**Review package.** Decide on the strength and scope of every proposed conclusion. Choose a small number of measurements worth space in the book. Keep exploratory controls in the companion if they do not change the lesson.

## C033 · Bring readers through the implementation

**Goal and boundary.** Use the accepted C032 evidence to make the book self-contained for the advertised reader. Estimated 10–16 days. Keep twelve chapters. Pair revisions with cuts to duplicate counting diagrams and repeated summaries.

- Update `L/chapters/00-frontmatter.tex`, `00-introduction.tex`, `ch01` through `ch04/sections` and associated equation inputs. Scaffold the scalar probability, first gradient and AdamW step. Reuse the dropped pair, the dense checkpoint and the held-out prompt in 03. Add a one-page provenance map.
- Carry order and request identity through Chapters 5–9. Show the chain through final normalization in 7, real function equivalence in 8 and the two-line controller bound in 9. In Chapters 10–12 map one named row across tensor, independent scalar and cached execution. Show the smallest complete adapter needed to reason about a crop.
- Use the first six panels in report 04 and the positional overflow plot first. Replace an existing panel when possible. Each new wrapper under `L/figures/chNN` should name its numerical source. Share the same wrapper with `L/schematics.tex`. Use the remaining proposals only where they answer a distinct diagnosed difficulty. Keep title, series, publisher, lettering and drawing conventions.
- Exchange low-value repetitions for the six worked tasks in 07, including a blank function and executable mutation check. Edit section exercise blocks, `L/chapters/90-solutions.tex`, chapter tests and solution transcripts together. Keep 15 per chapter where useful and audit labels after changes.
- Integrate the three comparisons in 08. Verify bibliography records against pinned primary sources. Prefer a short optional prerequisite appendix, a dated architecture sidebar and a companion lab to a new survey chapter. Defer hardware-specific training or serving chapters pending actual measurements.

**Required evidence.** No retraining unless a changed example needs a new fixture. Rebuild every accepted plot. Recalculate figure labels, slopes, shapes and totals from raw records. Require stable IDs, bidirectional answer links and the correct driver output per task. Ask three readers to complete the transfer tests in report 03 before revealing the answers. Compare diagram legibility in grayscale and at guide scale.

**Review package.** Submit annotated old/new spreads, a cut list, updated worked answers, the proof and reader failures. Approve editorial scope, additions and figure count before pagination is frozen.

## C034 · Production and release decision

**Goal and boundary.** Establish one independently reproducible edition. Depends on approved C033 content and the final selected experiment set. Estimated 3–5 days plus any separately authorized account work. This proposal grants no publication permission.

- In `L/styles/moe-integration.tex` and `L/main.tex` correct the index number width, consider grouping short index pages and normalize printed quotes. Reflow the Chapter 1–2 answer boundary. Add transcript ownership checks in `scripts/chapter_excerpt.py`. Check short pages, dangling lines, headings, links, URLs, metadata, guide folios and bookmarks in both page sequences.
- Reconcile `BOOK_STATUS.md`, `AGENTS.md`, `README.md` and `docs/guides/overleaf_runbook.md` with the existing release receipt. Keep historical checkpoints intact. Improve the environment message in `B/tools/check_environment.py`. Run the documented reader path on a separately approved clean installation before release.
- Treat credential maintenance as a separate owner decision. Follow 09 for the URL-specific helper issue. Do not inspect tokens or alter unrelated helpers. When authorized, verify authenticated reads and the live main document. Require a current read before any synchronization so collaborator edits are visible.

**Required evidence.** Repeat 05's full checks, compare the generated dependency inventory against both publication sources, compile main and guide with a recorded TeX stack, compare pages and annotations, inspect every changed spread and verify each excerpt semantically. Account for all input, path, page, output and rendering diffs. Record environment versions, content hashes and exact branch names.

**Review package.** Supply the final local proof and outbound comparison for explicit publication approval. Only after a distinct release authorization should the reviewed objects be published and read back independently, including a hosted PDF comparison if available. Never force-push. A discrepancy returns to the relevant milestone.

## Stop conditions

Do not train a larger matrix while a configuration can lie about its effective controls. Do not attribute language quality to better service alone. Do not alter the baseline to erase unfavorable evidence. If the next approved scope can cover only one milestone, choose C031. The current C030 package ends at review and diagnostic evidence.
