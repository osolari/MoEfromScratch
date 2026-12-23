# MoE Models from Scratch · C029 review

**Ready for local review on 23 December 2026.** [Open the revised book](../../build/review/MoE_Chapters_01_12_C029_SAIM_local.pdf) and [the schematic guide](../../build/review/MoE_Schematics_C029_local.pdf). The PDFs are local build products. The branch and index remain at the accepted C027 commit. No revision was committed, pushed or published.

This edition reconstructs the documented C028 changes on C027. The original C028 sources were unavailable. The manuscript and companion were developed in the existing checkout. The cumulative archive supplied missing verification and authoring material. The original Downloads files were left untouched.

## Where to look first

| PDF page | Check |
| ---: | --- |
| 12 | Figure I.4 shows the surviving 8/17 gate. Table I.2 distinguishes the four decoder configurations. |
| 46 | Section 1.4 opens on the correct heading and shows how a swapped gate changes the result. |
| 145 and 151 | Chapter 4 separates the probability gate from the cost of capacity at fixed weights. |
| 216 | Chapter 6 identifies the five restored paths, including the character whose loss rises. |
| 362 and 380 | Chapter 11 distinguishes pooled routing entropy from token entropy and compares two intervention orders. |
| 388 and 404 | Chapter 12 traces capacity counters and shows why summing per-step maxima gives 60 units while the larger aggregate gives 56. |

The [reconstruction ledger](reconstruction.md) covers all 72 sections, the preface, the Introduction and 13 solution revisions. The [repository report](repository.md) covers the before-and-after tree, independent teaching implementations, recovery decisions, Git status and proposed commit sequence. The [archive inventory](components.csv) accounts for all 3,432 manifest records. The [edit ledger](pending-edits.csv) and [preservation instructions](../../history/README.md) cover the 57 pending edits.

## Results

| Verification | Local result |
| --- | --- |
| Environment | Created and reused a clean Python 3.12.16 Conda environment on macOS arm64. The existing `moefs` package inventory was unchanged. Both passed dependency consistency and CPU forward/backward checks. |
| Readers | All 12 chapter runners passed in both environments. All 96 fresh transcripts matched byte-for-byte. |
| Tests | 820 chapter tests, 147 companion tool tests and 238 repository tests passed. The 238 include 206 lab, 4 cross-chapter and 28 publication tests. The total of 1,205 excludes repeated runs and 150 subtests. |
| Negative tests | All 163 deliberate changes to disposable copies were detected. All 21 numerical and release commands passed. |
| Studies | All 35 Chapter 11 runs and saved endpoints passed. Full-prefix and cached generation matched on 480 decisions and 13,920 logits. The largest independent PyTorch logit difference was 3.664e-15. |
| Reference data | All 65 deterministic comparisons passed, including 17 byte-identical files. The maximum absolute floating-point difference was 8.882e-16. Exact checks remain in place for discrete outcomes. |
| Figures | All 29 plots from the published records matched pixel-for-pixel at 144 dpi. From fresh runs, the 27 scalar plots matched. The dense plot differed at 9 of 299,552 pixels. The CPU timing plot changed with the machine. No baseline data or figures were overwritten. |

The [environment and chapter report](chapters/README.md) includes setup details, timing, training, gradients, dispatch, routing, bias, checkpoint and inference checks. The [experiment report](experiments/README.md) distinguishes deterministic results from CPU timing. Their [chapter data](chapters/summary.json) and [experiment data](experiments/report.json) include versions, seeds, commands, comparisons and raw precision. See the [test log summary](checks/tests.json) for the mutation list and timings.

The [Chapter 4 audit](checks/top1_audit.json) found 8,277 unchanged admissions, 1,890 increases and 121 decreases among 2,011 rejections. The capacity cost was 3.584678e-02 nats per target. The [Chapter 6 trace](checks/quota_change.json) shows all five restored requests went to expert 1. Loss on the target `b` in window 489 at position 14 rose by 1.779590e-01 nats. Four decreases summed to −3.290048e-02. The mean rose by 1.409977e-05 over 10,288 targets. The [worked examples](checks/check_examples.json) also cover the opening mixture, bias, ablations, entropy and inference accounting.

## Comparison with C027

| Item | Accepted C027 | Local C029 |
| --- | ---: | ---: |
| Book pages | 447 | 452 |
| Chapters / sections | 12 / 72 | 12 / 72 |
| Exercises / solutions | 180 / 180 | 180 / 180 |
| Native schematics / quantitative plots | 226 / 29 | 227 / 29 |
| Tables / equations | 78 / 151 | 79 / 151 |
| Listings / reader lines | 364 / 4,347 | 364 / 4,347 |
| Transcripts / references | 96 / 13 | 96 / 13 |
| Guide pages / worked diagrams | 26 / 52 | 26 / 52 |

The historical C028 notes describe 448 pages. The reconstructed C029 layout has four more. It retains the SAIM renderer, publisher artwork, paper size, Candidate A visual standard and all C027 bookmark titles. All 26 guide pages match the earlier rendering above the version footer.

Two isolated builds with TeX Live 2024 took 203.45 seconds. Across all 478 pages, text, word positions, 72 dpi rendering, page labels, destination trees, bookmarks and links agreed. The PDF bytes match after excluding trailer IDs. The [PDF audit](checks/pdf.json) records both hashes. All 72 section anchors land within 14 points of their headings. All 180 exercise pairs link both ways. The visual index reaches 256 figures and 79 tables. No missing references, unresolved citations, missing characters or overflow warnings remained. The twelve chapter-and-answer extracts passed checks for 424 pages and 96 bookmarks. Keep the full book at its current relative path for five cross-chapter links.

The rendered review covered the cover, introductory figure and table, routing controls, capacity counterexample, entropy, inference, solutions, bibliography and guide. The first proof exposed two misplaced bookmarks. The corrected build places Sections 1.3, 1.4 and 11.5 on PDF pages 40, 46 and 373. The TeX log records the intentional disabling of shell escape. PyMuPDF issued five SWIG deprecation warnings during pytest. Live installation was verified on Apple Silicon. The Linux installer path has simulated coverage.

## Proposed publication

The [exact offline preview](publication.tsv) compared the compiled candidate with the C027 mirror at `e7a0d0c77b70d104fb76997d3889b1d25949939b`, tree `15e5ab5fb93b843eebcae21bd5885c38eb44b574`. A transfer on a disposable copy produced the expected contents. The real mirror stayed clean.

- **2 additions** introduce the routed-row schematic and decoder table.
- **79 modifications** cover the 72 sections, preface, Introduction, solutions, two table wrappers, project version and reading entry point.
- **28 removals from the proposed Overleaf payload** exclude four obsolete planning or placeholder files, four build and authoring files, an unused bibliography style, five alternate logos, twelve helper mirrors and two unused style components. The remaining 1,256 files are the recorded inputs of the book and guide, the bibliography database and `latexmkrc`. All 96 transcripts remain included.

The dry run used the local mirror. A separate read-only reachability check succeeded while Git reported a credential-storage lock warning. No write access was exercised. The browser’s main-document preference is outside Git. The [publication guide](../../docs/guides/overleaf_runbook.md) explains how future approved transfers check for incoming edits, reject the original scaffold and verify the staged tree.

## Absolute local paths

```text
/Users/Omid.Solari/workspace/projects/MoEfromScratch/build/review/MoE_Chapters_01_12_C029_SAIM_local.pdf
/Users/Omid.Solari/workspace/projects/MoEfromScratch/build/review/MoE_Schematics_C029_local.pdf
/Users/Omid.Solari/workspace/projects/MoEfromScratch/build/excerpts/
/Users/Omid.Solari/workspace/projects/MoEfromScratch/reports/C029/README.md
/Users/Omid.Solari/workspace/projects/MoEfromScratch/reports/C029/repository.md
/Users/Omid.Solari/workspace/projects/MoEfromScratch/reports/C029/components.csv
/Users/Omid.Solari/workspace/projects/MoEfromScratch/reports/C029/pending-edits.csv
/Users/Omid.Solari/workspace/projects/MoEfromScratch/history/pre-C029-draft.patch
/Users/Omid.Solari/workspace/projects/MoEfromScratch/history/pre-C029-local-tools.patch
/Users/Omid.Solari/workspace/projects/MoEfromScratch/reports/C029/chapters/README.md
/Users/Omid.Solari/workspace/projects/MoEfromScratch/reports/C029/chapters/summary.json
/Users/Omid.Solari/workspace/projects/MoEfromScratch/reports/C029/experiments/README.md
/Users/Omid.Solari/workspace/projects/MoEfromScratch/reports/C029/experiments/report.json
/Users/Omid.Solari/workspace/projects/MoEfromScratch/reports/C029/checks/tests.json
/Users/Omid.Solari/workspace/projects/MoEfromScratch/reports/C029/checks/top1_audit.json
/Users/Omid.Solari/workspace/projects/MoEfromScratch/reports/C029/checks/quota_change.json
/Users/Omid.Solari/workspace/projects/MoEfromScratch/reports/C029/checks/check_examples.json
/Users/Omid.Solari/workspace/projects/MoEfromScratch/reports/C029/checks/pdf.json
/Users/Omid.Solari/workspace/projects/MoEfromScratch/reports/C029/reconstruction.md
/Users/Omid.Solari/workspace/projects/MoEfromScratch/reports/C029/publication.tsv
/Users/Omid.Solari/workspace/projects/MoEfromScratch/build/review/C029_git_status.txt
/Users/Omid.Solari/workspace/projects/MoEfromScratch/build/review/C029_repository_files.tsv
/Users/Omid.Solari/workspace/projects/MoEfromScratch/build/c029/verified/
/Users/Omid.Solari/workspace/projects/MoEfromScratch/build/c029/chapters/
/Users/Omid.Solari/workspace/projects/MoEfromScratch/build/c029/experiments/verified-run/
/Users/Omid.Solari/workspace/projects/MoEfromScratch/build/c029/checks/
```
