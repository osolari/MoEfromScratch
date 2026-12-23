# MoE Models from Scratch · C029 review

The reading edition starts at `main.tex`. Use pdfLaTeX with BibTeX. The separate schematic guide starts at `schematics.tex`. From the repository root, run `python scripts/build_book.py --verify` in the prepared environment with TeX Live on the path. The [publication guide](../../../docs/guides/overleaf_runbook.md) explains the checks and offline preview.

Edit the prose in `chapters/` and keep visuals, equations, listings and transcripts in separate wrappers. Preserve `saim-book.sty` and the palette in `styles/visual-a.tex`. Read [the production guide](authoring/CHAPTER_PRODUCTION_BLUEPRINT.md) and [numerical settings](authoring/BOOK_PARAMETERS.json) before editing. The section and listing registers are in [section_data](../section_data). The 96 transcripts under `shared/outputs/` are required sources.

Edit reader programs in the parent companion tree, then run `python tools/sync_listings.py --write` from `book/saim/`. Refresh affected ranges in the wrappers and CSV registers. Verify fresh transcripts before adopting a changed result. Keep raw measurements at full precision.

## Rebuilding quantitative figures

The Chapter 4 diagrams use native TikZ. The two quantitative plots under `figures/generated/ch04/` use separate CSV records. From the companion root, run `python tools/plot_ch04.py reference/ch04/loads.csv loads-review.pdf` and `python tools/plot_occupancy.py reference/ch04/occupancy.csv occupancy-review.pdf`. Compare the new files with the corresponding manuscript assets before replacing them.

Chapter 5 uses TikZ for mechanisms and two plots generated from `reference/ch05/orders.csv` and `reference/ch05/shift.csv`. Run `python tools/plot_ch05.py reference/ch05 top2-review` from the companion root. Compare `top2-review/orders.pdf` and `top2-review/shift.pdf` with the corresponding files in `figures/generated/ch05/`. The first records outcomes across token orders. The second varies a common shift in the selected logits and plots the gate and its derivative.

For Chapter 6, run `python tools/plot_ch06.py reference/ch06 dispatch-plots` at the companion root. The figures use the twelve-token example and the independent decoder check respectively. Use `python tools/audit_frozen.py --csv new-decoder.csv` to recalculate the second figure and Table 5.6 with the exact Chapter 2 weights. The audit uses Python 3.12 or later. The PyTorch comparison is a separate run.

Chapter 7 uses measured data from the explicit router training calculation. From the companion root, run `python ch07/01_main-chapter-code/experiments.py --output study` followed by `python tools/audit_training.py --output study/training.csv --check` and `python tools/plot_ch07.py study training-plots`. The resulting `shift.pdf`, `dashboard.pdf` and `training.pdf` correspond to the Chapter 7 vector figures. Run `python tools/run_chapter.py 7` in the model environment to compare with PyTorch.

Chapter 8 uses three vector plots. From the companion root, run `python tools/plot_ch08.py reference/ch08 split-plots`. Compare the request heatmap, gate sweep and window contrasts with usage.pdf, sweep.pdf and windows.pdf under figures/generated/ch08. To rebuild the input records, run `python ch08/01_main-chapter-code/experiments.py --output split-study`.

For Chapter 9, run `python ch09/01_main-chapter-code/experiments.py --output balance-study` and `python tools/plot_ch09.py balance-study balance-plots`. Check the four figures against figures/generated/ch09. Run `python tools/run_chapter.py 9` in the model environment for the separate PyTorch comparison.

To reproduce Table 9.7, run `python scripts/compare_reset_losses.py` from the repository root. The contribution of each group is its signed sum over the 128 validation targets divided by 128.

For Chapter 10, run `python ch10/01_main-chapter-code/experiments.py --output decoder-study` followed by `python tools/plot_ch10.py decoder-study decoder-plots` from the companion root. Compare `training.pdf`, `causality.pdf` and `work.pdf` with the plots in `figures/generated/ch10/`. Run `python tools/run_chapter.py 10` in the model environment for the separate PyTorch comparison.

To repeat the Chapter 10 intervention and queue calculations from the repository root, run `python scripts/check_decoder_counts.py`.

For Chapter 11, from the companion root run `python ch11/01_main-chapter-code/experiments.py --output study11 --jobs 4` and `python tools/compare_study.py reference/ch11 study11`. Use `python tools/plot_ch11.py study11 charts11` and compare the four PDF figures with `figures/generated/ch11`. The alternative PyTorch run uses `python tools/run_chapter.py 11`.

Chapter 12 reads the Chapter 11 Bias endpoints. Run `python ch12/01_main-chapter-code/experiments.py --output study12` and `python tools/compare_inference.py reference/ch12 study12` from the companion root. Rebuild the book plots from the archived observations using `python tools/plot_ch12.py reference/ch12 charts12`. A fresh timing run will differ. All measurements in Figures 12.7, 12.11, 12.15 and 12.20 come from the documented traces, storage model, placement simulation and clock records.

## Twenty-six-page diagram guide for the introduction and Chapters 1–12

Select `schematics.tex` as the main document to compile the visual guide separately. Locally, run `latexmk -pdf -halt-on-error schematics.tex`. Its fifty-two figures come from the manuscript source. Check the printed figure numbers in this file after reordering the book. Restore `main.tex` as the main document for the complete review edition.
