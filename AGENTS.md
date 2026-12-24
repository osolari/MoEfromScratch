# Working on MoE Models from Scratch

## Start a local session

Open the checkout containing this file. Read [BOOK_STATUS.md](BOOK_STATUS.md), [the C031 review](reports/C031/README.md), [the C029 report](reports/C029/README.md) and [the C027 reconciliation](docs/guides/overleaf_reconciliation.md). Inspect `git status --short --branch` and review existing edits before making changes. Preserve uncommitted files, reference results and history. C031 was published. [C032](reports/C032/README.md) awaits author review. Leave Git staging, commits, remote changes and publication to a separately authorized step.

Use the Conda environment `moefs`. Run setup from the repository root when needed. Use the commands in [README.md](README.md). The active manuscript is `book/saim/latex_book_skeleton/main.tex`. Treat `.overleaf/saim/` as a transport mirror only. Files under `history/`, `build/` and the earlier checkpoint reviews are evidence, never alternate sources.

## Edit and verify

1. Read the [production standard](book/saim/latex_book_skeleton/authoring/CHAPTER_PRODUCTION_BLUEPRINT.md), [model parameters](book/saim/latex_book_skeleton/authoring/BOOK_PARAMETERS.json), section register and the applicable chapter guide. Use the C029 reconstruction ledger to trace decisions. Preserve SAIM branding, Candidate A styles, native TikZ mechanisms and separate artifact wrappers.
2. Edit reader code under `book/saim/chNN/01_main-chapter-code/`. Make shared formatting changes in Chapter 1’s `moefs_display.py`. From the repository root, run `python book/saim/tools/sync_listings.py --write`. This also refreshes the per-chapter helper copies. Update listing ranges, labels and `book/saim/section_data/chNN_listing_index.csv` together. Never hand-edit a mirrored program.
3. Run the chapter and relevant tests. Regenerate transcripts and plots in a new output directory. Inspect discrepancies against the saved records before deliberately adopting any replacement. Preserve full precision in data. Round only for reader displays. Keep the existing timing sample separate from fresh measurements.
4. Run the repository checks in the README. Keep all chapter inputs unconditional. Check the rendered heading positions, exercise links in both directions, diagram labels, legends, page breaks, listings and bibliography. For a deliberate change in scope, reconcile the parameters, section indexes, publication allowlist and negative tests in the same review.
5. Record commands, results, decisions, open issues and the exact output paths. Show the author a local PDF and the offline file preview before asking to publish. Never use a broad copy of the repository as an Overleaf payload.

For historical work use `git show 9c3d24e:<path>` and the [preserved changes](history/README.md). Work in a separate folder when examining the old draft.
