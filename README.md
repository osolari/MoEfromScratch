# MoE Models from Scratch

Follow a token from its first dense feed-forward layer through routing, expert capacity, training and cached generation. The book has twelve chapters. Each chapter has six runnable reader programs, a guide, exercises and tests. The models run on a CPU. The corpus, frozen weights and reference measurements are included.

**C031 is ready for local review.** [Read the validation report](reports/C031/README.md) for the corrections to the experiments, numerical methods and reader programs. [C029](reports/C029/README.md) remains the last published edition.

## Run a chapter

Start in a Conda shell at the repository root. The first installation needs network access. Chapter runs work offline.

```bash
bash setup_env.sh
conda activate moefs
python book/saim/tools/run_chapter.py 1
```

Replace `1` with any number through `12`. Open the chapter’s [guide](book/saim/README_COMPANION_CODE.md) to follow individual steps. Each run has a new directory under `book/saim/runs/` with its command logs and `summary.json`. To use another location, pass `--output-dir` with a new or empty directory.

The installer creates or reuses a Python 3.12 environment, installs the pinned CPU dependencies and the editable supplementary package, checks package consistency and runs a forward and backward pass. For an isolated installation, use `bash setup_env.sh --prefix "$PWD/build/independent/moefs"` and activate that prefix. The [installation report](reports/C029/chapters/README.md) gives the tested versions and platform.

## Choose a task

Run these commands with `moefs` active at the repository root.

| Task | Command |
| --- | --- |
| Run the twelve readers and compare all 96 transcripts | `python scripts/verify_chapters.py --jobs 3` |
| Run the supplementary, cross-chapter and publication tests | `python -m pytest -q` |
| Check the worked examples and deliberately faulty copies | `python scripts/verify_numerics.py --mutations` |
| Repeat the experiments and compare the measured results | `python scripts/reproduce_experiments.py` |
| Regenerate all 29 plots from the saved records | `python scripts/reproduce_experiments.py --plots-only` |
| Verify all chapter sources and listing mirrors | `python book/saim/tools/sync_listings.py` |
| Verify the manuscript and quantitative references | `python scripts/check_book.py` |
| Compile two clean copies and compare both PDFs | `python scripts/build_book.py --verify` |
| Preview the proposed Overleaf revision offline | `scripts/overleaf_sync.sh push saim --dry-run` |

The PDF build requires TeX Live with pdfLaTeX, BibTeX, TikZ and the SAIM package dependencies. TeX Live 2024 was used for this review. Make sure `pdflatex` and `bibtex` are on the path. The build prints its output directory. Open `first/pdf/main.pdf` and `first/pdf/schematics.pdf` there. Use `python scripts/chapter_excerpt.py path/to/main.pdf 12` to extract a chapter with its answers. Keep the full PDF in place for links to other chapters.

## Find the source

| Path | Role |
| --- | --- |
| [book/saim/latex_book_skeleton](book/saim/latex_book_skeleton/README.md) | The manuscript. Start at `main.tex` or `schematics.tex`. Each figure, table, equation and listing has its own wrapper. |
| [book/saim](book/saim/README_COMPANION_CODE.md) | The companion root. Each `chNN/01_main-chapter-code/` contains six `step_*.py` files, experiments, solutions and tests. |
| [book/saim/tools](book/saim/tools) | Shared runners, comparison programs, independent scalar audits, plot generators and listing synchronization. |
| [book/saim/reference](book/saim/reference) | Datasets, full-precision records and frozen checkpoints. Generated runs go elsewhere. |
| [book/saim/section_data](book/saim/section_data) | Section paths, listing ranges, historical approvals and schematic register. |
| [scripts](scripts) | Repository-wide builds, verification, experiment reproduction and publication. |
| [src/moe_from_scratch](src/moe_from_scratch), [examples](examples), [tests](tests) | Supplementary labs for Chapters 1–3, lab tests and repository checks. The labs use their own teaching models and corpus. Use the companion for published numbers. |
| [history](history), [reports](reports/C031/README.md) | Preserved draft patches, review evidence and change inventories. |

Read [AGENTS.md](AGENTS.md) for the editing sequence, [experiments](docs/guides/experiments.md) for reproducibility and [the publication guide](docs/guides/overleaf_runbook.md) for Overleaf. [Book status](BOOK_STATUS.md) records the current review boundary.
