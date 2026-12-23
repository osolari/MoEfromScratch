# MoE Models from Scratch

The recovered [C027 reading edition](book/saim/latex_book_skeleton/main.tex)
is under `book/saim/`. See the [source instructions](book/saim/latex_book_skeleton/README.md)
and [companion programs](book/saim/README_COMPANION_CODE.md).
The [C028 review](book/saim/C028_REVIEW.md) documents later changes. It is
not an updated source archive. The earlier section drafts, Markdown site and
`src/moe_from_scratch/` implementation remain available separately.

## Earlier development workflow

A LaTeX-first technical book on Mixture-of-Experts models, developed section by section with Claude Code as a production agent. Every section is delivered as a `.tex` (production) and a co-located `.md` (readable companion); LaTeX is compiled only at publish time, not during the dev loop. The companion `moe_from_scratch` Python package holds the runnable PyTorch implementation.

## Repository layout

```text
book/             SAIM edition under saim/. Earlier drafts include the LaTeX skeleton, section briefs, planning guides,
                  section index, session starters, and Claude Code prompts.
src/              Python package moe_from_scratch (chapter-first subpackages).
examples/         Runnable per-chapter demos and diagnostic scripts.
tests/            Per-chapter test suite (shape, gradient, equivalence checks).
reference/        Background planning material: chapter packets, plans, model
                  selection, style extraction, Phase 1 source extracts.
tools/            Repo helpers (chapter.md generator, docs serve/deploy).
scripts/          Overleaf sync for the LaTeX book.
docs/guides/      Overleaf setup, review and recovery instructions.
.claude/skills/   Installed Claude Code skill (moe-models-from-scratch-developer).
_archive/         Phase-7 scaffolding, validation logs, zips (gitignored).
mkdocs.yml        MkDocs site configuration (Material theme + MathJax).
pyproject.toml    Package metadata; install with `pip install -e .`.
HOWTOEDIT.md      Section-by-section development workflow.
CLAUDE.md         Claude Code memory for this repo.
```

## Quick start

```bash
pip install -e ".[dev]"                                         # one-time
claude                                                          # from repo root
```

Then follow `HOWTOEDIT.md` for the section-by-section loop. Begin with `book/claude_code_prompts/01_setup_and_protocol_prompt.md`.

## What the book builds

The book develops `MiniDeepSeekMoE-16x2` from scratch over 12 chapters. The MoE invariant preserved throughout:

```text
router bias affects expert selection only;
final combine weights are computed from unbiased selected scores.
```

## Validation

```bash
# structural check over all 72 section packages
python .claude/skills/moe-models-from-scratch-developer/scripts/validate_section_package.py \
  --book-root book \
  --section-index book/section_data/section_brief_index.csv

# section tests
pytest tests/ -q
```

LaTeX is NOT compiled in this loop. The `.md` companion is the local reading format.

## Review the book on Overleaf

The [Overleaf project](https://www.overleaf.com/project/6b2c3c58323f9be3dbaff176)
is mapped locally to `book/saim/latex_book_skeleton/`. Select `main.tex`
and pdfLaTeX for the book. Sync is manual. Check the remote against the
local edition before any transfer. An empty comparison alone does not
establish that a manuscript is complete.

```bash
scripts/overleaf_sync.sh init saim     # once per checkout
scripts/overleaf_sync.sh status saim   # fetch remote changes
scripts/overleaf_sync.sh compare saim  # review differences
```

Follow the [sync guide](docs/guides/overleaf_runbook.md) before pushing or pulling.
**A push deletes files found only on Overleaf.** A pull can overwrite local edits.

## Read the book

The Markdown companions render as a MkDocs Material site, deployed to GitHub Pages.

**Live site:** [osolari.github.io/MoEfromScratch](https://osolari.github.io/MoEfromScratch/)

```bash
# install docs deps
pip install -e ".[docs]"

# local preview at http://127.0.0.1:8000/
./tools/serve_docs.sh

# build the static site into ./site/
python -m mkdocs build

# publish: build and force-push to the gh-pages branch of origin
./tools/deploy_docs.sh
```

The MkDocs config (`mkdocs.yml`) treats `book/latex_book_skeleton/chapters/` as the docs root and renders every `chapter.md` + section `.md`. Math is rendered with MathJax 3 via `pymdownx.arithmatex` (so `$...$` and `$$...$$` work directly).
