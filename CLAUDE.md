# MoE Models from Scratch — Claude Code Memory

We are developing a LaTeX-first technical book: *MoE Models from Scratch*. The companion runnable code is the `moe_from_scratch` Python package at `src/moe_from_scratch/`, with per-chapter demos in `examples/chXX/` and tests in `tests/chXX/`.

## Source of truth

Use these files as the canonical planning artifacts:

- `book/latex_book_skeleton/main.tex`
- `book/planning_guides/latex_artifact_contract.md`
- `book/planning_guides/markdown_companion_contract.md`
- `book/planning_guides/cohesion_rules.md` (cross-section / cross-chapter rules distilled from Chapter 1)
- `book/planning_guides/visual_theme_contract.md`
- `book/planning_guides/proofread_checklist.md`
- `book/section_data/section_brief_index.csv`
- `book/section_data/section_status.md` (mirrors `.claude/skills/moe-models-from-scratch-developer/references/section-status.md`)
- `book/section_development_briefs/`
- `.claude/skills/moe-models-from-scratch-developer/SKILL.md`

## Non-negotiable rules

- Work one section at a time unless explicitly asked to do a chapter-level integration pass.
- Every section produces BOTH a `.tex` (production) and a co-located `.md` (readable companion) in `book/latex_book_skeleton/chapters/chXX/sections/`. They must stay in sync. Every chapter also has a `chapter.tex` + co-located `chapter.md` wrapper; regenerate the latter with `python tools/gen_chapter_md.py --overwrite` after any change to the chapter title, `\ChapterCovers` list, or intro line.
- Do NOT run `latexmk` or `pdflatex`. The build host has no TeX toolchain; the book is not compiled in this loop.
- In the `.tex`: do not inline `figure`, `table`, `lstlisting`, or equation environments. Every artifact is included through `\input{...}` (LaTeX-relative to `book/latex_book_skeleton/`). Figure, table, listing, and equation wrappers are standalone `.tex` files.
- In the `.md`: inline everything. Equations as `$$...$$`, tables as Markdown tables, listings as fenced code blocks (with language tag matching `src/moe_from_scratch/`), figures as short callouts ("Figure X.Y — ... Rendered via TikZ in the PDF version.").
- TikZ is used for mechanism diagrams in the `.tex` only.
- Generated PDF assets are used only for plots, diagnostics, or dashboards (in the `.tex`).
- Preserve the MiniDeepSeekMoE invariant: router bias affects expert selection only; final combine weights use unbiased selected scores.
- Follow the teaching flow: problem opening -> visual anchor -> tensor/math mechanics -> implementation listing -> diagnostic -> bridge.
- Apply the cohesion rules in `book/planning_guides/cohesion_rules.md` on every section: back-reference the previous section in the opening, pair every figure/table insert with prose that names a visible feature, inherit notation rather than redefine it, carry the chapter's mini-example anchor across sections, and use specific-number diagnostics with cumulative test counts.
- Companion code lives in the `moe_from_scratch` package at `src/moe_from_scratch/chXX/`; runnable demos in `examples/chXX/`; tests in `tests/chXX/`. Promote shared utilities to `src/moe_from_scratch/common/` only after at least two chapters reuse them.

## Overleaf review

Use `scripts/overleaf_sync.sh` with the target `latex_book_skeleton` in
`book/overleaf-projects.tsv`. The local manuscript maps directly to the project
root. The ignored mirror lives in `.overleaf/latex_book_skeleton/`.

Run `status` then `compare` before every push. Review the dry run because a push
deletes remote-only files. After pulling, update the Markdown companions for
changed sections. See [the sync guide](docs/guides/overleaf_runbook.md) and
[agent instructions](.claude/skills/overleaf.md).

## Validation commands

After editing a section, run from repo root:

```bash
python .claude/skills/moe-models-from-scratch-developer/scripts/validate_section_package.py \
  --book-root book \
  --section-index book/section_data/section_brief_index.csv \
  --section <SECTION_NUMBER>
```

Then run the section's tests:

```bash
pytest tests/chXX/ -q
```

LaTeX is NOT compiled here. The `.md` companion is how we read the section locally.

## Reporting

At the end of each task, report:

- files changed (must include the section `.tex`, the co-located `.md`, the artifact wrappers, the companion code under `src/moe_from_scratch/`, `examples/`, `tests/`, and the updated `section_status.md` mirrors)
- validator result
- pytest result
- unresolved issues, if any

## Commit conventions

When committing, write only a subject line and body. Do NOT include a `Co-Authored-By: Claude ...` trailer.
