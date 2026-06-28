# MoE Models from Scratch — Claude Code Memory

We are developing a LaTeX-first technical book: *MoE Models from Scratch*. The companion runnable code is the `moe_from_scratch` Python package at `src/moe_from_scratch/`, with per-chapter demos in `examples/chXX/` and tests in `tests/chXX/`.

## Source of truth

Use these files as the canonical planning artifacts:

- `book/latex_book_skeleton/main.tex`
- `book/planning_guides/latex_artifact_contract.md`
- `book/planning_guides/visual_theme_contract.md`
- `book/planning_guides/proofread_checklist.md`
- `book/section_data/section_brief_index.csv`
- `book/section_development_briefs/`
- `.claude/skills/moe-models-from-scratch-developer/SKILL.md`

## Non-negotiable rules

- Work one section at a time unless explicitly asked to do a chapter-level integration pass.
- Keep section prose in `book/latex_book_skeleton/chapters/chXX/sections/*.tex`.
- Do not inline `figure`, `table`, `lstlisting`, or equation environments inside section prose.
- Every artifact must be included through `\input{...}` (paths are LaTeX-relative to `book/latex_book_skeleton/`).
- Figure, table, listing, and equation wrappers must remain standalone `.tex` files.
- TikZ is used for mechanism diagrams.
- Generated PDF assets are used only for plots, diagnostics, or dashboards.
- Preserve the MiniDeepSeekMoE invariant: router bias affects expert selection only; final combine weights use unbiased selected scores.
- Follow the teaching flow: problem opening -> visual anchor -> tensor/math mechanics -> implementation listing -> diagnostic -> bridge.
- Companion code lives in the `moe_from_scratch` package at `src/moe_from_scratch/chXX/`; runnable demos in `examples/chXX/`; tests in `tests/chXX/`. Promote shared utilities to `src/moe_from_scratch/common/` only after at least two chapters reuse them.

## Validation commands

After editing a section, run from repo root:

```bash
python .claude/skills/moe-models-from-scratch-developer/scripts/validate_section_package.py \
  --book-root book \
  --section-index book/section_data/section_brief_index.csv \
  --section <SECTION_NUMBER>
```

Then compile the book:

```bash
cd book/latex_book_skeleton
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

If `latexmk` is unavailable, use `pdflatex` twice.

## Reporting

At the end of each task, report:

- files changed
- validation command and result
- LaTeX compile command and result
- unresolved issues, if any
