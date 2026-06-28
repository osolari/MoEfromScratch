# HOWTOEDIT.md — Editing *MoE Models from Scratch* with Claude Code

This file explains the section-by-section production workflow. Claude Code is used as a book-production agent, one section at a time. Each section is delivered as a `.tex` (production) AND a co-located `.md` (readable companion). LaTeX is NOT compiled here — the build host has no TeX toolchain. The `.md` is how you read the book locally; the `.tex` is for eventual publishing.

```text
one section brief
→ section draft: NN-section.tex + NN-section.md (co-located, in sync)
→ artifact wrappers completed (figure/table/listing/equation .tex)
→ companion code updated (src/moe_from_scratch/chXX/, examples/chXX/, tests/chXX/)
→ validator passes
→ pytest tests/chXX/ passes
→ section_status.md updated (both mirrors)
→ commit
→ next section
```

## 1. Repository layout

```text
book/             LaTeX skeleton, section briefs, planning guides, section
                  index, session starters, Claude Code prompts.
src/              Python package moe_from_scratch (chapter-first subpackages).
examples/         Runnable per-chapter demos and diagnostic scripts.
tests/            Per-chapter test suite.
reference/        Background planning: chapter packets, chapter plans, overall
                  plan, model selection, style extraction, phase1 source.
.claude/skills/   Installed Claude Code skill.
_archive/         Phase-7 scaffolding, validation logs (gitignored).
pyproject.toml    Package metadata; install with `pip install -e .`.
CLAUDE.md         Claude Code memory.
HOWTOEDIT.md      This file.
README.md         Top-level entry point.
```

Install the companion code package once:

```bash
pip install -e ".[dev]"
```

The skill is already installed at `.claude/skills/moe-models-from-scratch-developer/` and `CLAUDE.md` is at the repo root. Start Claude Code from the repo root:

```bash
claude
```

## 2. The editing loop

For every section:

1. Pick one section from `book/section_data/section_brief_index.csv`.
2. Open a fresh Claude Code session (or continue the current chapter session).
3. Paste the section-development prompt from `book/claude_code_prompts/02_section_development_prompt.md`, substituting the section number and brief path.
4. Let Claude Code edit only the target section file and its planned artifact wrappers, plus the companion code under `src/moe_from_scratch/chXX/`, `examples/chXX/`, and `tests/chXX/`.
5. Require it to run the validator and compile the book.
6. Review the diff yourself.
7. Commit only when the section compiles and the prose/artifacts are acceptable.

Recommended commit pattern:

```bash
git status
git diff --stat
git diff
git add book/latex_book_skeleton src/moe_from_scratch/chXX examples/chXX tests/chXX
git commit -m "Draft section 03.02 router scores and tensor shapes"
```

## 3. What you should not ask Claude Code to do

Avoid prompts like these:

```text
Write the whole book.
Finish all chapters.
Make it better.
Expand every section.
Rewrite the LaTeX skeleton.
Ignore the planned artifact structure.
```

Those prompts are too broad. They encourage drift, repeated explanations, broken artifact paths, and inconsistent notation.

## 4. What Claude Code should do

Claude Code should:

- read the relevant section brief before editing;
- edit only the target section, its planned wrappers, and the section's code path;
- produce BOTH the section `.tex` and a co-located `.md` companion that stay in sync;
- keep `figure`, `table`, `lstlisting`, and equation environments out of `.tex` section prose;
- include artifacts only with `\input{...}` in the `.tex`;
- inline equations (`$$...$$`), tables, and listings in the `.md`; use short callouts for figures;
- keep wrappers standalone;
- preserve `[H]` float placement for planned teaching figures/tables;
- use TikZ for mechanism diagrams in `.tex` only;
- use generated PDF assets only for plots, dashboards, and diagnostics;
- NEVER attempt to run `latexmk` or `pdflatex`;
- preserve the MiniDeepSeekMoE invariant:

```text
router bias affects expert selection only;
final combine weights are computed from unbiased selected scores.
```

## 5. First Claude Code prompt (protocol read-through)

Use this first, before any edits:

```text
/moe-models-from-scratch-developer

Do not edit files yet.

Inspect the project structure and read these files:

- README.md
- HOWTOEDIT.md
- book/latex_book_skeleton/main.tex
- book/planning_guides/latex_artifact_contract.md
- book/planning_guides/markdown_companion_contract.md
- book/planning_guides/cohesion_rules.md
- book/planning_guides/visual_theme_contract.md
- book/planning_guides/proofread_checklist.md
- book/section_data/section_brief_index.csv
- .claude/skills/moe-models-from-scratch-developer/SKILL.md

Then report:

1. the book production workflow,
2. the exact validation commands you will use,
3. the section-by-section development protocol,
4. any missing tools or environment issues.

Do not make changes until I approve the protocol.
```

Same prompt is saved at `book/claude_code_prompts/01_setup_and_protocol_prompt.md`.

## 6. Section-development prompt

Use this template for each section:

```text
/moe-models-from-scratch-developer

Develop Section <SECTION_NUMBER> only.

Target brief:
book/section_development_briefs/chXX/NN-section-slug.md

Target section files (BOTH must be produced and kept in sync):
book/latex_book_skeleton/chapters/chXX/sections/NN-section-slug.tex   (production)
book/latex_book_skeleton/chapters/chXX/sections/NN-section-slug.md    (readable companion)

Companion code paths:
src/moe_from_scratch/chXX/   (library modules)
examples/chXX/                (runnable demo / diagnostic script)
tests/chXX/                   (shape, gradient, equivalence tests)

Instructions:

1. Read the section brief completely. Read book/planning_guides/markdown_companion_contract.md before writing the `.md`.
2. Read the relevant chapter packet under reference/chapter_packets/ if needed.
3. Edit ONLY: the target `.tex`, the co-located `.md`, the planned artifact wrappers named in the brief, and the companion code under src/moe_from_scratch/chXX/, examples/chXX/, tests/chXX/.
4. In the `.tex`: keep figure/table/listing/equation environments out of section prose; include artifacts only with `\input{...}` lines.
5. In the `.md`: inline equations (`$$...$$`), tables (GitHub markdown), and listings (fenced code blocks). Use short callouts for figures ("Figure X.Y — ... Rendered via TikZ in the PDF version.").
6. Implement the planned TikZ figure/table/equation/listing placeholders as real teaching artifacts in the `.tex` wrappers.
7. Preserve the visual theme and color map from the planning guide.
8. The companion code must match the listing wrapper; the example in examples/chXX/ must produce the section's diagnostic; tests/chXX/ must cover shape/gradient/equivalence as applicable.
9. Run the section validator for section <SECTION_NUMBER>.
10. Run `pytest tests/chXX/ -q`.
11. Do NOT run latexmk or pdflatex.
12. Report changed files and paste the validator + pytest evidence.

Do not edit any other section.
```

Saved as `book/claude_code_prompts/02_section_development_prompt.md`.

## 7. Chapter integration pass

After all six sections of a chapter are drafted and committed:

```text
/moe-models-from-scratch-developer

Perform a Chapter <CHAPTER_NUMBER> integration pass.

Scope:

- book/latex_book_skeleton/chapters/chXX/chapter.tex
- book/latex_book_skeleton/chapters/chXX/sections/*.tex
- book/latex_book_skeleton/figures/chXX/*.tex
- book/latex_book_skeleton/tables/chXX/*.tex
- book/latex_book_skeleton/listings/chXX/*.tex
- book/latex_book_skeleton/equations/chXX/*.tex
- src/moe_from_scratch/chXX/
- examples/chXX/
- tests/chXX/

Tasks:

1. Do not introduce new planned artifacts unless necessary.
2. Smooth transitions between sections.
3. Remove repeated explanations.
4. Check that notation is introduced before use.
5. Check that every figure/table/listing/equation is referenced in prose.
6. Check that diagnostics are falsifiable and example scripts in examples/chXX/ produce them.
7. Preserve every `\input{...}` artifact pattern.
8. Compile the book.
9. Report changed files and remaining issues.

Do not rewrite the chapter from scratch.
```

Saved as `book/claude_code_prompts/03_chapter_integration_prompt.md`.

## 8. Technical review pass

Use a separate Claude Code session or a clean worktree for review:

```text
/moe-models-from-scratch-developer

Review Chapter <CHAPTER_NUMBER> as a technical editor.

Do not edit files first.

Check for:

1. mathematical inaccuracies,
2. missing tensor shapes,
3. incorrect routing terminology,
4. broken MiniDeepSeekMoE invariants,
5. artifact/prose mismatch,
6. weak or unfalsifiable diagnostics,
7. `.md` and `.tex` drift within the same section,
8. places where prose drifts into survey mode instead of from-scratch build mode,
9. companion code under src/moe_from_scratch/chXX/, examples/chXX/, or tests/chXX/ that does not match the section's listing or diagnostic.

Return a concrete issue list with file paths and recommended fixes.

After I approve the fixes, apply them and re-run validator + pytest.
```

Saved as `book/claude_code_prompts/04_chapter_review_prompt.md`.

## 9. Safe parallel work

Parallelize by chapter, not by section inside the same chapter and not by shared files.

```bash
git worktree add ../moe-ch03 ch03-draft
cd ../moe-ch03
claude
```

Ask that session to work only on Chapter 3. Do not let multiple Claude Code sessions edit `main.tex`, shared style files, or the same chapter at the same time.

## 10. Final whole-book audit

After all chapter branches are merged:

```text
/moe-models-from-scratch-developer

Perform the final whole-book production audit.

Scope:
book/latex_book_skeleton/
src/moe_from_scratch/
examples/
tests/

Tasks:

1. Run the section validator over every section.
2. Check all `.tex` section files for raw figure/table/listing/equation environments.
3. Check that every section has BOTH a `.tex` and a co-located `.md`, and they are in sync.
4. Check that all planned artifact wrappers exist and have a caption and label where appropriate.
5. Check that TikZ figures follow the visual theme.
6. Check that all MiniDeepSeekMoE invariants are preserved.
7. Check that Chapter 9 never uses router bias to compute final combine weights.
8. Check notation consistency across chapters (both `.tex` and `.md`).
9. Check code listing consistency between book listings, `src/moe_from_scratch/`, and `examples/`.
10. Run the full test suite (`pytest -q`).
11. Produce a final punch list before making edits.

Do not run latexmk/pdflatex. Do not make broad rewrites unless they address a concrete issue.
```

Saved as `book/claude_code_prompts/05_final_whole_book_audit_prompt.md`.

## 11. Required validation commands

Run from the repo root.

Section validator (structural check, no LaTeX compile):

```bash
python .claude/skills/moe-models-from-scratch-developer/scripts/validate_section_package.py \
  --book-root book \
  --section-index book/section_data/section_brief_index.csv \
  --section <SECTION_NUMBER>
```

Section tests:

```bash
pytest tests/chXX/ -q
```

We do NOT compile LaTeX here. The `.md` companion is the local reading format; another machine will compile the `.tex` when publishing.

## 12. Acceptance checklist before committing

Before committing a section, check:

- the section did not edit unrelated chapters;
- BOTH `.tex` and `.md` exist for the section and are in sync;
- `.tex` section prose contains only prose plus planned `\input{...}` lines;
- `.md` companion inlines equations / tables / listings and uses callouts for figures;
- artifact wrappers are standalone (their structure is preserved, even though they are not compiled here);
- every figure/table/listing/equation is referenced in both prose files;
- the diagnostic is concrete and falsifiable;
- the example in `examples/chXX/` produces the diagnostic and tests in `tests/chXX/` pass;
- the section status tracker (`book/section_data/section_status.md` and the mirror under `.claude/skills/`) is updated with the new status line and totals;
- all tensor shapes are defined before use;
- router-bias behavior is correct;
- the Git diff is small enough to review.

## 13. Suggested section order

Draft in chapter order unless there is a strong reason not to:

```text
Chapter 1 → Chapter 2 → ... → Chapter 12
```

Within each chapter, draft sections 1 through 6, then run the chapter integration pass.

## 14. Emergency recovery

If Claude Code makes a broad or messy edit:

```bash
git status
git diff --stat
git restore <bad-file>
# or abandon all uncommitted changes:
git restore .
```

Then restart with a narrower prompt that names exactly one section file and its planned wrappers.
