# Prompt 02 — Develop one section

Each section produces TWO co-located files: a `.tex` (production) and a `.md` (readable companion). LaTeX is NOT compiled here.

Replace `<SECTION_NUMBER>`, `<brief path>`, `<target tex>`, `<target md>`, and `<chapter>` (e.g. `ch03`) before pasting into Claude Code.

```text
/moe-models-from-scratch-developer

Develop Section <SECTION_NUMBER> only.

Target brief:
<brief path>

Target section files (BOTH must be produced and kept in sync):
<target tex>     (production LaTeX)
<target md>      (readable Markdown companion)

Companion code paths:
src/moe_from_scratch/<chapter>/   (library modules)
examples/<chapter>/                (runnable demo / diagnostic script)
tests/<chapter>/                   (shape, gradient, equivalence tests)

Instructions:

1. Read the section brief completely.
2. Read book/planning_guides/markdown_companion_contract.md before writing the `.md`.
3. Read book/planning_guides/cohesion_rules.md and apply rules C1-C15 (back-reference in opening, figure/table prose pairing, notation inheritance, mini-example continuity, specific-number diagnostic, etc.).
4. Read the relevant chapter packet under reference/chapter_packets/<chapter>.md if needed.
5. Edit ONLY: the target `.tex`, the target `.md`, the planned artifact wrappers named in the brief, and the companion code under src/moe_from_scratch/<chapter>/, examples/<chapter>/, tests/<chapter>/.
6. In the `.tex`: keep figure/table/listing/equation environments out of section prose; include artifacts only via `\input{...}`.
7. In the `.md`: inline equations as `$$...$$`, tables as Markdown tables, listings as fenced code blocks (with language tag); use short callouts for figures ("Figure X.Y — ... Rendered via TikZ in the PDF version.").
8. Implement the planned TikZ figure/table/equation/listing placeholders as real teaching artifacts in the `.tex` wrappers.
9. Preserve the visual theme and color map from the planning guide.
10. The companion code must match the listing wrapper; the example script must produce the section's diagnostic; tests must cover shape/gradient/equivalence as applicable.
11. Run the section validator for section <SECTION_NUMBER>.
12. Run `pytest tests/<chapter>/ -q`.
13. Do NOT run latexmk or pdflatex; the host has no TeX toolchain.
14. Update BOTH `.claude/skills/moe-models-from-scratch-developer/references/section-status.md` and `book/section_data/section_status.md` (they are mirrors): tick the checkbox for this section, append `tex ✓ · md ✓ · code ✓ · tests N/M · validator ✓ · commit <short-sha> (YYYY-MM-DD)`, and bump the totals table at the bottom.
15. Report changed files and paste the validator + pytest evidence.

Do not edit any other section.
```

Example for Section 3.2:

```text
/moe-models-from-scratch-developer

Develop Section 3.2 only.

Target brief:
book/section_development_briefs/ch03/02-router-scores-and-tensor-shapes.md

Target section files:
book/latex_book_skeleton/chapters/ch03/sections/02-router-scores-and-tensor-shapes.tex
book/latex_book_skeleton/chapters/ch03/sections/02-router-scores-and-tensor-shapes.md

Companion code paths:
src/moe_from_scratch/ch03/
examples/ch03/
tests/ch03/

Instructions:

1. Read the section brief completely.
2. Read book/planning_guides/markdown_companion_contract.md.
3. Read reference/chapter_packets/ch03.md.
4. Edit ONLY the `.tex`, the `.md`, the planned wrappers, and code under src/moe_from_scratch/ch03/, examples/ch03/, tests/ch03/.
5. In the `.tex`: artifacts via `\input{...}` only.
6. In the `.md`: inline equations, tables, listings; figure callouts only.
7. Implement the TikZ figure / table / equation / listing wrappers.
8. Preserve theme.
9. Code matches listings; example produces diagnostic; tests cover shapes.
10. Run section validator for 3.2.
11. Run `pytest tests/ch03/ -q`.
12. No latexmk / pdflatex.
13. Update both section_status.md mirrors with the new status line for 3.2.
14. Report changes and evidence.

Do not edit any other section.
```
