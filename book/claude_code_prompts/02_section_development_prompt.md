# Prompt 02 — Develop one section

Replace `<SECTION_NUMBER>`, `<brief path>`, `<target section file>`, and `<chapter>` (e.g. `ch03`) before pasting into Claude Code.

```text
/moe-models-from-scratch-developer

Develop Section <SECTION_NUMBER> only.

Target brief:
<brief path>

Target section file:
<target section file>

Companion code paths:
src/moe_from_scratch/<chapter>/   (library modules)
examples/<chapter>/                (runnable demo / diagnostic script)
tests/<chapter>/                   (shape, gradient, equivalence tests)

Instructions:

1. Read the section brief completely.
2. Read the relevant chapter packet under reference/chapter_packets/<chapter>.md if needed.
3. Edit only the target section file, the planned artifact wrappers named in the brief, and the companion code under src/moe_from_scratch/<chapter>/, examples/<chapter>/, and tests/<chapter>/.
4. Keep figure/table/listing/equation environments out of the section prose.
5. Include artifacts only with the planned `\input{...}` lines.
6. Implement the planned TikZ figure/table/equation/listing placeholders as real teaching artifacts.
7. Preserve the visual theme and color map from the planning guide.
8. The companion code must match the listing wrapper; the example script must produce the section's diagnostic; tests must cover shape/gradient/equivalence as applicable.
9. Run the section validator for section <SECTION_NUMBER>.
10. Compile the LaTeX book.
11. Run `pytest tests/<chapter>/` to confirm the section's tests pass.
12. Report changed files and paste the validation/compile/test evidence.

Do not edit any other section.
```

Example for Section 3.2:

```text
/moe-models-from-scratch-developer

Develop Section 3.2 only.

Target brief:
book/section_development_briefs/ch03/02-router-scores-and-tensor-shapes.md

Target section file:
book/latex_book_skeleton/chapters/ch03/sections/02-router-scores-and-tensor-shapes.tex

Companion code paths:
src/moe_from_scratch/ch03/
examples/ch03/
tests/ch03/

Instructions:

1. Read the section brief completely.
2. Read the relevant chapter packet under reference/chapter_packets/ch03.md if needed.
3. Edit only the target section file, the planned artifact wrappers named in the brief, and the companion code under src/moe_from_scratch/ch03/, examples/ch03/, and tests/ch03/.
4. Keep figure/table/listing/equation environments out of the section prose.
5. Include artifacts only with the planned `\input{...}` lines.
6. Implement the planned TikZ figure/table/equation/listing placeholders as real teaching artifacts.
7. Preserve the visual theme and color map from the planning guide.
8. The companion code must match the listing wrapper; the example script must produce the section's diagnostic; tests must cover shape/gradient/equivalence as applicable.
9. Run the section validator for section 3.2.
10. Compile the LaTeX book.
11. Run `pytest tests/ch03/` to confirm the section's tests pass.
12. Report changed files and paste the validation/compile/test evidence.

Do not edit any other section.
```
