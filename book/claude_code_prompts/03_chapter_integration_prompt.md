# Prompt 03 — Chapter integration pass

Use after all six sections of a chapter are drafted and committed.

```text
/moe-models-from-scratch-developer

Perform a Chapter <CHAPTER_NUMBER> integration pass.

Scope:

- book/latex_book_skeleton/chapters/chXX/chapter.tex
- book/latex_book_skeleton/chapters/chXX/sections/*.tex
- book/latex_book_skeleton/chapters/chXX/sections/*.md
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
5. Check that every figure/table/listing/equation is referenced in prose (both `.tex` and `.md`).
6. Check that diagnostics are falsifiable and example scripts in examples/chXX/ produce them; tests/chXX/ pass.
7. Preserve every `\input{...}` artifact pattern in the `.tex` files.
8. Verify that `.md` and `.tex` are in sync per section.
9. Run the validator and `pytest tests/chXX/ -q`.
10. Do NOT compile LaTeX.
11. Report changed files and remaining issues.

Do not rewrite the chapter from scratch.
```
