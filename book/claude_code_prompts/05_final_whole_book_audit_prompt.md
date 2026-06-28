# Prompt 05 — Final whole-book production audit

Use after all chapters are drafted and merged.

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

Do NOT compile LaTeX. Do not make broad rewrites unless they address a concrete issue.
```
