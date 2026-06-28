# Separate-session workflow

Use this process when developing a single section in a new chat session.

1. Open the relevant file in `book/section_development_briefs/chXX/`.
2. Use the `Separate-chat handoff prompt` at the bottom of that brief.
3. Edit BOTH the section `.tex` file and its co-located `.md` companion, plus the four artifact wrappers only.
4. Develop the matching code under `src/moe_from_scratch/chXX/`, `examples/chXX/`, and `tests/chXX/` as named in the brief.
5. Keep the artifact paths and labels stable.
6. Run the local smoke diagnostic via the example script under `examples/chXX/` and the relevant tests under `tests/chXX/`. Do NOT compile LaTeX — this environment has no TeX toolchain.
7. Proofread against the acceptance checklist and the Markdown companion contract before moving to another section.

## Float placement rule (Phase 7)

Keep `\usepackage{float}` and `\usepackage[section]{placeins}` active in `book/latex_book_skeleton/main.tex`. Planned teaching figures and tables should default to `[H]` placement inside their standalone wrappers so artifacts stay with the section that introduces them. If a developed section contains unusual float pressure, add an explicit `\FloatBarrier` at the end of that section after the final artifact discussion.

These directives still belong in the `.tex` even though we do not compile here; another machine will compile when the book is published.
