# Prompt 04 — Technical review pass

Use this in a separate Claude Code session or clean worktree.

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

After I approve the fixes, apply them and re-run the validator + pytest. Do NOT compile LaTeX.
```
