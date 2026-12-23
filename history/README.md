# Earlier draft and local changes

Commit `9c3d24e45a014f5e439e24775cf236b4dc24da97` contains the prior scaffold, planning material, generated-site tooling, old authoring aids and the accepted SAIM source. Git history preserves these originals.

[pre-C029-draft.patch](pre-C029-draft.patch) contains the full-index diff of the 44 TeX and 13 Markdown files that were modified before consolidation. The [file ledger](../reports/C029/pending-edits.csv) contains both SHA-256 digests, the disposition and the current source for each. [pre-C029-local-tools.patch](pre-C029-local-tools.patch) preserves the three previously untracked setup, audit and compilation helpers as they existed before C029.

To inspect the earlier work, extract it into an unused directory outside the active book. Run these commands at the repository root. The patches apply only to the extracted files.

```bash
mkdir -p build
draft=$(mktemp -d "$PWD/build/history.XXXXXX")
git archive 9c3d24e -- book/latex_book_skeleton | tar -x -C "$draft"
git apply --directory="${draft#"$PWD"/}" history/pre-C029-draft.patch
git apply --directory="${draft#"$PWD"/}" history/pre-C029-local-tools.patch
```

The resulting book is an earlier draft. It is outside the Overleaf registry. Its model sizes, notation and inline code excerpts differ from the SAIM edition.
