# Overleaf sync for MoE Models from Scratch

Use [the runbook](../../docs/guides/overleaf_runbook.md). Run commands from the
repo root. The target is `latex_book_skeleton` in `book/overleaf-projects.tsv`.
Edit `book/latex_book_skeleton/`. Treat `.overleaf/latex_book_skeleton/` as a
separate Git clone. Keep credentials out of files, arguments and chat.

1. Run `scripts/overleaf_sync.sh doctor`. Use `scripts/overleaf_sync.sh init latex_book_skeleton`
   if the mirror is missing.
2. Run `scripts/overleaf_sync.sh status latex_book_skeleton` to fetch and
   `scripts/overleaf_sync.sh compare latex_book_skeleton` to review the last fetch.
3. Before publishing, run `scripts/overleaf_sync.sh push latex_book_skeleton --dry-run`.
   A push replaces differing files and deletes remote-only files. Resolve unexpected
   differences first. Publish only when requested.
4. Before importing edits, use `scripts/overleaf_sync.sh pull latex_book_skeleton --dry-run`.
   Preserve local work. Review Git status and diffs after the pull. Update matching
   Markdown companions and follow the section validation workflow in CLAUDE.md.

For failures, see [troubleshooting](../../docs/guides/overleaf_troubleshooting.md).
