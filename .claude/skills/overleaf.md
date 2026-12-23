# Overleaf sync for MoE Models from Scratch

Use [the runbook](../../docs/guides/overleaf_runbook.md). Run commands from the
repo root. The target is `saim` in `book/overleaf-projects.tsv`.
Edit `book/saim/latex_book_skeleton/`. Treat `.overleaf/saim/` as a
separate Git clone. Keep credentials out of files, arguments and chat.

1. Run `scripts/overleaf_sync.sh doctor`. Use `scripts/overleaf_sync.sh init saim`
   if the mirror is missing.
2. Run `scripts/overleaf_sync.sh status saim` to fetch and
   `scripts/overleaf_sync.sh compare saim` to review the last fetch.
3. Before publishing, run `scripts/overleaf_sync.sh push saim --dry-run`.
   A push replaces differing files and deletes remote-only files. Resolve unexpected
   differences first. Publish only when requested.
4. Before importing edits, use `scripts/overleaf_sync.sh pull saim --dry-run`.
   Preserve local work. Review Git status and diffs after the pull. Check the 96
   transcripts and verify source listings with `python book/saim/tools/sync_listings.py`.

For failures, see [troubleshooting](../../docs/guides/overleaf_troubleshooting.md).
