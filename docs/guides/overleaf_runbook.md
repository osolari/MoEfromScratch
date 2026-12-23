# Publishing the SAIM edition

The single [registry entry](../../book/overleaf-projects.tsv) maps `saim` to `book/saim/latex_book_skeleton/` in this repository and the root of [the Overleaf project](https://www.overleaf.com/project/6b2c3c58323f9be3dbaff176). The independent clone at `.overleaf/saim/` tracks Overleaf’s `main`. Select `main.tex` with pdfLaTeX in the editor. Use `schematics.tex` for the guide and return the editor to `main.tex`. Git cannot inspect the editor preference.

## Offline review

Activate `moefs`. Use a TeX Live installation on the path and have Git and rsync available. The following commands use the last fetched mirror. They leave the mirror, the book and both remotes unchanged.

```bash
scripts/overleaf_sync.sh list
scripts/overleaf_sync.sh compare saim
scripts/overleaf_sync.sh push saim --dry-run
```

The comparison checks the target and source inventory. The dry run also validates the book and numerical records, compiles both documents from clean sources, checks references and navigation, and tests the actual copy on a disposable mirror. Every line marked A, M or D is a proposed addition, modification or deletion on Overleaf. Review deletions individually.

For C029 the dependency list consists of the files recorded as inputs by pdfLaTeX, the BibTeX database and `latexmkrc`. It includes the 72 printed Python programs and all 96 input transcripts. Build logs, code that is never typeset, helper modules, planning documents, authoring indexes, archived drafts, checkpoints and experiments stay local. The 12 formatter mirrors remain in GitHub for source checking. The publication check compares content hashes after rsync. Global log exclusions never select the payload.

## Check incoming edits

Network operations use the existing Git credential helper. Keep credentials out of the registry, commands and logs. On a new checkout use `scripts/overleaf_sync.sh init saim` once. The network commands need `timeout` or `gtimeout`.

1. Use `scripts/overleaf_sync.sh status saim` to refresh the remote-tracking branch. The working mirror stays at its previous commit.
2. Inspect `git -C .overleaf/saim diff HEAD origin/main` and `scripts/overleaf_sync.sh pull saim --dry-run`. A preview uses the last fetch.
3. When the incoming revision is understood and the source tree is clean, `scripts/overleaf_sync.sh pull saim` applies changed manuscript files only. It refuses conflicts, deletions, divergent revisions and out-of-scope inputs. Reconcile those individually. Inspect Git status and rerun all checks afterward.

## After author approval only

C029 has no approval to publish. For an approved future revision, verify the PDF and the file preview against the intended clean repository commit. Check for incoming edits, run the dry run again and review every change. Only then use `scripts/overleaf_sync.sh push saim -m "Publish the reviewed SAIM edition"` and read the confirmation. The script checks the remote head, validates and compiles the source, compares the disposable transfer, verifies the staged and committed mirror trees, then uses a normal push and reads back the remote head. It never pushes the repository’s GitHub branch.

Afterward, run status and compare again. Expect zero additions, modifications and deletions. Inspect a clean Overleaf compile. If anything fails, see [troubleshooting](overleaf_troubleshooting.md).
