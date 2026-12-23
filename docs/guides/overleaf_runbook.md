# Sync the book with Overleaf

The [Overleaf project](https://www.overleaf.com/project/6b2c3c58323f9be3dbaff176)
uses `main.tex` as its main document. Edit in `book/saim/latex_book_skeleton/` and use
Overleaf for review and compilation. Sync runs only when requested.

## Connect a new checkout

Run from the repository root with Bash, Git, rsync, awk, tar and `timeout` or
`gtimeout` available. On macOS, Homebrew's `coreutils` provides `gtimeout`.

```bash
scripts/overleaf_sync.sh doctor
scripts/overleaf_sync.sh init saim
scripts/overleaf_sync.sh status saim
scripts/overleaf_sync.sh compare saim
```

`init` clones the registered project into `.overleaf/saim/` and
leaves the book and the repository's Git remotes alone. Git handles authentication.
If prompted, enter the Overleaf Git token at Git's password prompt. Keep tokens
out of the registry, remote URL, command arguments and chat.

The three fields in [the registry](../../book/overleaf-projects.tsv) are the
directory name under `book/`, the project ID and the subpath. The subpath is
`latex_book_skeleton` because `main.tex`, `chapters/`, `styles/`, `equations/`, `figures/`,
`listings/` and `tables/` belong at the project root. No shell profile change
is needed.

## Review before every push

```bash
scripts/overleaf_sync.sh status saim
scripts/overleaf_sync.sh compare saim
scripts/overleaf_sync.sh push saim --dry-run
```

`status` fetches the remote branch. `compare` works offline against the last
fetched version. Check all three groups before publishing.

| Group | Effect of a push |
| --- | --- |
| Only on Overleaf | Deletes those paths after confirmation |
| Only local | Adds those files |
| Content differs | Replaces the remote version with the local version |

If both sides have edits, inspect each difference and preserve any work you
need before choosing a direction. For example, after `status` you can inspect
the fetched main document with
`git -C .overleaf/saim show '@{upstream}:main.tex'`.
A large number of unexpected deletions is a reason to stop and check the mapping.

Once the preview matches the intended changes, publish and verify.

```bash
scripts/overleaf_sync.sh push saim -m "Update the book manuscript"
scripts/overleaf_sync.sh status saim
scripts/overleaf_sync.sh compare saim
```

A push copies the current working files, including uncommitted and untracked
files that pass the filters. It fetches again and stops if Overleaf has new
commits. It commits only inside the mirror. Expect zero differences after sync.

## Bring back collaborator edits

```bash
scripts/overleaf_sync.sh status saim
scripts/overleaf_sync.sh compare saim
scripts/overleaf_sync.sh pull saim --dry-run
git status --short -- book/saim/latex_book_skeleton
```

A pull overwrites differing files even when the local version is already
committed. Review the preview first. Commit or stash local edits and save any
untracked work. The preview leaves the book and mirror branch untouched.

```bash
scripts/overleaf_sync.sh pull saim
git status --short -- book/saim/latex_book_skeleton
git diff -- book/saim/latex_book_skeleton
```

A pull keeps local-only files. Review any remote deletions manually or the
next push may restore them. Check the [SAIM source instructions](../../book/saim/latex_book_skeleton/README.md)
and run `python book/saim/tools/sync_listings.py` to check companion alignment.
The old Markdown site belongs to the earlier draft.

## What transfers

The project root is `book/saim/latex_book_skeleton/`. The registry excludes
the earlier `book/latex_book_skeleton/` tree. The kit excludes Git metadata,
archives and ordinary build products. The 96 files under `shared/outputs/`
are transcripts used by the book. Both Git and rsync must include their
`.log` files. Verify the local and mirror counts after a sync.

```bash
git ls-files 'book/saim/latex_book_skeleton/shared/outputs/*.log' | wc -l
git -C .overleaf/saim ls-files 'shared/outputs/*.log' | wc -l
```

Use `main.tex` and pdfLaTeX for the reading edition. The separate
`schematics.tex` builds the visual guide and `full-draft.tex` includes
planning material. The reader scripts, results and chapter runners live
outside the Overleaf root under `book/saim/`.

See [troubleshooting](overleaf_troubleshooting.md) for recovery steps.
