# Sync the book with Overleaf

The [Overleaf project](https://www.overleaf.com/project/6b2c3c58323f9be3dbaff176)
uses `main.tex` as its main document. Edit in `book/latex_book_skeleton/` and use
Overleaf for review and compilation. Sync runs only when requested.

## Connect a new checkout

Run from the repository root with Bash, Git, rsync, awk, tar and `timeout` or
`gtimeout` available. On macOS, Homebrew's `coreutils` provides `gtimeout`.

```bash
scripts/overleaf_sync.sh doctor
scripts/overleaf_sync.sh init latex_book_skeleton
scripts/overleaf_sync.sh status latex_book_skeleton
scripts/overleaf_sync.sh compare latex_book_skeleton
```

`init` clones the registered project into `.overleaf/latex_book_skeleton/` and
leaves the book and the repository's Git remotes alone. Git handles authentication.
If prompted, enter the Overleaf Git token at Git's password prompt. Keep tokens
out of the registry, remote URL, command arguments and chat.

The three fields in [the registry](../../book/overleaf-projects.tsv) are the
directory name under `book/`, the project ID and the subpath. The subpath is
`.` because `main.tex`, `chapters/`, `styles/`, `equations/`, `figures/`,
`listings/` and `tables/` belong at the project root. No shell profile change
is needed.

## Review before every push

```bash
scripts/overleaf_sync.sh status latex_book_skeleton
scripts/overleaf_sync.sh compare latex_book_skeleton
scripts/overleaf_sync.sh push latex_book_skeleton --dry-run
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
`git -C .overleaf/latex_book_skeleton show '@{upstream}:main.tex'`.
A large number of unexpected deletions is a reason to stop and check the mapping.

Once the preview matches the intended changes, publish and verify.

```bash
scripts/overleaf_sync.sh push latex_book_skeleton -m "Update the book manuscript"
scripts/overleaf_sync.sh status latex_book_skeleton
scripts/overleaf_sync.sh compare latex_book_skeleton
```

A push copies the current working files, including uncommitted and untracked
files that pass the filters. It fetches again and stops if Overleaf has new
commits. It commits only inside the mirror. Expect zero differences after sync.

## Bring back collaborator edits

```bash
scripts/overleaf_sync.sh status latex_book_skeleton
scripts/overleaf_sync.sh compare latex_book_skeleton
scripts/overleaf_sync.sh pull latex_book_skeleton --dry-run
git status --short -- book/latex_book_skeleton
```

A pull overwrites differing files even when the local version is already
committed. Review the preview first. Commit or stash local edits and save any
untracked work. The preview leaves the book and mirror branch untouched.

```bash
scripts/overleaf_sync.sh pull latex_book_skeleton
git status --short -- book/latex_book_skeleton
git diff -- book/latex_book_skeleton
```

A pull keeps local-only files. Review any remote deletions manually or the
next push may restore them. Update affected Markdown companions and run the
[section checks](../../README.md#validation) before committing.

## What transfers

The script excludes Git metadata, archives, office documents and LaTeX build
products. The [book filters](../../book/latex_book_skeleton/.overleafignore)
also exclude Markdown, MkDocs assets, `main.pdf` and the audit preview.
Figure PDFs remain available to LaTeX. The exclusions work in both directions
and protect matching remote files from deletion. Code, examples, tests and
planning materials live outside the sync root.

See [troubleshooting](overleaf_troubleshooting.md) for recovery steps.
