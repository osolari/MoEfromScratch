# Overleaf sync troubleshooting

Start with `scripts/overleaf_sync.sh doctor` from the repository root.
See the [runbook](overleaf_runbook.md) for the normal workflow.

## Authentication or clone fails

Check that your account can open the [project](https://www.overleaf.com/project/6b2c3c58323f9be3dbaff176)
and use Git integration. Test read access with the same URL as the mirror.

```bash
git ls-remote https://git@git.overleaf.com/6b2c3c58323f9be3dbaff176 HEAD
```

Use the Git password prompt or your credential manager for the token.
A returned HEAD confirms read access. If a credential helper also reports a
storage lock error, check your credential manager separately before changing
the project ID or creating another mirror.

## Unexpected deletions or an empty comparison

Run `scripts/overleaf_sync.sh status saim` to refresh the
comparison. Check `book/overleaf-projects.tsv` and the top-level files.

```bash
ls book/saim/latex_book_skeleton
git -C .overleaf/saim ls-tree --name-only '@{upstream}'
```

Check that both populated trees have `main.tex` at the root. If an input is
missing, check the script's default exclusions and the manuscript's `.gitignore`. Resolve
any rsync error before relying on a comparison.

## Push blocked by remote edits

Review `compare` and `pull saim --dry-run`. Save local work
and reconcile changes using the [pull procedure](overleaf_runbook.md#bring-back-collaborator-edits).
A preview alone does not acknowledge or discard remote edits.

## Pull blocked by uncommitted files

Run `git status --short --untracked-files=all -- book/saim/latex_book_skeleton`.
Save staged, unstaged and untracked changes first. Avoid `--force`, which
bypasses this protection.

## Wrong project, modified mirror or failed push

Inspect the mirror before replacing it. A failed push can leave an unpublished
commit there.

```bash
git -C .overleaf/saim status --short --branch
git -C .overleaf/saim log --oneline '@{upstream}..HEAD'
```

Preserve any unique work. To reconnect, move the mirror aside under a fresh
name in the ignored directory, check the registry, run
`scripts/overleaf_sync.sh init saim` and compare again.
