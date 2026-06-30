#!/usr/bin/env bash
# Build the MkDocs site and force-push it to the gh-pages branch of origin.
# GitHub Pages must be configured to serve from the gh-pages branch root.
set -euo pipefail
cd "$(dirname "$0")/.."

# Refuse to deploy if the working tree is dirty (so prose drift never ships).
if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "error: working tree has uncommitted changes; commit or stash first." >&2
  exit 1
fi

exec python3 -m mkdocs gh-deploy --force --message "site: deployed from {sha} (mkdocs {version})"
