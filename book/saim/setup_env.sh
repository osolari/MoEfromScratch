#!/usr/bin/env bash
# Keep the book's companion-root command usable from any current directory.
set -euo pipefail
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/../../setup_env.sh" "$@"
