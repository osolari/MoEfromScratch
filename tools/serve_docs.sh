#!/usr/bin/env bash
# Local preview of the MkDocs site at http://127.0.0.1:8000/
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 -m mkdocs serve "$@"
