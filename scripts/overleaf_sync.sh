#!/usr/bin/env bash
# Adapted from overleaf-sync-kit for MoEfromScratch.
#
# One registered SAIM target. Preview is offline and never writes the mirror.
# Model: mirror clone + rsync. Each registered manuscript gets a gitignored mirror
# clone under .overleaf/<name>/ that tracks the Overleaf project repo. Source is
# compiled before an exact outbound transfer. See docs/guides/overleaf_runbook.md.
#
# Auth: relies on the git credential helper configured for git.overleaf.com.
# This script never reads, stores, logs or accepts a token.
#
# Usage:
#   scripts/overleaf_sync.sh list
#   scripts/overleaf_sync.sh doctor            diagnose a broken setup
#   scripts/overleaf_sync.sh init   <name>
#   scripts/overleaf_sync.sh status  <name|all>
#   scripts/overleaf_sync.sh compare <name|all>
#   scripts/overleaf_sync.sh push   <name|all> [-m "message"] [--dry-run] [--yes]
#   scripts/overleaf_sync.sh pull   <name|all> [--dry-run]

set -euo pipefail

REPO_ROOT="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
cd "$REPO_ROOT"
DOCS_SUBDIR="book"
MANUSCRIPT_DIR="$REPO_ROOT/$DOCS_SUBDIR"
MIRROR_ROOT="$REPO_ROOT/.overleaf"
REGISTRY="$MANUSCRIPT_DIR/overleaf-projects.tsv"
OVERLEAF_HOST="https://git@git.overleaf.com"
NET_TIMEOUT="${OVERLEAF_NET_TIMEOUT:-180}"
TIMEOUT=timeout
command -v timeout >/dev/null || TIMEOUT=gtimeout

die()  { printf 'error: %s\n' "$*" >&2; exit 1; }
info() { printf '%s\n' "$*"; }

# ---------------------------------------------------------------- registry ---

project_id_for() {
  local name="$1"
  [[ -f "$REGISTRY" ]] || return 1
  awk -v n="$name" '
    /^[[:space:]]*#/ || /^[[:space:]]*$/ { next }
    $1 == n { print $2; found = 1; exit }
    END { exit !found }
  ' "$REGISTRY"
}

# Optional 3rd column: the subdirectory that maps to the Overleaf project ROOT.
# Defaults to "." - needed when the Overleaf top level sits deeper in your repo,
# e.g. a package whose sources live under a src/ or <name>_source/ subdirectory.
subpath_for() {
  local name="$1" sub=""
  if [[ -f "$REGISTRY" ]]; then
    sub="$(awk -v n="$name" '
      /^[[:space:]]*#/ || /^[[:space:]]*$/ { next }
      $1 == n { if (NF >= 3) print $3; exit }
    ' "$REGISTRY")"
  fi
  printf '%s' "${sub:-.}"
}

# Absolute path of the tree that mirrors the Overleaf project root.
# Dies if it does not exist: a wrong subpath must fail loudly, never be reported
# as "no differences" by compare/status while rsync quietly errors.
source_root() {
  local name="$1" sub path
  sub="$(subpath_for "$name")"
  [[ "$sub" != /* && "/$sub/" != */../* ]] || die "invalid source subpath for '$name'"
  if [[ "$sub" == "." ]]; then
    path="$MANUSCRIPT_DIR/$name"
  else
    path="$MANUSCRIPT_DIR/$name/$sub"
  fi
  [[ -d "$path" ]] || die "source root for '$name' does not exist: ${path#$REPO_ROOT/}
  Fix the subpath column for '$name' in ${REGISTRY#$REPO_ROOT/}, or restore the directory."
  if [[ "$name" == saim ]]; then
    [[ -f "$path/main.tex" && -f "$path/project.tex" && -f "$path/saim-book.sty" &&
       -f "$path/chapters/90-solutions.tex" && -d "$path/shared/outputs" ]] ||
      die "incomplete SAIM reading edition at $path. Check the source and transcript paths."
  fi
  printf '%s' "$path"
}

# Only list registry entries.
registered_names() {
  [[ -f "$REGISTRY" ]] || return 0
  awk '!/^[[:space:]]*#/ && NF >= 2 { print $1 }' "$REGISTRY" | sort
}

require_project_id() {
  local name="$1" pid
  [[ "$name" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ ]] || die "invalid manuscript name"
  pid="$(project_id_for "$name")" || die \
    "'$name' is not registered. Add a line to ${REGISTRY#$REPO_ROOT/}:
    $name<TAB><overleaf-project-id>
  The project id is the last path segment of the Overleaf project URL."
  [[ "$pid" =~ ^[[:xdigit:]]{24}$ ]] || die "invalid project ID for '$name' in ${REGISTRY#$REPO_ROOT/}"
  printf '%s' "$pid"
}

# ------------------------------------------------------------------ mirrors --

mirror_path() { printf '%s/%s' "$MIRROR_ROOT" "$1"; }

require_mirror() {
  local name="$1" mp pid url push_url changes
  pid="$(require_project_id "$name")" || exit 1
  mp="$(mirror_path "$name")"
  [[ -d "$mp/.git" ]] || die "no mirror for '$name'. Run: scripts/overleaf_sync.sh init $name"
  url="$(git -C "$mp" config --get-all remote.origin.url)"
  push_url="$(git -C "$mp" config --get-all remote.origin.pushurl || true)"
  [[ "$url" == "$OVERLEAF_HOST/$pid" && "${push_url:-$url}" == "$url" ]] ||
    die "mirror origin differs from the registry for '$name'. Preserve it and re-run init."
  changes="$(git -C "$mp" status --porcelain --untracked-files=all)" || exit 1
  [[ -z "$changes" ]] || die "uncommitted edits in $mp. Preserve them before syncing."
  printf '%s' "$mp"
}

mirror_branch() {
  git -C "$1" symbolic-ref --quiet --short HEAD || die "detached mirror HEAD in $1"
}

fetch_mirror() {
  "$TIMEOUT" "$NET_TIMEOUT" git -C "$1" fetch --quiet origin "$2" ||
    die "fetch failed. Check Overleaf access and the project ID."
}

source_changes() {
  local path="${1#$REPO_ROOT/}"
  git status --porcelain --untracked-files=all -- "$path"
}

# --------------------------------------------------------------- commands ----

cmd_list() {
  printf '%-24s %-12s %s\n' "MANUSCRIPT" "MIRROR" "PROJECT ID"
  local name pid mirror
  while read -r name; do
    pid="$(require_project_id "$name")"
    if [[ -d "$(mirror_path "$name")/.git" ]]; then mirror="cloned"; else mirror="-"; fi
    printf '%-24s %-12s %s\n' "$name" "$mirror" "$pid"
  done < <(registered_names)
}

cmd_init() {
  local name="$1" pid mp
  pid="$(require_project_id "$name")"
  source_root "$name" >/dev/null
  mp="$(mirror_path "$name")"
  if [[ -d "$mp/.git" ]]; then
    require_mirror "$name" >/dev/null
    info "mirror already exists: ${mp#$REPO_ROOT/}"
    return 0
  fi
  mkdir -p "$MIRROR_ROOT"
  info "cloning Overleaf project into ${mp#$REPO_ROOT/} ..."
  "$TIMEOUT" "$NET_TIMEOUT" git clone "$OVERLEAF_HOST/$pid" "$mp" \
    || die "clone failed for '$name'. Check the project id and that your Overleaf credential is valid."
  info "done. Next: scripts/overleaf_sync.sh compare $name"
}

cmd_status() {
  local mp
  mp="$(require_mirror "$1")"
  fetch_mirror "$mp" main
  cmd_compare "$1"
}

cmd_compare() {
  python scripts/publication.py compare
}

cmd_push() {
  local mp
  mp="$(require_mirror "$1")"
  if [[ "$3" == yes ]]; then
    python scripts/publication.py preview
    return
  fi
  [[ -n "$2" ]] || die "Specify the reviewed edition with -m, or use --dry-run."
  fetch_mirror "$mp" main
  local -a flags
  flags=(--message "$2")
  if [[ "$4" == yes ]]; then flags+=(--yes); fi
  python scripts/publication.py publish "${flags[@]}"
}

cmd_pull() {
  local mp
  mp="$(require_mirror "$1")"
  if [[ "$2" == yes ]]; then
    python scripts/publication.py incoming
  else
    fetch_mirror "$mp" main
    python scripts/publication.py pull
  fi
}

# ------------------------------------------------------------------ doctor ----

cmd_doctor() {
  local tool name pid src mp changes
  for tool in git python pdflatex bibtex rsync awk "$TIMEOUT"; do
    command -v "$tool" >/dev/null || die "missing $tool"
  done
  info "ok: Git, Python, pdfLaTeX, BibTeX, rsync, awk and $TIMEOUT"
  if ! git config --get-urlmatch credential.helper "$OVERLEAF_HOST" >/dev/null; then
    info "No Git credential helper detected. Git may prompt for an Overleaf token."
  fi
  [[ -s "$REGISTRY" ]] || die "missing registry: $REGISTRY"
  while read -r name; do
    pid="$(require_project_id "$name")"
    src="$(source_root "$name")"
    info "$name: ${src#$REPO_ROOT/} -> $pid"
    changes="$(source_changes "$src")"
    if [[ -n "$changes" ]]; then info "  local changes present, a pull will refuse"; fi
    if [[ ! -d "$(mirror_path "$name")/.git" ]]; then
      info "  no mirror yet. Run scripts/overleaf_sync.sh init $name"
      continue
    fi
    mp="$(require_mirror "$name")"
    "$TIMEOUT" "$NET_TIMEOUT" git -C "$mp" ls-remote --exit-code origin HEAD >/dev/null ||
      die "cannot reach the project. Check the project ID and Overleaf Git access."
    info "  mirror on $(mirror_branch "$mp"), remote reachable"
  done < <(registered_names)
}

# ------------------------------------------------------------------- main ----

main() {
  python scripts/publication.py guard
  local cmd="${1:-}" n
  shift || true
  [[ -s "$REGISTRY" ]] || die "missing registry: $REGISTRY"
  [[ -z "$cmd" ]] && { cmd_list; exit 0; }

  case "$cmd" in
    list) cmd_list; exit 0 ;;
    init|status|push|pull|compare) ;;
    doctor) cmd_doctor; exit $? ;;
    *) die "unknown command '$cmd' (list|doctor|init|status|compare|push|pull)" ;;
  esac

  local target="${1:-}"; shift || true
  [[ -z "$target" ]] && die "$cmd needs a manuscript name (or 'all')"

  local msg="" dry="no" assume_yes="no"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      -m|--message) msg="${2:?-m needs a value}"; shift 2 ;;
      --dry-run)    dry="yes"; shift ;;
      --yes|-y)     assume_yes="yes"; shift ;;
      *) die "unknown option '$1'" ;;
    esac
  done

  local -a targets
  if [[ "$target" == "all" ]]; then
    [[ "$cmd" == "init" ]] && die "'init all' is not supported; init one project at a time"
    local names
    names="$(registered_names)"
    [[ -n "$names" ]] || die "no registered manuscripts in ${REGISTRY#$REPO_ROOT/}"
    targets=()
    while read -r n; do targets+=("$n"); done <<< "$names"
  else
    targets=("$target")
  fi

  for n in "${targets[@]}"; do
    [[ "$n" == saim ]] || die "Only the canonical saim target is enabled"
    case "$cmd" in
      init)   cmd_init   "$n" ;;
      status)  cmd_status  "$n" ;;
      compare) cmd_compare "$n" ;;
      push)   cmd_push   "$n" "$msg" "$dry" "$assume_yes" ;;
      pull)   cmd_pull   "$n" "$dry" ;;
    esac
  done
}

main "$@"
