#!/usr/bin/env bash
# Adapted from overleaf-sync-kit for MoEfromScratch.
#
# Portable: set OVERLEAF_DOCS_DIR to the directory holding your manuscripts
# (default book). No other per-repo change is needed.
#
# Model: mirror clone + rsync. Each registered manuscript gets a gitignored mirror
# clone under .overleaf/<name>/ that tracks the Overleaf project repo. Source is
# copied with rsync in both directions. See docs/guides/overleaf_runbook.md.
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
#   scripts/overleaf_sync.sh pull   <name|all> [--dry-run] [--force]

set -euo pipefail

REPO_ROOT="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
cd "$REPO_ROOT"
# Root holding one subdirectory per manuscript. Override per repo:
#   export OVERLEAF_DOCS_DIR=papers
DOCS_SUBDIR="${OVERLEAF_DOCS_DIR:-book}"
MANUSCRIPT_DIR="$REPO_ROOT/$DOCS_SUBDIR"
MIRROR_ROOT="$REPO_ROOT/.overleaf"
REGISTRY="$MANUSCRIPT_DIR/overleaf-projects.tsv"
OVERLEAF_HOST="https://git@git.overleaf.com"
NET_TIMEOUT="${OVERLEAF_NET_TIMEOUT:-180}"
TIMEOUT=timeout
command -v timeout >/dev/null || TIMEOUT=gtimeout

# Never shipped to Overleaf: VCS metadata, original upload archives, binary
# deliverables Overleaf does not need, and latexmk build products.
DEFAULT_EXCLUDES=(
  ".git" ".gitignore" ".overleafignore" ".overleaf/"
  "*.zip" "*.pptx" "*.docx"
  "outputs/"
  "__pycache__/" ".DS_Store"
  "*.aux" "*.log" "*.out" "*.fls" "*.fdb_latexmk" "*.synctex.gz"
  "*.toc" "*.lof" "*.lot" "*.bbl" "*.blg" "*.bcf" "*.run.xml"
  "*.nav" "*.snm" "*.vrb" "*.idx" "*.ilg" "*.ind"
)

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
  if [[ "$name" == latex_book_skeleton ]]; then
    [[ -f "$path/main.tex" && -f "$path/.overleafignore" ]] ||
      die "expected main.tex and .overleafignore in $path. Check the book mapping."
  elif [[ "$name" == saim ]]; then
    [[ -f "$path/main.tex" && -f "$path/project.tex" && -f "$path/saim-book.sty" &&
       -f "$path/chapters/90-solutions.tex" && -d "$path/shared/outputs" ]] ||
      die "incomplete SAIM reading edition at $path. Check the source and transcript paths."
  fi
  printf '%s' "$path"
}

# book/ also holds planning guides, prompts and briefs. Only list registry entries.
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

# ----------------------------------------------------------------- excludes --

# Fill the caller's local ex array (works with macOS Bash 3.2).
# Defaults and .overleafignore apply in both directions, including deletions.
build_exclude_args() {
  local custom="$1/.overleafignore" pat
  # First match wins. SAIM includes these transcripts as LaTeX inputs.
  # Admit their parent before outputs/ and their files before *.log.
  ex=(--include "/shared/outputs/" --include "/shared/outputs/**.log")
  for pat in "${DEFAULT_EXCLUDES[@]}"; do ex+=(--exclude "$pat"); done
  if [[ -f "$custom" ]]; then ex+=(--exclude-from "$custom"); fi
}

# macOS openrsync reports .f..T.... for identical files with different mtimes.
# Git doesn't track timestamps. Keep content changes, deletions and errors visible.
sync_changes() {
  rsync "$@" | awk '!/^\.[fd]\.\.[tT]\.+[[:space:]]/'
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

# When a collaborator has edited Overleaf, inspect the fetched version without
# advancing the mirror's branch. A preview must not unblock a subsequent push.
preview=""
cleanup() {
  if [[ -n "$preview" ]]; then rm -rf -- "$preview"; fi
}
trap cleanup EXIT

preview_remote() {
  local mp="$1" branch="$2" head upstream
  head="$(git -C "$mp" rev-parse HEAD)"
  upstream="$(git -C "$mp" rev-parse "origin/$branch")"
  remote_tree="$mp"
  if [[ "$head" != "$upstream" ]]; then
    cleanup
    preview="$(mktemp -d)"
    git -C "$mp" archive "$upstream" | tar -x -C "$preview"
    remote_tree="$preview"
  fi
}

source_changes() {
  # The local filter itself is never overwritten by a pull.
  local path="${1#$REPO_ROOT/}"
  git status --porcelain --untracked-files=all -- "$path" ":(exclude)$path/.overleafignore"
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
  local name="$1" mp branch src behind ahead remote_tree
  mp="$(require_mirror "$name")"
  branch="$(mirror_branch "$mp")"
  src="$(source_root "$name")"
  local -a ex; build_exclude_args "$src"

  fetch_mirror "$mp" "$branch"
  behind="$(git -C "$mp" rev-list --count "HEAD..origin/$branch")"
  ahead="$(git -C "$mp" rev-list --count "origin/$branch..HEAD")"
  info "=== $name ==="
  info "mirror is $ahead ahead, $behind behind origin/$branch"
  info "-- local -> Overleaf (files rsync would change) --"
  preview_remote "$mp" "$branch"
  sync_changes -rinc --delete "${ex[@]}" "$src/" "$remote_tree/" | sed 's/^/   /'
}

# Three-way inventory before any destructive sync. rsync's itemised dry-run
# already classifies exactly the sets we care about:
#   *deleting     -> exists only on Overleaf (a push would destroy it)
#   >f+++++++++   -> exists only locally    (a push would add it)
#   >fc........   -> exists on both, content differs (a real conflict)
cmd_compare() {
  local name="$1" mp src items branch remote_tree
  mp="$(require_mirror "$name")"
  src="$(source_root "$name")"
  local -a ex; build_exclude_args "$src"
  branch="$(mirror_branch "$mp")"
  preview_remote "$mp" "$branch"
  items="$(sync_changes -rinc --delete "${ex[@]}" "$src/" "$remote_tree/")"

  local only_ol only_loc differ
  only_ol="$(printf  '%s\n' "$items" | awk '/^\*deleting/ { sub(/^[^ ]+ +/,""); print }')"
  only_loc="$(printf '%s\n' "$items" | awk '/^>f\+\+\+/ { sub(/^[^ ]+ +/,""); print }')"
  differ="$(printf   '%s\n' "$items" | awk '/^>f/ && !/^>f\+\+\+/ { sub(/^[^ ]+ +/,""); print }')"

  local n_ol n_loc n_diff
  n_ol="$(printf   '%s' "$only_ol"  | grep -c . || true)"
  n_loc="$(printf  '%s' "$only_loc" | grep -c . || true)"
  n_diff="$(printf '%s' "$differ"   | grep -c . || true)"

  info "=== $name (last fetched, run status to refresh) ==="
  info "  ONLY ON OVERLEAF ($n_ol) - pull these in, or a push destroys them:"
  printf '%s\n' "$only_ol" | grep . | sed 's/^/     /' || info "     (none)"
  info "  ONLY LOCAL ($n_loc) - a push adds these to Overleaf:"
  printf '%s\n' "$only_loc" | grep . | sed 's/^/     /' || info "     (none)"
  info "  CONTENT DIFFERS ($n_diff) - needs a per-file decision:"
  printf '%s\n' "$differ" | grep . | sed 's/^/     /' || info "     (none)"
  return 0
}

cmd_push() {
  local name="$1" msg="$2" dry="$3" assume_yes="$4"
  local mp branch src
  mp="$(require_mirror "$name")"
  branch="$(mirror_branch "$mp")"
  src="$(source_root "$name")"
  local -a ex; build_exclude_args "$src"

  # Land Overleaf-side commits first so we never push a non-fast-forward.
  fetch_mirror "$mp" "$branch"
  if [[ "$(git -C "$mp" rev-list --count "HEAD..origin/$branch")" != "0" ]]; then
    die "'$name' has Overleaf-side commits not in the mirror.
  Review with scripts/overleaf_sync.sh compare $name and scripts/overleaf_sync.sh pull $name --dry-run"
  fi

  if [[ "$(git -C "$mp" rev-list --count "origin/$branch..HEAD")" != "0" ]]; then
    die "the mirror has unpublished commits. Review them before syncing."
  fi

  # rsync --delete removes files on the Overleaf side; surface that before doing it.
  local items deletions
  items="$(sync_changes -rinc --delete "${ex[@]}" "$src/" "$mp/")"
  deletions="$(printf '%s\n' "$items" | awk '/^\*deleting/')"
  if [[ -n "$deletions" ]]; then
    info "the following files will be DELETED from the Overleaf project:"
    printf '%s\n' "$deletions" | sed 's/^/   /'
    if [[ "$dry" != "yes" && "$assume_yes" != "yes" ]]; then
      read -r -p "proceed? [y/N] " reply
      [[ "$reply" == "y" || "$reply" == "Y" ]] || die "aborted"
    fi
  fi

  if [[ "$dry" == "yes" ]]; then
    info "-- dry run: local -> Overleaf --"
    printf '%s\n' "$items" | sed 's/^/   /'
    return 0
  fi

  rsync -ric --delete "${ex[@]}" "$src/" "$mp/" >/dev/null
  git -C "$mp" add -A
  if git -C "$mp" diff --cached --quiet; then
    info "$name: nothing to push"
    return 0
  fi
  git -C "$mp" commit --quiet -m "$msg"
  "$TIMEOUT" "$NET_TIMEOUT" git -C "$mp" push --quiet origin "$branch" \
    || die "push failed for '$name'"
  info "$name: pushed to Overleaf ($branch)"
}

cmd_pull() {
  local name="$1" dry="$2" force="$3"
  local mp branch src
  mp="$(require_mirror "$name")"
  branch="$(mirror_branch "$mp")"
  src="$(source_root "$name")"
  local -a ex; build_exclude_args "$src"

  # Include staged and untracked edits. A dry run never writes into the book.
  local changes remote_tree
  changes="$(source_changes "$src")"
  if [[ "$dry" != yes && "$force" != yes && -n "$changes" ]]; then
    die "${src#$REPO_ROOT/} has uncommitted changes. Commit or stash them before pulling."
  fi

  fetch_mirror "$mp" "$branch"
  git -C "$mp" merge-base --is-ancestor HEAD "origin/$branch" ||
    die "the mirror has unpublished or divergent commits. Preserve them before pulling."
  info "-- Overleaf -> local ($name) --"
  if [[ "$dry" == yes ]]; then
    preview_remote "$mp" "$branch"
    sync_changes -rinc "${ex[@]}" "$remote_tree/" "$src/"
    return 0
  fi

  # Never delete local files or discard unpushed mirror edits.
  git -C "$mp" merge --ff-only --quiet "origin/$branch"
  sync_changes -ric "${ex[@]}" "$mp/" "$src/"
  info "$name: pulled. Review with: git status -- ${src#$REPO_ROOT/}"
}

# ------------------------------------------------------------------ doctor ----

cmd_doctor() {
  local tool name pid src mp changes
  for tool in git rsync awk tar mktemp "$TIMEOUT"; do
    command -v "$tool" >/dev/null || die "missing $tool"
  done
  info "ok: Git, rsync, awk, tar and $TIMEOUT"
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

  local msg="Sync from MoEfromScratch repo" dry="no" force="no" assume_yes="no"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      -m|--message) msg="${2:?-m needs a value}"; shift 2 ;;
      --dry-run)    dry="yes"; shift ;;
      --force)      force="yes"; shift ;;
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
    case "$cmd" in
      init)   cmd_init   "$n" ;;
      status)  cmd_status  "$n" ;;
      compare) cmd_compare "$n" ;;
      push)   cmd_push   "$n" "$msg" "$dry" "$assume_yes" ;;
      pull)   cmd_pull   "$n" "$dry" "$force" ;;
    esac
  done
}

main "$@"
