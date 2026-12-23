#!/usr/bin/env bash
# Run from the unpacked companion project with: bash setup_env.sh
set -euo pipefail

die() { printf 'setup_env.sh: %s\n' "$*" >&2; exit 1; }

[[ $# == 0 ]] || die "Usage: bash setup_env.sh"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
pins=ch01/01_main-chapter-code/requirements.txt
for file in requirements.txt requirements-review.txt "$pins" tools/check_environment.py; do
    [[ -f "$file" ]] || die "Missing $file. Extract the full companion archive first."
done

conda_bin=${CONDA_EXE:-conda}
command -v "$conda_bin" >/dev/null 2>&1 ||
    die "Install Conda (Miniforge or Miniconda), open a Conda shell and rerun this script."
unset PYTHONHOME PYTHONPATH PIP_TARGET PIP_PREFIX PIP_USER

# Look in Conda's configured locations before creating anything. Never recreate
# an existing environment or overwrite an unrelated directory called moefs.
base=$("$conda_bin" info --base)
state=$("$conda_bin" info --json | "$base/bin/python" -I -c '
import json, os, pathlib, sys
dirs = json.load(sys.stdin)["envs_dirs"]
if not dirs:
    sys.exit("Conda has no configured environment directories.")
for directory in dirs:
    root = pathlib.Path(directory) / "moefs"
    if os.path.lexists(root):
        if not (root / "conda-meta" / "history").is_file():
            sys.exit(f"Refusing to overwrite {root}.")
        print("reuse")
        break
else:
    print("create")
')
if [[ $state == create ]]; then
    "$conda_bin" create --yes --name moefs --override-channels \
        --channel conda-forge python=3.13.5 pip
else
    [[ $state == reuse ]] || die "Could not determine the state of moefs."
    echo "Reusing the existing moefs environment."
fi

# Keep the caller's active environment unchanged. Check the interpreter before
# invoking pip, including when a pre-existing environment has no Python.
moefs_python() {
    "$conda_bin" run --no-capture-output --name moefs python -I "$@"
}
moefs_python -c 'import os, sys; sys.exit(sys.version_info[:2] != (3, 13) or not os.path.samefile(sys.prefix, os.environ["CONDA_PREFIX"]))' ||
    die "moefs needs its own Python 3.13 and pip. Check the existing environment before retrying."

# Install the CPU build first so the ordinary torch pin is already satisfied
# when pip resolves the chapter dependencies. macOS uses the default wheel.
if [[ $(uname -s) == Linux ]]; then
    torch_pin=$(grep -E '^torch==[0-9]+\.[0-9]+\.[0-9]+$' "$pins") ||
        die "Expected a pinned PyTorch version in $pins."
    moefs_python -m pip install --no-user "$torch_pin" \
        --index-url https://download.pytorch.org/whl/cpu
fi
moefs_python -m pip install --no-user -r requirements.txt -r requirements-review.txt
moefs_python -m pip check
moefs_python tools/check_environment.py

printf '\nReady. From the companion project directory, run\n'
printf '  conda activate moefs\n  python tools/run_chapter.py 1\n  python tools/run_chapter.py 2\n  python tools/run_chapter.py 3\n  python tools/run_chapter.py 4\n  python tools/run_chapter.py 5\n  python tools/run_chapter.py 6\n  python tools/run_chapter.py 7\n  python tools/run_chapter.py 8\n  python tools/run_chapter.py 9\n  python tools/run_chapter.py 10\n  python tools/run_chapter.py 11\n  python tools/run_chapter.py 12\n'
