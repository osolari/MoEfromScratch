#!/usr/bin/env bash
# Reuse the reader's Conda environment, or install in an isolated test prefix.
set -euo pipefail

die() { printf 'setup_env.sh: %s\n' "$*" >&2; exit 1; }
prefix=
if [[ $# == 2 && $1 == --prefix && -n $2 ]]; then
    prefix=$2
    [[ "$prefix" = /* ]] || prefix="$PWD/$prefix"
elif [[ $# != 0 ]]; then
    die "Usage: bash setup_env.sh [--prefix PATH]"
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
book=book/saim
pins="$book/ch01/01_main-chapter-code/requirements.txt"
for file in pyproject.toml "$book/requirements.txt" "$book/requirements-review.txt" \
            "$pins" "$book/tools/check_environment.py"; do
    [[ -f "$file" ]] || die "Missing $file. Use the full repository checkout."
done

conda_bin=${CONDA_EXE:-conda}
command -v "$conda_bin" >/dev/null 2>&1 ||
    die "Install Conda (Miniforge or Miniconda), open a Conda shell and rerun this script."
unset PYTHONHOME PYTHONPATH PIP_TARGET PIP_PREFIX PIP_USER
export PYTHONNOUSERSITE=1
base=$("$conda_bin" info --base)
target=(--name moefs)
label=moefs
if [[ -n "$prefix" ]]; then
    target=(--prefix "$prefix")
    label=$prefix
fi

# Conda may search multiple environment directories. Fail closed on discovery
# errors or a preexisting non-environment directory, even for --prefix.
state=$("$conda_bin" info --json | "$base/bin/python" -I -c '
import json, os, pathlib, sys
dirs = json.load(sys.stdin)["envs_dirs"]
if not dirs:
    sys.exit("Conda has no configured environment directories.")
roots = [pathlib.Path(sys.argv[1])] if sys.argv[1] else [pathlib.Path(d) / "moefs" for d in dirs]
for root in roots:
    if os.path.lexists(root):
        if not (root / "conda-meta" / "history").is_file():
            sys.exit(f"Refusing to overwrite {root}.")
        print("reuse")
        break
else:
    print("create")
' "$prefix")
if [[ $state == create ]]; then
    "$conda_bin" create --yes "${target[@]}" --override-channels \
        --channel conda-forge python=3.12 pip 'setuptools>=77,<82' wheel
else
    [[ $state == reuse ]] || die "Could not determine the state of $label."
    echo "Reusing the existing $label environment."
fi

moefs_python() {
    "$conda_bin" run --no-capture-output "${target[@]}" python -I "$@"
}
moefs_python -c 'import os, sys; sys.exit(sys.version_info[:2] != (3, 12) or not os.path.samefile(sys.prefix, os.environ["CONDA_PREFIX"]))' ||
    die "$label needs its own Python 3.12 and pip. Use --prefix with an unused path to preserve an incompatible environment."

# Linux CPU wheels come from PyTorch. On Apple Silicon, pip selects native
# arm64 wheels from PyPI. One NumPy pin serves both plotting and PyTorch.
if [[ $(uname -s) == Linux ]]; then
    torch_pin=$(grep -E '^torch==[0-9]+\.[0-9]+\.[0-9]+$' "$pins") ||
        die "Expected a pinned PyTorch version in $pins."
    moefs_python -m pip install --no-user --only-binary=:all: "$torch_pin" \
        --index-url https://download.pytorch.org/whl/cpu
fi
moefs_python -m pip install --no-user --only-binary=:all: \
    -r "$book/requirements.txt" -r "$book/requirements-review.txt"
# Avoid reinstalling the supplementary labs when already linked to this checkout.
if ! moefs_python -c 'import importlib.util, pathlib, sys
spec = importlib.util.find_spec("moe_from_scratch")
sys.exit(not spec or not spec.origin or pathlib.Path(spec.origin).resolve().parent != pathlib.Path("src/moe_from_scratch").resolve())'; then
    moefs_python -m pip install --no-user --no-build-isolation --no-deps --editable .
fi
moefs_python -m pip check
moefs_python -c 'import moe_from_scratch, pymupdf'
moefs_python "$book/tools/check_environment.py"
printf '\nReady. From the repository root, run\n  conda activate %q\n' "$label"
printf '  python book/saim/tools/run_chapter.py %d\n' {1..12}
