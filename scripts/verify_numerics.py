"""Run the independent worked examples and release mutation tests in isolation."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def run(out, mutations):
    out.mkdir(parents=True, exist_ok=True)
    checks = [
        p
        for p in sorted((ROOT / "scripts").glob("check_*.py"))
        if p.name not in {"check_book.py", "check_pdfs.py"}
    ]
    checks += [
        ROOT / "scripts" / f for f in ("reference_transcripts.py", "compare_reset_losses.py")
    ]
    checks += [
        ROOT / "book/saim/tools" / f
        for f in ("top1_audit.py", "quota_change.py", "check_examples.py")
    ]
    if mutations:
        checks.append(ROOT / "scripts/test_release_checks.py")
    summary = {}
    for file in checks:
        args = ["--json"] if file.parent.name == "tools" else []
        started = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, file, *args], cwd=ROOT, capture_output=True, text=True
        )
        elapsed = time.perf_counter() - started
        summary[file.stem] = dict(seconds=elapsed, returncode=proc.returncode)
        try:
            result = json.loads(proc.stdout)
        except ValueError:
            (out / (file.stem + ".txt")).write_text(proc.stdout)
        else:
            (out / (file.stem + ".json")).write_text(
                json.dumps(result, indent=2, allow_nan=False) + "\n"
            )
        if proc.returncode:
            print(proc.stderr, file=sys.stderr)
        print(file.name, proc.returncode, f"{elapsed:.2f}s", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if any(s["returncode"] for s in summary.values()):
        raise SystemExit("Numerical checks failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mutations", action="store_true", help="also test deliberate corruptions in a copy"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "build/numerics")
    options = parser.parse_args()
    run(options.output, options.mutations)
