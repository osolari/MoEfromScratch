"""Run a developed chapter’s examples, diagnostics, listing checks, and tests.

Run with the Python interpreter from the reader's environment. Each run gets
its own output directory; never overwrite the results of an earlier run.
"""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import runpy
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "ch01" / "01_main-chapter-code"
LISTINGS = ROOT / "latex_book_skeleton" / "shared" / "code" / "ch01"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chapter", type=int, choices=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                        help="Select a developed chapter.")
    parser.add_argument("--output-dir", type=Path,
                        help="New or empty directory for results and logs.")
    args = parser.parse_args()
    if args.chapter in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
        from run_chapter_02 import run
        return run(args.output_dir, chapter=args.chapter)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = (args.output_dir or ROOT / "runs" / "ch01" / stamp).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f"Output directory must be new or empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    # Listings import the corresponding chapter code, not another installation.
    env["PYTHONPATH"] = str(CODE)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Tiny Chapter 1 CPU examples do not benefit from thread oversubscription.
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[key] = "1"
    python = sys.executable
    diagnostics = [
        ("dense_ffn", "diagnose_dense_ffn.py", []),
        ("conditional_compute", "diagnose_conditional_compute.py", []),
        ("conditional_compute_k4", "diagnose_conditional_compute.py", ["--k", "4"]),
        ("tiny_routing", "diagnose_tiny_routing_story.py", []),
        ("chapter_contract", "diagnose_chapter_contract.py", []),
    ]
    steps = [("environment", [python, str(ROOT / "tools/check_environment.py")], None)]
    for name in ("cost_estimate", "conditional_compute", "tiny_routing_story"):
        steps.append(("example_" + name, [python, str(CODE / (name + ".py"))], None))
    for name, filename, extra in diagnostics:
        result = out / (name + ".json")
        steps.append(("diagnostic_" + name,
                      [python, str(CODE / filename), "--json", str(result), *extra], result))
    steps.append(("listing_sync", [python, str(ROOT / "tools/sync_listings.py")], None))
    for name in ("step_01_dense", "step_02_experts", "step_03_weighted",
                 "step_04_trace", "step_05_config", "step_06_verify",
                 "exercise_solutions"):
        steps.append((name, [python, str(CODE / (name + ".py"))], None))
    steps.append(("pytest", [python, "-m", "pytest", "-q", "-p",
                             "no:cacheprovider", "tests"], None))

    # Execute small teaching scripts in one interpreter to avoid repeated
    # PyTorch import overhead. Each script gets its own __main__ namespace,
    # arguments, and log; its ordinary imported modules may be reused.
    # Tests still run in a fresh subprocess, independent of example state.
    os.environ.update({k: env[k] for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                           "OPENBLAS_NUM_THREADS")})
    records = []
    for name, command, result in steps:
        log = out / (name + ".log")
        try:
            if name == "pytest":
                proc = subprocess.run(command, cwd=CODE, env=env, check=False,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, encoding="utf-8", errors="replace")
                rc = proc.returncode
                log.write_text(proc.stdout, encoding="utf-8")
            else:
                old_argv, old_path, old_cwd = sys.argv, sys.path[:], Path.cwd()
                rc = 0
                with log.open("w", encoding="utf-8") as stream:
                    try:
                        sys.argv = command[1:]
                        sys.path.insert(0, str(CODE))
                        os.chdir(CODE)
                        with redirect_stdout(stream), redirect_stderr(stream):
                            runpy.run_path(command[1], run_name="__main__")
                    except SystemExit as exc:
                        if exc.code is None:
                            rc = 0
                        elif isinstance(exc.code, int):
                            rc = exc.code
                        else:
                            print(exc.code, file=stream)
                            rc = 1
                    except Exception:
                        traceback.print_exc(file=stream)
                        rc = 1
                    finally:
                        sys.argv = old_argv
                        sys.path[:] = old_path
                        os.chdir(old_cwd)
            if rc == 0 and result is not None:
                try:
                    json.loads(result.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    rc = 1
                    with log.open("a", encoding="utf-8") as stream:
                        print(f"Invalid or missing diagnostic record: {exc}", file=stream)
        except OSError as exc:
            rc = 1
            log.write_text(str(exc), encoding="utf-8")
        record = {"step": name, "returncode": rc, "log": log.name}
        if result is not None:
            record["result"] = result.name
        records.append(record)
        print(f"{'PASS' if rc == 0 else 'FAIL'}  {name}", flush=True)
        if rc != 0:
            print(f"See {log}", file=sys.stderr)
            break
    passed = len(records) == len(steps) and all(r["returncode"] == 0 for r in records)
    summary = {"chapter": args.chapter, "status": "PASS" if passed else "FAIL",
               "completed_steps": len(records), "total_steps": len(steps),
               "steps": records}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                      encoding="utf-8")
    if passed:
        print((out / "pytest.log").read_text(encoding="utf-8").strip())
    print(f"Results: {out}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
