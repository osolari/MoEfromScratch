#!/usr/bin/env python3
"""Run the 12 companion suites and compare all 96 printed transcripts byte for byte."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "book/saim"
TOOLS = BOOK / "tools"
PRINTED = BOOK / "latex_book_skeleton/shared/outputs"


def execute(args, cwd, log):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONOPTIMIZE", None)  # Chapter checks include assertions.
    start = perf_counter()
    with log.open("xb") as stream:
        result = subprocess.run([sys.executable, *args], cwd=cwd, env=env,
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Command failed. See {log}")
    return perf_counter() - start


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def tests(log):
    text = log.read_text(encoding="utf-8")
    count = re.search(r"\b(\d+) passed\b", text)
    if not count or re.search(r"\b\d+ (?:failed|skipped|xfailed|xpassed|error)", text):
        raise RuntimeError(f"Inspect incomplete test suite in {log}")
    subtests = re.search(r"\b(\d+) subtests? passed\b", text)
    return {"tests": int(count[1]), "subtests": int(subtests[1]) if subtests else 0}


def chapter(out, number):
    name = f"ch{number:02}"
    run = out / name
    elapsed = execute(["tools/run_chapter.py", str(number), "--output-dir", str(run)],
                      BOOK, out / f"{name}.log")
    summary = read(run / "summary.json")
    if (summary["status"] != "PASS" or summary["chapter"] != number
            or summary["completed_steps"] != summary["total_steps"]
            or any(item["returncode"] for item in summary["steps"])):
        raise RuntimeError(f"Incomplete chapter in {run}")
    record = dict(chapter=number, stages=summary["total_steps"], seconds=elapsed,
                  **tests(run / "pytest.log"))
    print(f"{name}  {record['tests']} tests  {elapsed:.2f} s", flush=True)
    return record


def transcripts(out):
    # Match the printed program, which is scalar check_math in Chapters 3–12.
    # Tensor examples are verified separately by the full runners.
    expected = {}
    for i in range(1, 13):
        name = f"ch{i:02}"
        run = out / name
        code = BOOK / name / "01_main-chapter-code"
        expected[f"{name}/exercise_solutions.log"] = run / "exercise_solutions.log"
        if i <= 2:
            for script in sorted(code.glob("step_*.py")):
                log = script.with_suffix(".log").name
                expected[f"{name}/{log}"] = run / log
        else:
            for section in range(1, 7):
                log = run / f"check_{section}.log"
                execute(["check_math.py", str(section)], code, log)
                expected[f"{name}/{log.name}"] = log
        if i >= 5:
            expected[f"{name}/experiments.log"] = run / "experiments.log"
    execute(["tools/window_overlap.py"], BOOK, out / "ch02/window_overlap.log")
    expected["ch02/window_overlap.log"] = out / "ch02/window_overlap.log"
    expected["ch04/occupancy.log"] = out / "ch04/enumeration.log"
    expected["ch06/frozen.log"] = out / "ch06/audit_frozen.log"
    expected["ch07/training.log"] = out / "ch07/audit_training.log"

    actual = {p.relative_to(PRINTED).as_posix() for p in PRINTED.rglob("*.log")}
    if len(expected) != 96 or actual != expected.keys():
        raise ValueError(f"Transcript inventory mismatch: {sorted(actual ^ expected.keys())}")
    digests = {}
    changed = []
    for key, log in sorted(expected.items()):
        observed = log.read_bytes()
        if not observed or observed != (PRINTED / key).read_bytes():
            changed.append(key)
        digests[key] = sha256(observed).hexdigest()
    if changed:
        raise ValueError(f"Transcript mismatches: {', '.join(changed)}. Compare against {out}")
    return digests


def dense(run):
    """Chapter 2 was trained in float32. Keep the original checkpoint frozen."""
    original = read(BOOK / "reference/ch02/metrics.json")
    fresh = read(run / "dense_run/metrics.json")
    histories = []
    for data in (original, fresh):
        data.pop("torch")
        data.pop("update_seconds")
        histories.append(data.pop("history"))
    if original != fresh:
        raise ValueError("Dense training settings or data changed")
    errors = []
    for a, b in zip(*histories, strict=True):
        errors.extend(abs(a.pop(k) - b.pop(k)) for k in ("train_nll", "valid_nll"))
        if a != b:
            raise ValueError("Dense training steps or generated samples changed")
    if len(errors) != 10 or not all(0 <= e < 1e-6 for e in errors):
        raise ValueError("Dense training NLL differs from the recorded history")
    return {"history_max_abs_nll": max(errors), "final_abs_valid_nll": errors[-1],
            "seeds": {k: v for k, v in fresh.items() if k.endswith("seed")}}


def compare(out):
    # Keep raw differences, never parse rounded values from the printed logs.
    sys.path.insert(0, str(TOOLS))
    import compare_dispatch
    import compare_paths
    import compare_study
    import compare_training
    import compare_split
    import compare_balance
    import compare_model
    import compare_inference

    study = out / "ch11/study"
    manifest = read(study / "manifest.json")
    results = {
        "ch02": dense(out / "ch02"),
        "ch05": compare_paths.compare(out / "ch05", out / "ch06/experiments/decoder.csv"),
        "ch06": compare_dispatch.compare(out / "ch06/experiments/decoder.csv",
                                         out / "ch06/decoder.json"),
        "ch11": {"training_runs": len(manifest["arms"]) * len(manifest["seeds"]),
                 "seeds": manifest["seeds"], "order_seeds": manifest["order_seeds"],
                 "max_abs_reference_scalar": compare_study.compare(BOOK / "reference/ch11", study),
                 "max_abs_scalar_tensor": compare_study.compare(study, out / "ch11/pytorch")},
        "ch12": {"max_abs_reference_scalar": compare_inference.compare(
                     BOOK / "reference/ch12", out / "ch12/inference"),
                 **read(out / "ch12/pytorch.json")},
    }
    for name, module, file in (("ch07", compare_training, "training.csv"),
                               ("ch08", compare_split, "decoder.csv"),
                               ("ch09", compare_balance, "runs.csv"),
                               ("ch10", compare_model, "runs.csv")):
        run = out / name
        results[name] = module.compare(run / "experiments" / file, run / file)
    return dict(sorted(results.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="New directory for logs and summary.json")
    parser.add_argument("--jobs", type=int, choices=range(1, 13), default=1)
    args = parser.parse_args()
    now = datetime.now(timezone.utc)
    start = perf_counter()
    out = (args.output_dir or ROOT / "build/chapters" / now.strftime("%Y%m%dT%H%M%S.%fZ")).resolve()
    out.mkdir(parents=True, exist_ok=False)
    print(f"Results in {out}", flush=True)
    tool_log = out / "tools.log"
    elapsed = execute(["-m", "pytest", "-q", "-p", "no:cacheprovider", "tools"], BOOK, tool_log)
    tools = dict(seconds=elapsed, **tests(tool_log))
    with ThreadPoolExecutor(args.jobs) as pool:
        chapters = list(pool.map(lambda i: chapter(out, i), range(1, 13)))
    digests = transcripts(out)
    deltas = compare(out)
    smoke = read(out / "ch01/environment.log")
    smoke.pop("executable")
    summary = dict(status="PASS", started_utc=now.isoformat(), jobs=args.jobs,
                   seconds=perf_counter() - start, environment=smoke,
                   packages={p: version(p) for p in ("PyMuPDF", "ruff", "pip", "setuptools", "wheel")},
                   tools=tools, chapters=chapters, comparisons=deltas, transcript_sha256=digests)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"PASS  {tools['tests']} tool tests, {sum(c['tests'] for c in chapters)} chapter tests, "
          f"{len(digests)} byte-identical transcripts")


if __name__ == "__main__":
    main()
