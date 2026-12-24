#!/usr/bin/env python3
"""Rebuild the SAIM experiments and compare the book's quantitative plots.

The companion's immutable reference/ is the baseline. Write only to a fresh
output directory. Run with --plots-only to redraw the published figures
without fitting models. See docs/guides/experiments.md for interpretation.
"""

import argparse
import csv
from datetime import datetime, timezone
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
from time import perf_counter

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "book/saim"
REF = BOOK / "reference"
PUBLISHED = BOOK / "latex_book_skeleton/figures/generated"
sys.path.insert(0, str(BOOK / "tools"))
from compare_study import check_manifest, close, require  # noqa: E402

DPI = 144
DATA_TOL = 1e-12


def read(path):
    """Preserve discrete values such as permutation 0123 and expert IDs."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    if path.suffix == ".jsonl":
        return [json.loads(row) for row in path.read_text().splitlines()]
    if path.suffix == ".csv":

        def field(s):
            try:
                return float(s) if "." in s or "e" in s.lower() else s
            except ValueError:
                return s

        with path.open(newline="") as stream:
            return [[field(s) for s in row] for row in csv.reader(stream)]
    if path.suffix == ".bin":
        return path.read_bytes()
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def compare_data(folder):
    def inventory(base):
        return {
            p.relative_to(base)
            for n in range(3, 13)
            for p in (base / f"ch{n:02}").rglob("*")
            if p.is_file() and p.name not in ("README.md", "timings.json")
        }

    paths = inventory(REF)
    require(len(paths) == 65 and paths == inventory(folder), "Deterministic file inventory")
    results = {}
    for path in sorted(paths):
        old, new = REF / path, folder / path
        previous, current = read(old), read(new)
        if path == Path("ch11/manifest.json"):
            # Validate historical and current provenance independently.
            # Compare every protocol and treatment field without modification.
            check_manifest(previous, old.parent)
            check_manifest(current, new.parent)
            require(isinstance(current["sources"], dict), "Missing replay provenance")
            previous.pop("sources")
            current.pop("sources")
            current.pop("effective_rates")  # derived rates checked above
        gap = close(previous, current, str(path))
        require(gap < DATA_TOL, f"{path} maximum absolute discrepancy {gap:.4e}")
        results[str(path)] = dict(
            reference_sha256=digest(old), replay_sha256=digest(new), max_abs_error=gap
        )
    return results


def dense_report(folder, output):
    """Compare histories and CPU float64 rescoring of each model's own weights."""
    import torch

    def protocol(row):
        return {k: v for k, v in row.items() if k not in ("torch", "update_seconds", "history")}

    old, new = (read(p / "metrics.json") for p in (REF / "ch02", folder / "ch02"))
    require(protocol(old) == protocol(new), "Changed dense protocol")
    gaps = [
        abs(a[k] - b[k])
        for a, b in zip(old["history"], new["history"], strict=True)
        for k in ("train_nll", "valid_nll")
    ]
    require(all(d < 1e-6 for d in gaps), "Dense training curve changed")
    frozen, retrained = [
        torch.load(p / "weights.pt", weights_only=True, map_location="cpu")
        for p in (REF / "ch02", folder / "ch02")
    ]
    require(frozen.keys() == retrained.keys(), "Changed dense parameters")
    errors = {}
    for key, tensor in frozen.items():
        require(tensor.shape == retrained[key].shape, "Changed dense shape")
        error = float((tensor.double() - retrained[key].double()).abs().max())
        require(math.isfinite(error), f"Invalid weights for {key}")
        errors[key] = error
    return dict(
        retrained=new,
        reference_rescored=read(output / "frozen.json"),
        retrained_rescored=read(output / "retrained.json"),
        max_nll_error=max(gaps),
        max_abs_weight_error=errors,
        reference_torch=old["torch"],
        samples_matching=sum(
            a["sample"] == b["sample"] for a, b in zip(old["history"], new["history"], strict=True)
        ),
    )


def experiments(run, output, jobs):
    def code(n, name="experiments"):
        return f"ch{n:02}/01_main-chapter-code/{name}.py"

    data = output / "reference"
    run(code(2, "step_05_train"), "--output", data / "ch02")
    run("tools/verify_dense_reference.py", "--json", output / "frozen.json")
    run("tools/verify_dense_reference.py", output, "--json", output / "retrained.json")
    for n in (3, 4):
        (data / f"ch{n:02}").mkdir()
    run(code(3, "check_math"), "--csv", data / "ch03/slope.csv")
    run(code(4, "check_math"), "--csv", data / "ch04/loads.csv")
    run(code(4, "occupancy"), "--csv", data / "ch04/occupancy.csv")
    for n in range(5, 11):
        run(code(n), "--output", data / f"ch{n:02}")
    run(code(5, "check_math"), "--json", data / "ch05/comparison.json")
    run("tools/audit_frozen.py", "--csv", data / "ch06/decoder.csv")
    run("tools/audit_training.py", "--check", "--output", data / "ch07/training.csv")
    run(code(11), "--jobs", jobs, "--output", data / "ch11")
    run(code(11, "positions"), data / "ch11")
    run("tools/compare_study.py", "reference/ch11", data / "ch11")
    run(code(12), "--output", data / "ch12", "--endpoint-report", output / "endpoint.json")
    run("tools/compare_inference.py", "reference/ch12", data / "ch12")

    manifest = read(data / "ch11/manifest.json")
    results = read(data / "ch11/runs.jsonl")
    endpoints = [r for r in results if r["step"] == 48 and r["split"] == "valid"]
    replay = read(data / "ch12/replay.json")
    decisions = sum(r["routes"] for r in replay["crosscheck"])
    logits = sum(r["logits"] for r in replay["crosscheck"])
    require((len(endpoints), decisions, logits) == (35, 480, 13920), "Study coverage")
    return dict(
        dense=dense_report(data, output),
        deterministic=compare_data(data),
        study=dict(manifest=manifest, endpoints=endpoints),
        inference=dict(
            decisions=decisions,
            logits=logits,
            replay=replay,
            endpoint=read(output / "endpoint.json"),
        ),
        local_timing=read(data / "ch12/timings.json"),
    )


def render(path):
    with pymupdf.open(path) as pdf:
        require(len(pdf) == 1, f"{path} must have one page")
        image = pdf[0].get_pixmap(dpi=DPI, alpha=False)
        return np.frombuffer(image.samples, dtype=np.uint8).reshape(image.height, image.width, 3)


def plot_suite(run, source, dest):
    """Compare PDF content at the same resolution without PDF metadata."""
    for n, generator, src, target in (
        (2, "ch02", "metrics.json", "dense-baseline-loss.pdf"),
        (3, "ch03", "slope.csv", "difference.pdf"),
        (4, "ch04", "loads.csv", "loads.pdf"),
        (4, "occupancy", "occupancy.csv", "occupancy.pdf"),
    ):
        run(f"tools/plot_{generator}.py", source / f"ch{n:02}" / src, dest / f"ch{n:02}" / target)
    for n in range(5, 13):
        run(f"tools/plot_ch{n:02}.py", source / f"ch{n:02}", dest / f"ch{n:02}")
    run("tools/plot_ch11.py", ROOT/"reports/C032/A", dest/"ch11", "--rotations")
    paths = {p.relative_to(PUBLISHED) for p in PUBLISHED.rglob("*.pdf")}
    require(
        len(paths) == 30 and paths == {p.relative_to(dest) for p in dest.rglob("*.pdf")},
        "Plot inventory",
    )
    compared = {}
    for path in sorted(paths):
        a, b = render(PUBLISHED / path), render(dest / path)
        require(a.shape == b.shape, f"Changed figure size for {path}")
        changed = int(np.any(a != b, axis=2).sum())
        compared[str(path)] = dict(
            pixels=[a.shape[1], a.shape[0]],
            published_rgb_sha256=sha256(a).hexdigest(),
            generated_rgb_sha256=sha256(b).hexdigest(),
            changed_pixels=changed,
            identical=(changed == 0),
        )
    return compared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New output directory")
    parser.add_argument("--jobs", type=int, default=4, help="Chapter 11 workers")
    parser.add_argument("--plots-only", action="store_true")
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("Reader programs need Python assertions enabled.")
    started = datetime.now(timezone.utc)
    output = (
        args.output or ROOT / "build/c031/experiments" / started.strftime("%Y%m%dT%H%M%SZ")
    ).resolve()
    if output.exists() or output.is_relative_to(BOOK) or args.jobs < 1:
        parser.error("Use a new output path outside book/saim and at least one worker.")
    output.mkdir(parents=True)
    t0 = perf_counter()
    report = dict(
        started_utc=started.isoformat(),
        python=platform.python_version(),
        platform=platform.platform(),
        machine=platform.machine(),
        processor=platform.processor(),
        cpus=os.cpu_count(),
        packages={p: version(p) for p in ("torch", "numpy", "matplotlib", "PyMuPDF")},
        commands=[],
        data_abs_tolerance=DATA_TOL,
        dpi=DPI,
        cwd="book/saim",
        output=os.path.relpath(output, ROOT),
    )

    def run(*args):
        args = [os.path.relpath(a, BOOK) if isinstance(a, Path) else str(a) for a in args]
        command = shlex.join(["python", *args])
        print(command, flush=True)
        then = perf_counter()
        proc = subprocess.run(
            [sys.executable, *args],
            cwd=BOOK,
            env=dict(
                os.environ,
                PYTHONDONTWRITEBYTECODE="1",
                MPLBACKEND="Agg",
                MPLCONFIGDIR=str(output / ".matplotlib"),
            ),
            capture_output=True,
            text=True,
        )
        report["commands"].append(
            dict(
                command=command,
                seconds=perf_counter() - then,
                exit=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        )
        if proc.returncode:
            print(proc.stdout, proc.stderr, file=sys.stderr)
            proc.check_returncode()

    try:
        if not args.plots_only:
            report["seeds"] = dict(
                ch05_dispatch=17, ch06_to_09_split=17, ch08_permutation=23, ch10_initialization=17
            )
            report.update(experiments(run, output, args.jobs))
            report["fresh_figures"] = plot_suite(run, output / "reference", output / "fresh")
        published = plot_suite(run, REF, output / "published")
        report["published_figures"] = published
        mismatch = [p for p, row in published.items() if not row["identical"]]
        require(not mismatch, f"Check published plot renderings: {mismatch}")
        if not args.plots_only:
            for name, row in report["fresh_figures"].items():
                if name not in ("ch02/dense-baseline-loss.pdf", "ch12/timing.pdf"):
                    require(row["identical"], f"Changed scalar plot from new results: {name}")
        report["passed"] = True
    finally:
        report["seconds"] = perf_counter() - t0
        (output / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        print(output / "report.json")
    if not args.plots_only:
        gap = max(d["max_abs_error"] for d in report["deterministic"].values())
        print(f"65 deterministic files, max |difference| {gap:.3e}")
        print("35 training runs, 480 decisions and 13,920 logits")
        print(
            "Fresh plots with different pixels:",
            [p for p, row in report["fresh_figures"].items() if not row["identical"]],
        )
    print(f"30 published plots matched at {DPI} dpi in {report['seconds']:.3e} s")


if __name__ == "__main__":
    main()
