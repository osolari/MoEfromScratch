"""Reformat the original CPU records for the book. This does not re-run the model."""
import argparse
from ast import literal_eval
from contextlib import redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "book/saim"
LOGS = A / "latex_book_skeleton/shared/outputs"
C1 = A / "ch01/01_main-chapter-code"
sys.path.insert(0, str(C1))
from moefs_display import sci, show_row
sys.path.pop(0)


def recorded(path, name):
    return (path / (name + ".txt")).read_text(encoding="utf-8").splitlines()


def value(line):
    return literal_eval(line.split(": ", 1)[1])


def block(label, data):
    stream = StringIO()
    with redirect_stdout(stream):
        show_row(label, data)
    return stream.getvalue().splitlines()


def run(path):
    return subprocess.check_output([sys.executable, str(path)], text=True).splitlines()


def render():
    old = A / "reference/raw/ch01"
    prior = A / "reference/raw/ch02"
    logs = {}
    a = recorded(old, "step_01_dense")
    logs["ch01/step_01_dense"] = [
        *block("Input row 0", value(a[0])), a[1], *block("Output row 0", value(a[2])),
        a[3], f"Max change in other rows: {value(a[4]):.2e}"]
    a = recorded(old, "step_02_experts")
    logs["ch01/step_02_experts"] = [*a[:2], *block("Equal mix row 0", value(a[2])), *a[3:]]
    ids, gates, rows, wrong = map(value, recorded(old, "step_03_weighted"))
    logs["ch01/step_03_weighted"] = [
        "IDs      Gates                    Branch",
        *(f"{i}   {sci(g):25}{sci(f)}" for i, g, f in zip(ids, gates, rows, strict=True)),
        "Wrong broadcast: " + sci(wrong)]
    a = recorded(old, "step_04_trace")
    logs["ch01/step_04_trace"] = [a[0], "Residual row 0: " + sci(value(a[1])), a[2]]
    logs["ch01/step_05_config"] = run(C1 / "step_05_config.py")
    a = recorded(old, "step_06_verify")
    logs["ch01/step_06_verify"] = [
        *(f"Branch row {i}: {sci(row)}" for i, row in enumerate(value(a[0]))),
        f"Max absolute error: {value(a[1]):.2e}", a[2]]
    solutions = []
    for line in recorded(old, "exercise_solutions"):
        name = line.split(": ", 1)[0]
        if line.startswith("E="):
            label, fraction = line.split("fraction=")
            line = f"{label}fraction={float(fraction):.2e}"
        elif name == "K=1 first row":
            # Recover the winning ID from the archived top-two record.
            winner = ids[0][0]
            gate = gates[0][0] / gates[0][0]
            line = f"K=1 ID {winner} gate {sci(gate, 1)} first row: {sci(value(line), 1)}"
        elif ": " in line and name not in ("paired_permutation", "Reshaped branch"):
            places = {"local_gradient": 2, "score_scale": 2}.get(name, 3)
            line = name + ": " + sci(value(line), places)
        solutions.append(line)
    logs["ch01/exercise_solutions"] = solutions
    for name in ["step_01_data", "step_04_model", "exercise_solutions"]:
        logs["ch02/" + name] = recorded(prior, name)
    a = recorded(prior, "step_02_embeddings")
    logs["ch02/step_02_embeddings"] = [
        *a[:2], "Token a gradient: " + sci(value(a[2]), 1),
        "Position 0 gradient: " + sci(value(a[3]), 1), a[4]]
    a = recorded(prior, "step_03_attention")
    logs["ch02/step_03_attention"] = [
        *a[:2], "Max future weight: " + sci(value(a[2]), 2),
        "Row sums: " + sci(value(a[3]), 4), a[4]]
    history = json.loads((A / "reference/ch02/metrics.json").read_text())["history"]
    train = []
    for entry in history:
        train.append(f"{entry['step']:3d}: train {entry['train_nll']:.4e}, valid {entry['valid_nll']:.4e}")
        train.append(f"     sample: {entry['sample']!r}")
    logs["ch02/step_05_train"] = train
    a = recorded(prior, "step_06_diagnostics")
    nll = history[-1]["valid_nll"]
    logs["ch02/step_06_diagnostics"] = [
        *a[:5], f"valid_nll: {nll:.5e}", f"valid_perplexity: {math.exp(nll):.6e}", *a[7:]]
    logs["ch02/window_overlap"] = run(A / "tools/window_overlap.py")
    return {LOGS / (key + ".log"): "\n".join(lines) + "\n" for key, lines in logs.items()}


def check_transcripts(write=False):
    logs = render()
    for path, text in logs.items():
        if write:
            path.write_text(text, encoding="utf-8")
        if text != path.read_text(encoding="utf-8"):
            raise ValueError("Reference transcript mismatch: " + path.name)
    return len(logs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    print(f"Verified {check_transcripts(parser.parse_args().write)} formatted CPU records.")
