"""Compare the frozen decoder audit with the Chapter 5 or 6 PyTorch run.

From the directory containing this project's tools folder, run
    python tools/compare_dispatch.py runs/ch06/NAME/experiments/decoder.csv runs/ch06/NAME/decoder.json
"""
import argparse
import csv
import json
from math import isfinite
from pathlib import Path


CASES = {"16": "full", "8": "8", "4": "4"}
COUNTS = ("targets", "dropped", "partial", "empty")


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def number(value, field):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"Expected a finite number in {field}")
    return value


def compare(oracle, decoder, *, chapter=6):
    if chapter not in (5, 6):
        raise ValueError("Expected Chapter 5 or 6")
    fields = {"targets", "dropped", "empty", "nll", "lost"}
    if chapter == 6:
        fields.update(("partial", "max_abs_error"))
    with Path(oracle).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    audit = unique_pairs((r["case"], r) for r in rows if r["case"] in CASES)
    model = json.loads(Path(decoder).read_text(encoding="utf-8"),
                       object_pairs_hook=unique_pairs)
    if audit.keys() != CASES.keys() or not isinstance(model, dict) or set(model) != set(CASES.values()):
        raise ValueError("Expected capacities 16 (full), 8 and 4 in both files")

    differences = {}
    for capacity, key in CASES.items():
        expected, actual = audit[capacity], model[key]
        if (not isinstance(actual, dict) or set(actual) != fields
                or int(expected["targets"]) != 10288):
            raise ValueError(f"{key} requires the complete evaluation record")
        for field in COUNTS:
            if chapter == 5 and field == "partial":
                continue
            if type(actual[field]) is not int or actual[field] != int(expected[field]):
                raise ValueError(f"{key} {field} differs from the independent count")
        if chapter == 5 and actual["dropped"] - 2*actual["empty"] != int(expected["partial"]):
            raise ValueError(f"{key} implied partial count differs from the audit")
        errors = {}
        for field in ("nll", "lost"):
            want = number(float(expected[field]), field)
            got = number(actual[field], field)
            errors[field] = abs(got-want)
            if errors[field] > 1e-9:
                raise ValueError(f"{key} {field} absolute error {errors[field]:.3e} exceeds 1e-9")
        bounds = [("audit", float(expected["packed_max_error"]))]
        if chapter == 6:
            bounds.append(("PyTorch", actual["max_abs_error"]))
        for label, error in bounds:
            if not 0 <= number(error, label) <= 1e-10:
                raise ValueError(f"{key} invalid {label} logit error {error:.3e}")
        differences[key] = errors
    return differences


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle", type=Path, help="CSV from audit_frozen.py")
    parser.add_argument("decoder", type=Path, help="JSON from step_06_vectorized.py")
    args = parser.parse_args()
    try:
        results = compare(args.oracle, args.decoder)
    except (KeyError, ValueError, TypeError, OverflowError, OSError) as exc:
        parser.error(str(exc))
    print("Case  absolute NLL error  absolute lost mass error")
    for case, values in results.items():
        print(f"{case:4}  {values['nll']:.3e}           {values['lost']:.3e}")
    print("Counts match on 10288 targets in every case.")
