"""Validate and compare two complete Chapter 7 training histories.

All request counts, runs, update indices and splits must match exactly.
Floating-point differences use an absolute tolerance of 1e-9.
"""
import argparse
import csv
import math
from pathlib import Path
import re

ARMS = {"task": (0., 0.), "balance": (.1, 0.), "both": (.1, .01)}
FIELDS = "run step split lm aux z total peak empty dropped entropy max_abs m0 m1 m2 m3".split()
COUNTS = ("empty", "dropped", "m0", "m1", "m2", "m3")
REAL = ("lm", "aux", "z", "total", "peak", "entropy", "max_abs")
TOL = 1e-9
EXPECTED = {(run, step, split) for run in ARMS for step in range(21)
            for split in ("train", "valid")}


def parse(row, location):
    if None in row or any(v is None or not v.strip() for v in row.values()):
        raise ValueError(f"{location} incomplete or extra fields")
    for field in ("step", *COUNTS):
        if re.fullmatch(r"0|[1-9][0-9]*", row[field]) is None:
            raise ValueError(f"{location} invalid nonnegative integer in {field}")
        row[field] = int(row[field])
    key = row["run"], row["step"], row["split"]
    if key not in EXPECTED:
        raise ValueError(f"{location} unexpected state {key}")
    for field in REAL:
        value = float(row[field])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{location} invalid {field}")
        row[field] = value
    return key


def check(row, location):
    m = [row[f"m{i}"] for i in range(4)]
    if sum(m) != 256 or max(m) > 128:
        raise ValueError(f"{location} impossible request counts")
    if row["empty"] != m.count(0) or abs(row["peak"]-max(m)/64) > TOL:
        raise ValueError(f"{location} peak or empty count disagrees with requests")
    # Each expert has 8 slots in each of 8 windows. Demand at one expert
    # can reach 16 per window. Packing it as tightly as possible maximizes drops.
    fewest = sum(max(0, n-64) for n in m)
    most = sum(8*(n//16) + max(0, n % 16 - 8) for n in m)
    if not fewest <= row["dropped"] <= most:
        raise ValueError(f"{location} impossible drops for the per-window quota")
    if not min(m)/64-TOL <= row["aux"] <= max(m)/64+TOL:
        raise ValueError(f"{location} auxiliary value outside the weighted range")
    if row["entropy"] > math.log(4) + TOL:
        raise ValueError(f"{location} entropy exceeds log(4)")
    if math.sqrt(row["z"]) > row["max_abs"] + math.log(4) + TOL:
        raise ValueError(f"{location} z-loss exceeds logit bound")
    alpha, beta = ARMS[row["run"]]
    if abs(row["total"] - (row["lm"] + alpha*row["aux"] + beta*row["z"])) > TOL:
        raise ValueError(f"{location} total disagrees with component losses")


def load(path):
    result = {}
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"{path} requires the Chapter 7 CSV header in order")
        for row in reader:
            location = f"{path}, line {reader.line_num}"
            key = parse(row, location)
            if key in result:
                raise ValueError(f"{location} duplicate state {key}")
            check(row, location)
            result[key] = row
    if result.keys() != EXPECTED:
        raise ValueError(f"{path} incomplete history, first missing state {min(EXPECTED-result.keys())}")
    for split in ("train", "valid"):
        base = result["task", 0, split]
        for run in ("balance", "both"):
            start = result[run, 0, split]
            for field in COUNTS + REAL:
                if field != "total" and abs(base[field]-start[field]) > TOL:
                    raise ValueError(f"{path} unmatched initialization for {split} {field}")
    return result


def compare(reference, candidate):
    left, right = load(reference), load(candidate)
    maximum = dict.fromkeys(REAL, 0.)
    for key, base in left.items():
        actual = right[key]
        for field in COUNTS:
            if actual[field] != base[field]:
                raise ValueError(f"{key} {field} count differs")
        for field in REAL:
            error = abs(actual[field]-base[field])
            maximum[field] = max(maximum[field], error)
            if error > TOL:
                raise ValueError(f"{key} {field} absolute error {error:.3e} exceeds {TOL:.1e}")
    return maximum


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Expected training.csv")
    parser.add_argument("candidate", type=Path, help="New training.csv")
    args = parser.parse_args()
    try:
        errors = compare(args.reference, args.candidate)
    except (ValueError, OSError, csv.Error, OverflowError) as exc:
        parser.error(str(exc))
    print(f"Matched {len(EXPECTED)} records with exact counts.")
    print("Field    maximum absolute error")
    for field, error in errors.items():
        print(f"{field:8} {error:.3e}")
