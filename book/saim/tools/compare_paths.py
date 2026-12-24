"""Check the complete routing and decoder records written by Chapter 5."""
import argparse
import json
from pathlib import Path

import compare_dispatch


ROOT = Path(__file__).resolve().parents[1]
PANELS = {"worked": 4, "sampled": 16}
COUNTS = ("k", "c", "dropped", "partial", "empty")
METRICS = ("entropy", "lost", "peak")
FIELDS = {*COUNTS, *METRICS, "loads"}


def routing(path):
    data = json.loads(path.read_text(encoding="utf-8"),
                      object_pairs_hook=compare_dispatch.unique_pairs)
    if not isinstance(data, dict) or data.keys() != PANELS.keys():
        raise ValueError(f"{path.name} requires both routing panels")
    for panel, n in PANELS.items():
        cases = [(k, c) for k in (1, 2) for c in (n//4, n//2)]
        if not isinstance(data[panel], list) or len(data[panel]) != len(cases):
            raise ValueError(f"{panel} requires four routing records")
        for case, row in zip(cases, data[panel], strict=True):
            if not isinstance(row, dict) or row.keys() != FIELDS:
                raise ValueError(f"{panel} {case} has incorrect routing fields")
            if (any(type(row[key]) is not int for key in COUNTS)
                    or (row["k"], row["c"]) != case):
                raise ValueError(f"{panel} {case} has incorrect controls or counts")
            loads = row["loads"]
            if (not isinstance(loads, list) or len(loads) != 4
                    or any(type(x) is not int or x < 0 for x in loads)
                    or sum(loads) != n * row["k"]):
                raise ValueError(f"{panel} {case} requires four valid expert loads")
            for key in METRICS:
                compare_dispatch.number(row[key], key)
    return data


def compare(folder, oracle):
    scalar = routing(folder / "scalar.json")
    tensor = routing(folder / "comparison.json")
    maximum = 0.
    for panel in PANELS:
        for a, b in zip(scalar[panel], tensor[panel], strict=True):
            for field in (*COUNTS, "loads"):
                if a[field] != b[field]:
                    raise ValueError(f"{panel} {field} differs between implementations")
            for field in METRICS:
                error = abs(a[field] - b[field])
                if error > 1e-13:
                    raise ValueError(f"{panel} {field} differs by {error:.3e}")
                maximum = max(maximum, error)
    decoder = compare_dispatch.compare(oracle, folder / "decoder.json", chapter=5)
    return {"routing_max_abs_error": maximum, "decoder": decoder}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Chapter 5 run directory")
    parser.add_argument("--oracle", type=Path, default=ROOT / "reference/ch06/decoder.csv")
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.folder, args.oracle), indent=2))
    except (ValueError, KeyError, TypeError, OverflowError, OSError) as exc:
        parser.error(str(exc))
