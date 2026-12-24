import json
from math import fsum
from pathlib import Path
from step_01_plan import SEEDS

REF = Path(__file__).resolve().parents[2] / "reference/ch11"


def endpoints(rows, arm):
    out = {}
    for r in rows:
        if (r["arm"], r["split"], r["step"]) != (arm, "valid", 48):
            continue
        seed = r["seed"]
        if seed in out or r["targets"] != 192:
            raise ValueError("Check duplicates and targets")
        out[seed] = r
    if set(out) != set(SEEDS):
        raise ValueError("Check seed coverage")
    return out


def paired(rows, left, right, key):
    a, b = endpoints(rows, left), endpoints(rows, right)
    return [a[s][key] - b[s][key] for s in SEEDS]


def describe(values):
    avg = fsum(values)/len(values)
    return avg, min(values), max(values)


def leave_one_out(values):
    return [(fsum(values)-x)/(len(values)-1) for x in values]


def read(name):
    path = REF / (name + ".jsonl")
    return list(map(json.loads, path.read_text().splitlines()))


def quotas(rows, sweep):
    ref = endpoints(rows, "bias")
    caps = (3, 6, 9, 12)
    if len(sweep) != len(caps)*len(ref):
        raise ValueError("Check quota row count")
    groups = {}
    for c in caps:
        group = [r for r in sweep if r["capacity"] == c]
        by_seed = endpoints(group, "bias")
        if c == 6 and any(by_seed[s] != dict(ref[s], capacity=c)
                          for s in SEEDS):
            raise ValueError("Quota six must replay Bias")
        groups[c] = list(by_seed.values())
    return groups


if __name__ == "__main__":
    rows = read("runs")
    for key in ("lm", "drop"):
        d = paired(rows, "bias", "shared", key)
        print(key, *(f"{x:+.4e}" for x in describe(d)))
        print("Lower", sum(x < 0 for x in d), "of", len(d))
        avgs = leave_one_out(d)
        print(f"Delete one {min(avgs):+.4e} to {max(avgs):+.4e}")

    sweep = read("capacity")
    for c, r in quotas(rows, sweep).items():
        lost = sum(x["rejected"] for x in r)
        mean = fsum(x["lm"] for x in r)/len(r)
        print(f"Quota {c:2}  rejected {lost:3}  LM {mean:.5e}")
