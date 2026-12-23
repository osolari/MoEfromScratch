"""Scalar arithmetic for Chapter 4. No tensor code or decoder execution.

Run python check_math.py 1 through 6, or omit the number for all six checks.
Use --csv FILE to save the four synthetic histograms from Section 4.5.
"""
import argparse
import csv
import json
from math import ceil, exp, fsum, isclose, log
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
X = [(1, 0), (0, 1), (1, 1), (-1, 1), (2, 0), (0, 2)]
W = [(2, -1), (-1, 2), (1, 1), (-2, -4)]
N, E = len(X), len(W)
LOGITS = [[x*a + y*b for a, b in W] for x, y in X]
WINNERS = [0, 1, 2, 1, 0, 1]
CASES = {
    "balanced": [0, 1, 2, 3, 0, 1],
    "worked": WINNERS,
    "skewed": [0, 1, 2, 0, 0, 0],
    "collapsed": [0, 0, 0, 0, 0, 0],
}


def near(a, b, tol=1e-14):
    assert isclose(a, b, abs_tol=tol, rel_tol=0), (a, b)


def fmt(values, places=4):
    return "[" + ", ".join(f"{v:.{places}e}" for v in values) + "]"


def choose(row):
    # The first occurrence resolves equal maxima in favor of the smaller ID.
    peak = max(row)
    e = row.index(peak)
    weights = [exp(v - peak) for v in row]
    total = fsum(weights)
    return e, [v / total for v in weights]


def expert(e, x):
    return (e+1)*x*x / (1+exp(-x))


def choices():
    picks = [choose(row) for row in LOGITS]
    ids = [i for i, _ in picks]
    assert ids == WINNERS
    return ids, [p[i] for i, p in picks]


def gates():
    ids, p = choices()
    print("Winners:", ids)
    print("Gates, rows 0-2:", fmt(p[:3], 4))
    print("Gates, rows 3-5:", fmt(p[3:], 4))
    i, probs = choose(LOGITS[0])
    near(probs[0], 1/(1+exp(-3)+exp(-1)+exp(-4)))
    near(fsum(probs), 1)
    j = p[0]*expert(i, X[0][0])
    analytic = [j*((e == i) - q) for e, q in enumerate(probs)]
    near(fsum(analytic), 0)
    assert analytic[0] > 0 and all(v < 0 for v in analytic[1:])

    def objective(e, delta, unit):
        row = LOGITS[0].copy()
        row[e] += delta
        winner, values = choose(row)
        assert winner == i
        gate = values[winner]
        return (gate/gate if unit else gate)*expert(winner, X[0][0])

    h = 1e-5
    def differences(unit):
        return [(objective(e, h, unit) - objective(e, -h, unit))/(2*h)
                for e in range(E)]

    measured = differences(False)
    for a, b in zip(analytic, measured, strict=True):
        near(a, b, 1e-9)
    assert differences(True) == [0.]*E
    print(f"Row 0, feature 0: retained {j:.5e}   unit {expert(i, 1):.5e}")
    print("dJ/dL:", fmt(analytic, 5))
    print("At h=1e-05, max error < 1e-09. Unit gate: all zero.")


def groups():
    ids, _ = choices()
    mask = [[int(i == e) for e in range(E)] for i in ids]
    assert all(sum(row) == 1 for row in mask)
    buckets = [[n for n, v in enumerate(col) if v] for col in zip(*mask)]
    assert buckets == [[0, 4], [1, 3, 5], [2], []]
    packed = [n for bucket in buckets for n in bucket]
    assert sorted(packed) == list(range(N))
    inverse = [packed.index(n) for n in range(N)]
    assert inverse == [0, 2, 5, 3, 1, 4]
    slots = [sum(row[e] for row in mask[:n]) for n, e in enumerate(ids)]
    assert slots == [0, 0, 0, 1, 1, 2]
    print("Mask row sums:", list(map(sum, mask)))
    print("Buckets:", buckets, "  Loads:", list(map(len, buckets)))
    print("Packed:", packed, "  Inverse:", inverse)
    print("Slots:", slots)


def dispatch():
    ids, p = choices()
    # Direct row order provides an independent check on gathering and scattering.
    expected = [(0.509100046564151, 0.), (0., 1.0295546495668495),
                (1.2632814237563332, 1.2632814237563332),
                (0.5079140029762332, 1.3806534047101882),
                (3.095540891574553, 0.), (0., 6.192873663166591)]
    for n, (z, i, gate) in enumerate(zip(X, ids, p, strict=True)):
        output = [gate*expert(i, x) for x in z]
        for actual, target in zip(output, expected[n], strict=True):
            near(actual, target)
        print(f"Row {n}  expert {i}  {fmt(output)}")
    d = h = 2
    router, bank = N*d*E, N*3*d*h
    assert (len(set(ids)), router, bank) == (3, 48, 72)
    print(f"Calls: {len(set(ids))}   Rows: {N}   Projection MACs: {router+bank}")


def admit(ids, c):
    # Literal first-come policy, independent of the mask implementation.
    attempted, accepted = [0]*E, [0]*E
    lost = []
    for n, e in enumerate(ids):
        attempted[e] += 1
        if accepted[e] < c:
            accepted[e] += 1
        else:
            lost.append(n)
    return attempted, accepted, lost


def capacity():
    ids, p = choices()
    c = ceil(N/E)
    a, b, lost = admit(ids, c)
    assert c == 2 and a == [2, 3, 1, 0] and b == [2, 2, 1, 0]
    assert lost == [5] and p[1] < p[5] < p[3]
    idle = [c-v for v in b]
    assert sum(idle) == E*c - N + len(lost)
    print(f"Capacity: {c}   Attempted: {a}   Accepted: {b}")
    print(f"Dropped rows: {lost}   Idle slots: {idle}")
    print("Row 5, feature 1 before and after:", fmt([p[5]*expert(ids[5], 2), 0.]))
    _, kept, overflow = admit(CASES["skewed"], c)
    assert kept == [2, 1, 1, 0] and overflow == [4, 5]
    print(f"Skewed case, accepted: {kept}   Dropped rows: {overflow}")


def histogram():
    # All four cases use synthetic logits. The worked case reuses only the IDs.
    for name, targets in CASES.items():
        picks = [choose([2*int(k == e) for e in range(E)]) for k in targets]
        ids = [i for i, _ in picks]
        assert ids == targets
        a, b, lost = admit(ids, ceil(N/E))
        assert sum(a) == N == sum(b) + len(lost)
        for e in range(E):
            mean = fsum(p[e] for _, p in picks)/N
            near(mean, (a[e]*exp(2) + N - a[e])/(N*(exp(2)+E-1)))
            yield dict(case=name, expert=e, attempted=a[e], accepted=b[e],
                       dropped=a[e]-b[e], mean_probability=mean)


def loads():
    rows = list(histogram())
    print("Case        Requests      Drops  Peak/mean  Entropy    Warn")
    for case, target in zip(CASES, [0, 1, 2, 4], strict=True):
        data = [r for r in rows if r["case"] == case]
        a = [r["attempted"] for r in data]
        drops = sum(r["dropped"] for r in data)
        assert drops == target
        near(fsum(r["mean_probability"] for r in data), 1)
        ratio = max(a)/(N/E)
        entropy = fsum((v/N)*log(N/v) for v in a if v)
        warning = "yes" if ratio > 2 else "no"
        print(f"{case:10}  {a}    {drops}    {ratio:.3e}  {entropy:.3e}   {warning}")
    winner, probs = choose([0]*E)
    assert winner == 0 and probs == [.25]*E


def controls():
    # One copy of expert 0 per ID. This uses the two-feature probe only.
    ids, p = choices()
    _, _, lost = admit(ids, ceil(N/E))
    print("Feature 1 (copies)      Dense      Unit       Retained   Capped")
    for n, z in enumerate(X):
        dense = expert(0, z[1])
        unit, prob = p[n]/p[n]*dense, p[n]*dense
        capped = 0. if n in lost else prob
        near(unit, dense)
        if n in (1, 5):
            near(prob, 0.5147773247834247 if n == 1 else 3.0964368315832955)
            near(capped, prob if n == 1 else 0.)
            print(f"Row {n}                   {dense:.4e} {unit:.4e} {prob:.4e} {capped:.4e}")

    record = json.loads((ROOT/"reference/ch02/metrics.json").read_text())
    cfg = record["config"]
    d, h, t = cfg["width"], cfg["hidden"], cfg["context"]
    count = record["valid_windows"]
    params = (2*cfg["vocab"] + t)*d + 2*d
    params += cfg["layers"]*(4*d*d + 3*d*h + 4*d)
    routed = params + (E-1)*3*d*h + E*d
    assert (count, count*t, ceil(t/E)) == (643, 10288, 4)
    assert (params, routed) == (23168, 41728)
    print(f"Windows: {count}   Targets: {count*t}   Capacity per expert per window: {ceil(t/E)}")
    print(f"Parameters, dense: {params}   Routed: {routed}")


CHECKS = (gates, groups, dispatch, capacity, loads, controls)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the arithmetic checks are active.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=int, nargs="?", choices=range(1, 7))
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    for index, check in enumerate(CHECKS, 1):
        if args.step in (None, index):
            check()
    if args.csv:
        data = list(histogram())
        with args.csv.open("x", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=data[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
