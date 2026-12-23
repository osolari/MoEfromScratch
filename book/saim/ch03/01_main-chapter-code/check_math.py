"""Independent arithmetic for the six worked examples. No model execution.

Run python check_math.py N (1 to 6) or omit N for all checks.
Use --csv FILE to save the step-size experiment in Section 3.5.
"""
import argparse
import csv
import json
from math import exp, isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
Z = [(1, 0), (0, 1), (1, 1), (-1, 1)]
W = [(2, -1), (-1, 2), (1, 1), (-2, -4)]
L = [[sum(x*y for x, y in zip(z, w, strict=True)) for w in W] for z in Z]
ROUTES = [(0, 2), (1, 2), (2, 0), (1, 2)]


def sigma(x):
    return 1 / (1 + exp(-x))


def near(actual, expected):
    assert isclose(actual, expected, abs_tol=1e-14, rel_tol=0), (actual, expected)


def fmt(xs, p=3):
    return "[" + ", ".join(f"{x:.{p}e}" for x in xs) + "]"


def pair(logits):
    # Rank by affinity, then by smaller ID. Only used for four experts.
    s = [sigma(x) for x in logits]
    i, j = sorted(range(4), key=lambda e: (-s[e], e))[:2]
    return (i, j), (s[i]/(s[i]+s[j]), s[j]/(s[i]+s[j]))


def bank():
    r = sigma(1)
    near(r, 0.7310585786300049)
    print("First feature, experts 0 to 3:", fmt([r, 2*r, 3*r, 4*r]))
    print("Weights per expert:", 3*2*2, "  Bank:", 4*3*2*2)


def projection():
    # A transpose preserves the diagonal. Compare asymmetric entries as well.
    assert (L[3][0], L[0][3]) == (-3, -2)
    assert L == [[2, -1, 1, -2], [-1, 2, 1, -4], [1, 1, 2, -6], [-3, 3, 0, -2]]
    near(sum(map(sigma, L[0])), 2)
    print("Row  Logits            Sigmoid affinities")
    for n, row in enumerate(L):
        print(f" {n}   {str(row):18}{fmt(map(sigma, row))}")

    # Renormalizing two retained softmax weights cancels the full denominator.
    for shift, expected in [(0, 0.5464491031607007), (1, 0.5195751544086155)]:
        row = [x + shift for x in L[0]]
        ids, g = pair(row)
        assert ids == (0, 2)
        soft = exp(row[0]) / (exp(row[0]) + exp(row[2]))
        near(soft, sigma(1))
        near(g[0], expected)
        print(f"Shift +{shift}, gate on 0: sigmoid {g[0]:.5e}, softmax {soft:.5e}")


def selection():
    print("Row  IDs      Gates")
    for n, row in enumerate(L):
        ids, g = pair(row)
        assert ids == ROUTES[n]
        near(sum(g), 1)
        print(f" {n}   {list(ids)}   {fmt(g)}")

    rows = [[1, x, 2, -6] for x in (0.99, 1, 1.01)]
    assert [pair(row)[0] for row in rows] == [(2, 0), (2, 0), (2, 1)]
    values = [objective(row) for row in rows]
    near(values[0], values[1])
    near(values[2], 1.8611178923051397)
    # At the right limit slot 1 keeps its weight, but uses expert 1 in place of 0.
    p, q = pair(L[2])[1]
    right = (3*p + 2*q) * sigma(1)
    jump = right - values[1]
    near(jump, q * sigma(1))
    print("Row 2 at .99, 1, 1.01:", fmt(values, 5))
    print(f"Right limit: {right:.5e}   Jump: {jump:.5e}")


def combination():
    # Every expert is a scalar multiple of one base function in this example.
    expected = [(1.3942031265894093, 0.), (0., 1.7936894312397123),
                (1.5300311879306103, 1.5300311879306103),
                (0.6304569208554788, 1.7137595915876906)]
    calls = [0] * 4
    for n, (row, z) in enumerate(zip(L, Z, strict=True)):
        ids, g = pair(row)
        assert ids == ROUTES[n]
        factor = sum((i+1)*w for i, w in zip(ids, g))
        f = [factor*x*x*sigma(x) for x in z]
        for i in ids:
            calls[i] += 1
        for actual, target in zip(f, expected[n], strict=True):
            near(actual, target)
        print(f"Row {n}  {list(ids)}   {fmt(f)}")
    assert calls == [2, 2, 4, 0]
    print("Assignments:", calls)

    p, q = pair(L[0])[1]
    swapped = (q + 3*p) * sigma(1)
    near(swapped - expected[0][0], 2*(p-q)*sigma(1))
    assert swapped > expected[0][0]
    print(f"Row 0, first feature with gates swapped: {swapped:.5e}")


def objective(logits):
    ids, g = pair(logits)
    # Rows 0 and 2 both start with a one. Use the first output coordinate.
    return sum(w*(i+1)*sigma(1) for i, w in zip(ids, g))


def derivatives():
    a, b = sigma(2), sigma(1)
    f = objective(L[0])
    return [a*(1-a)*(b-f)/(a+b), 0., b*(1-b)*(3*b-f)/(a+b), 0.]


def difference(row, e, h):
    plus, minus = L[row].copy(), L[row].copy()
    plus[e] += h
    minus[e] -= h
    if row == 0:
        assert pair(minus)[0] == pair(plus)[0] == (0, 2)
    elif (row, e) == (2, 1):
        assert pair(minus)[0] == (2, 0) and pair(plus)[0] == (2, 1)
    return (objective(plus) - objective(minus))/(2*h)


def sweep():
    target = derivatives()[0]
    for power in range(1, 15):
        h = 10.**(-power)
        d = difference(0, 0, h)
        yield dict(h=h, analytic=target, central=d, error=abs(d-target),
                   across_tie=difference(2, 1, h))


def gradients():
    grad = derivatives()
    print("Row 0 derivatives:", fmt(grad, 5))
    err = max(abs(difference(0, i, 1e-5)-v) for i, v in enumerate(grad))
    assert err < 1e-9
    print(f"Max error at h=1e-05: {err:.2e}")
    print("Across row 2 tie, h=1e-05:", f"{difference(2, 1, 1e-5):.3e}")
    assert difference(2, 1, 1e-5) > 1e4

    # With x = [1, 0], a unit SGD step changes only column 0 of W.
    updated = [(a - d, b) for (a, b), d in zip(W, grad, strict=True)]
    logits = [a for a, _ in updated]
    ids, gates = pair(logits)
    new_j = objective(logits)
    assert ids == (0, 2) and gates[0] > pair(L[0])[1][0]
    assert new_j < objective(L[0])
    near(gates[0], 0.5544195406675343)
    near(new_j, 1.3825494131597993)
    print("Updated logits:", fmt(logits, 5))
    print("Gates on [0, 2]:", fmt(gates, 5), f"  J: {new_j:.5e}")


def copies():
    record = json.loads((ROOT/"reference/ch02/metrics.json").read_text())
    cfg = record["config"]
    d, h = cfg["width"], cfg["hidden"]
    assert [record["alphabet"].index(c) for c in "ada "] == [3, 6, 3, 0]
    assert (d, h, cfg["layers"]) == (32, 64, 2)
    vocab = cfg["vocab"]
    dense = (2*vocab + cfg["context"])*d + 2*d
    dense += cfg["layers"] * (4*d*d + 3*d*h + 4*d)
    branch = 3*d*h
    params = dense + 3*branch + 4*d
    assert (dense, params) == (23168, 41728)
    for row in L:
        near(sum(pair(row)[1]), 1)
    print("Dense parameters:", dense, "  Converted:", params)
    print("Last FFN weights:", branch, "  Expert bank:", 4*branch)
    print("Router weights:", 4*d, "  Selected FFN MACs/token:", 2*branch)

    # Illustrative contributions for one parameter, independent of decoder data.
    contributions = [2., -1.]
    grads = [0.] * 4
    for row, value in zip(L[:2], contributions):
        ids, gates = pair(row)
        for expert, gate in zip(ids, gates):
            grads[expert] += value * gate
    p = pair(L[0])[1][0]
    for actual, target in zip(grads, [2*p, -p, 1-p, 0.], strict=True):
        near(actual, target)
    near(sum(grads), sum(contributions))
    print("Example clone gradients:", fmt(grads))
    print(f"Sum: {sum(grads):.3e}   Dense: {sum(contributions):.3e}")


CHECKS = (bank, projection, selection, combination, gradients, copies)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the arithmetic checks are active.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=int, nargs="?", choices=range(1, 7))
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    for i, check in enumerate(CHECKS, 1):
        if args.step in (None, i):
            check()
    if args.csv:
        rows = list(sweep())
        with args.csv.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
