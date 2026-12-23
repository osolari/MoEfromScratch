"""Arithmetic checks for Exercises 4.1–4.15, using only the standard library.

No tensor library, checkpoint or trained-model inference is involved. See
tests/test_practice.py for the separate PyTorch experiments.
"""
from fractions import Fraction as Q
from math import ceil, exp, fsum, isclose, log
from struct import pack, unpack


ROWS = [(1, 0), (0, 1), (1, 1), (-1, 1), (2, 0), (0, 2)]
WEIGHTS = [(2, -1), (-1, 2), (1, 1), (-2, -4)]


def near(actual, expected, atol=1e-12):
    assert isclose(actual, expected, abs_tol=atol, rel_tol=0), (actual, expected)


def probabilities(logits):
    values = [exp(x - max(logits)) for x in logits]
    return [v / fsum(values) for v in values]


def route(x):
    scores = [a*x[0] + b*x[1] for a, b in WEIGHTS]
    e = scores.index(max(scores))
    return e, probabilities(scores)[e]


def buckets(ids, experts=4):
    return [[n for n, i in enumerate(ids) if i == e] for e in range(experts)]


def admitted(ids, c):
    return [ids[:n].count(i) < c for n, i in enumerate(ids)]


def losing_logit():
    for last, gate, result in [(0., 1/2, 3), (log(3), 2/5, 12/5)]:
        p = probabilities([log(4), log(2), 0., last])
        assert p.index(max(p)) == 0
        near(p[0], gate)
        near(6*p[0], result)
        near(6*(p[0]/p[0]), 6)


def losing_gradients():
    logits = [log(4), log(2), 0., 0.]
    probs = probabilities(logits)
    expected = [-1., .5, .25, .25]
    near(fsum(expected), 0)
    h = 1e-5
    for i, value in enumerate(expected):
        def sample(step, unit):
            x = logits.copy()
            x[i] += step
            assert x.index(max(x)) == 0
            p = probabilities(x)[0]
            return -4*(p/p if unit else p)

        near(-4*probs[0]*((i == 0) - probs[i]), value)
        near((sample(h, False) - sample(-h, False))/(2*h), value, 1e-9)
        assert sample(h, True) == sample(-h, True) == -4


def rounded_tie():
    logits = [0., 1e-9, 0., 0.]
    p = probabilities(logits)
    near(p[1] - .25, 1.875e-10, 1e-16)
    near(.25 - p[0], 6.25e-11, 1e-16)
    rounded = [unpack("f", pack("f", x))[0] for x in p]
    assert rounded == [.25]*4
    assert logits.index(max(logits)) == p.index(max(p)) == 1
    assert rounded.index(max(rounded)) == 0


def damaged_mask():
    mask = [[int(route(x)[0] == i) for i in range(4)] for x in ROWS]
    assert [sum(row) for row in mask] == [1]*6
    assert [sum(col) for col in zip(*mask)] == [2, 3, 1, 0]
    mask[0][0], mask[1][0] = 0, 1
    assert [sum(col) for col in zip(*mask)] == [2, 3, 1, 0]
    assert [sum(row) for row in mask] == [0, 2, 1, 1, 1, 1]


def inverse_order():
    groups = buckets([1, 2, 0, 3, 1])
    assert groups == [[2], [0, 4], [1], [3]]
    q = [n for group in groups for n in group]
    s = [q.index(n) for n in range(5)]
    assert q == [2, 0, 4, 1, 3] and s == [1, 3, 0, 4, 2]
    values = [10, 20, 30, 40, 50]
    packed = [values[n] for n in q]
    assert [packed[n] for n in s] == values
    assert packed[q[0]] == 50


def feature(e, x):
    return (e + 1)*x*x / (1 + exp(-x))


def misplaced_gate():
    ids, gates = zip(*(route(x) for x in ROWS))
    q = [n for group in buckets(ids) for n in group]
    assert q[1] == 4 and ids[4] == 0
    first = feature(ids[4], ROWS[4][0])
    near(gates[1]*first, 2.4808647445363676)
    near(gates[4]*first, 3.095540891574553)


def gate_adjoint():
    ids, gates = zip(*(route(x) for x in ROWS))
    assert ids[3] == 1

    def objective(values):
        terms = [values[3]*feature(ids[3], x) for x in ROWS[3]]
        return terms[0] - terms[1]

    h = 1e-5
    for j in range(6):
        plus, minus = list(gates), list(gates)
        plus[j] += h
        minus[j] -= h
        value = (objective(plus) - objective(minus))/(2*h)
        near(value, -0.9242343145200196 if j == 3 else 0, 1e-9)


def capacity_threshold():
    ids = [route(x)[0] for x in ROWS]
    for factor, c in [(Q(133, 100), 2), (Q(4, 3), 2), (Q(134, 100), 3)]:
        assert ceil(factor * 6 / 4) == c
        assert admitted(ids, c) == [True]*5 + [c == 3]


def swap_requests():
    ids = [route(x)[0] for x in ROWS]
    order = [0, 5, 2, 3, 4, 1]
    moved = [ids[i] for i in order]
    assert moved == ids
    keep = admitted(ids, 2)
    restored = [admitted(moved, 2)[i] for i in order]
    assert keep.index(False) == 5 and restored.index(False) == 1
    assert [i for i in range(6) if keep[i] != restored[i]] == [1, 5]
    assert all(feature(ids[i], ROWS[i][1]) > 0 for i in [1, 5])


def residual_gradient():
    def scalar(u, z, masked):
        ids = [route(row)[0] for row in z]
        keep = admitted(ids, 2)[5]
        assert not keep
        return fsum(u[5])*(keep if masked else 1)

    h = 1e-5
    for arg in (0, 1):
        for row in range(6):
            for d in range(2):
                def sample(delta, masked):
                    pair = [[list(x) for x in ROWS] for _ in range(2)]
                    pair[arg][row][d] += delta
                    return scalar(*pair, masked)
                near((sample(h, False) - sample(-h, False))/(2*h),
                     int(arg == 0 and row == 5), 1e-9)
                assert sample(h, True) == sample(-h, True) == 0


def equal_peaks():
    cases = [([0, 0, 0, 1, 1, 1], 2, 4), ([0, 0, 0, 1, 2, 3], 1, 3)]
    for ids, drops, idle in cases:
        a = list(map(len, buckets(ids)))
        assert max(a) / (len(ids)/4) == 2
        accepted = sum(admitted(ids, 2))
        assert len(ids) - accepted == drops and 8 - accepted == idle
        assert sum(max(0, 2-v) for v in a) == idle


def equal_means():
    for column, picks, drops in [([.75, .45], [0, 1], 0), ([.6, .6], [0, 0], 1)]:
        rows = [probabilities([log(a), log(1-a)]) for a in column]
        near(fsum(row[0] for row in rows)/2, .6)
        near(fsum(row[1] for row in rows)/2, .4)
        assert all(a != b for a, b in rows)
        ids = [row.index(max(row)) for row in rows]
        assert ids == picks and admitted(ids, 1).count(False) == drops


def group_boundaries():
    groups = [[e]*4 for e in range(4)]
    all_ids = [i for group in groups for i in group]
    assert list(map(len, buckets(all_ids))) == [4]*4
    assert sum(sum(admitted(g, ceil(len(g)/4))) for g in groups) == 4
    assert sum(admitted(all_ids, ceil(len(all_ids)/4))) == 16


def window_isolation():
    z = [1] + [0]*31
    logits = [z[0], -z[0], z[1], -z[1]]
    assert logits == [1, -1, 0, 0]
    ids = [logits.index(max(logits))]*3
    assert admitted(ids, 1)*2 == [True, False, False]*2
    assert admitted(ids*2, 1) == [True] + [False]*5


def retained_targets():
    routed = [-log(p) for p in [.5]*5 + [.125]]
    dense = [-log(3/7)]*6
    near(fsum(routed)/6, (4/3)*log(2))
    near(fsum(dense)/6, log(7/3))
    near(fsum(dense[:5])/5, log(7/3))
    assert fsum(routed[:5])/5 < log(7/3) < fsum(routed)/6


CHECKS = (losing_logit, losing_gradients, rounded_tie, damaged_mask,
          inverse_order, misplaced_gate, gate_adjoint, capacity_threshold,
          swap_requests, residual_gradient, equal_peaks, equal_means,
          group_boundaries, window_isolation, retained_targets)

if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the arithmetic checks are active.")
    for number, check in enumerate(CHECKS, 1):
        check()
        print(f"4.{number}: {check.__name__} PASS")
