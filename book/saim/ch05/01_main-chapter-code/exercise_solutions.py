"""Arithmetic for Exercises 5.1–5.15 with the Python standard library.

Run this file directly for the worked checks. The last exercise checks
the multipliers of the dense FFN symbolically. The companion tensor tests
in tests/test_practice.py use actual activations and the saved decoder.
"""
from fractions import Fraction as Q
from itertools import combinations
from math import exp, fsum, isclose, log, log1p
from struct import pack, unpack


def near(x, y, tol=1e-12):
    assert isclose(x, y, rel_tol=0, abs_tol=tol), (x, y)


def pair(a):
    return sorted(range(len(a)), key=lambda i: (-a[i], i))[:2]


def sigmoid(x):
    return 1 / (1 + exp(-x))


def diff(fn, point, j, step=1e-5):
    lo, hi = list(point), list(point)
    lo[j] -= step
    hi[j] += step
    return (fn(*hi) - fn(*lo)) / (2 * step)


def masks(ids, c=1, by_slot=False):
    """Rank each request against the other requests for its expert."""
    positions = [(n, j) for n, row in enumerate(ids) for j in range(len(row))]
    if by_slot:
        positions.sort(key=lambda pos: pos[1])
    result = [[False] * len(row) for row in ids]
    for k, (n, j) in enumerate(positions):
        before = sum(ids[i][s] == ids[n][j] for i, s in positions[:k])
        result[n][j] = before < c
    return result


def counts(ids):
    return [sum(i in row for row in ids) for i in range(4)]


def tie_at_cutoff():
    for value, second, expected in [(.15, 3, [1, 3, 2, 2]), (.20, 2, [1, 3, 3, 1])]:
        ids = [pair([.1, .8, value, .2]), [0, 2], [1, 2], [1, 3]]
        assert ids[0] == [1, second]
        assert counts([r[:1] for r in ids]) == [1, 3, 0, 0]
        assert counts(ids) == expected


def equal_macs():
    n, d, experts = 4, 8, 4
    for k, h, stored in [(1, 12, 1152), (2, 6, 576)]:
        weights = d*h + d*h + h*d
        assert experts*weights == stored
        assert n*(d*experts + k*weights) == 1280


def recover_gates():
    p = (3 - Q(3, 2)) / (3 - 1)
    assert p == Q(6, 6 + 2) == Q(3, 4)
    result = [p*a + (1-p)*b for a, b in [(1, 3), (-1, 3)]]
    assert result == [Q(3, 2), 0] and result[1] != Q(1, 2)


def score_scaling():
    def output(a, b):
        return (5*a - b)/(a+b)
    for scale in (1, 2):
        x = [.6/scale, .3/scale]
        near(output(*x), 3)
        for j, v in enumerate([20/9, -40/9]):
            near(diff(output, x, j, 1e-6), scale*v, 1e-9)


def selection_priority():
    original, priority = [60, 55, 40, 30], [60, 55, 40, 70]
    assert pair(original) == [0, 1] and pair(priority) == [3, 0]
    def mix(a):
        u, v = [a[i] for i in pair(priority)]
        return Q(12*u + 3*v, u + v)
    assert mix(original) == 6 and mix(priority) - mix(original) == Q(24, 13)


def joint_reversal():
    ids = [[1, 3], [0, 2], [1, 2], [1, 3]]
    w = [[.8, .2], [.6, .4], [.51, .49], [.7, .3]]
    x = [[1, 0], [0, 1], [1, 1], [-1, 1]]
    keep = masks(ids, 2)
    def reverse(rows):
        return [row[::-1] for row in rows]
    def feature(n, t, order, gates, accepted):
        return fsum((e+1)*t*t*sigmoid(t)*gates[n][j]
                    for j, e in enumerate(order[n]) if accepted[n][j])
    for n, row in enumerate(x):
        for t in row:
            near(feature(n, t, ids, w, keep),
                 feature(n, t, reverse(ids), reverse(w), reverse(keep)))
    near(feature(3, 1, ids, w, keep), 1.2*sigmoid(1))
    near(feature(3, 1, reverse(ids), w, reverse(keep)), 2.8*sigmoid(1))


def first_choice_priority():
    ids = [[2, 1], [1, 3]]
    gates = [[.9, .1], [.75, .25]]
    for by_slot, failed, lost in [(False, (1, 0), .75), (True, (0, 1), .1)]:
        keep = masks(ids, by_slot=by_slot)
        assert [(i, j) for i in range(2) for j in range(2) if not keep[i][j]] == [failed]
        near(gates[failed[0]][failed[1]], lost)


def rejected_score():
    s = 4 * sigmoid(1)
    x = [.7, .3]
    for j, derivative in enumerate([-.3*s, .7*s]):
        near(diff(lambda a, b: b*s/(a+b), x, j), derivative, 1e-9)
        near(diff(lambda a, b: b*s/b, x, j), 0, 1e-9)


def coverage():
    first = [(0, 1), (2, 3), (0, 1), (2, 3)]
    second = [(0, 1), (0, 2), (1, 3), (2, 3)]
    for ids, expected in [(first, [2, 2, 0, 0]), (second, [2, 1, 1, 0])]:
        loads = counts(ids)
        assert loads == [2]*4
        p = [n/8 for n in loads]
        near(-fsum(q*log(q) for q in p), log(4))
        retained = list(map(sum, masks(ids)))
        assert retained == expected and 8-sum(retained) == 4
        assert sum((2-n)*.5 for n in retained)/4 == .5


def price_rejections():
    ids = [(0, 1), (0, 2), (0, 3)]
    mass = []
    for order in (ids, [pair_ids[::-1] for pair_ids in ids]):
        failures = [j for row in masks(order) for j, ok in enumerate(row) if not ok]
        assert len(failures) == 2
        mass.append(sum(Q([9, 1][j], 10) for j in failures)/3)
    assert mass == [Q(3, 5), Q(1, 15)] and mass[0] / mass[1] == 9


def overlaps():
    drops = []
    for other in combinations(range(4), 2):
        first, second = masks([(0, 1), other])
        assert all(first)
        drops.append(2-sum(second))
    assert sorted(drops) == [0, 1, 1, 1, 1, 2]
    assert drops.count(2)/6 == 1/6 and sum(drops)/24 == .25


def underflow():
    x = [-1000., -1000.-log(3)]
    assert all(exp(t)/(1+exp(t)) == 0 for t in x)
    def gate(a, b):
        # For negative logits, log(sigmoid(t)) = t - log(1 + exp(t)).
        u, v = a-log1p(exp(a)), b-log1p(exp(b))
        return 1/(1+exp(v-u))
    near(gate(*x), .75)
    for j, expected in enumerate([.1875, -.1875]):
        near(diff(gate, x, j, 1e-4), expected, 1e-9)


def early_rounding():
    original = [-8195., -8194., -8193., -8192.]
    def half(t):
        return unpack("e", pack("e", t))[0]
    assert half(-8197) == -8200
    rounded = list(map(half, original))
    assert pair(original) == [3, 2]
    assert rounded == [-8192.]*4 and pair(rounded) == [0, 1]
    for x, target in [(original, .73106), (rounded, .5)]:
        u, v = [x[i]-log1p(exp(x[i])) for i in pair(x)]
        near(1/(1+exp(v-u)), target, 5e-6)


def two_copies():
    s = sigmoid(1)
    def output(x, y, left, right):
        a, b = sigmoid(x), sigmoid(y)
        return s*(a*left+b*right)/(a+b)
    at = [2., 1., 1., 1.]
    p = sigmoid(2)/(sigmoid(2)+s)
    grad = [diff(output, at, j) for j in range(4)]
    for value, target in zip(grad, [0, 0, p*s, (1-p)*s]):
        near(value, target, 1e-9)
    near(grad[2]+grad[3], s, 1e-9)


def split_sequence():
    ids = [pair([2, -2, y, -y]) for y in (1, -1, -1)]
    assert ids == [[0, 2], [0, 3], [0, 3]]
    assert counts(ids[:1]) == [1, 0, 1, 0]
    q = sigmoid(1)/(sigmoid(2)+sigmoid(1))
    def multipliers(rows):
        return [(1-q)*left + q*right for left, right in masks(rows)]
    assert multipliers(ids) == [1, q, 0]
    assert multipliers(ids[:1]) + multipliers(ids[1:]) == [1, 1, 0]


CHECKS = (tie_at_cutoff, equal_macs, recover_gates, score_scaling, selection_priority,
          joint_reversal, first_choice_priority, rejected_score, coverage,
          price_rejections, overlaps, underflow, early_rounding, two_copies, split_sequence)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the arithmetic checks are active.")
    for number, check in enumerate(CHECKS, 1):
        check()
        print(f"5.{number}: {check.__name__} PASS")
