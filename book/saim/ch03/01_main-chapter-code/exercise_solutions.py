"""Independent arithmetic checks for Chapter 3. No model or checkpoint is loaded."""
from copy import deepcopy
from fractions import Fraction as Q
from itertools import accumulate, product
from math import exp, isclose, log


def sigmoid(x):
    return 1 / (1 + exp(-x))


def near(x, y):
    assert isclose(x, y, abs_tol=1e-10, rel_tol=1e-9), f"{x:.6e} vs {y:.6e}"


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def project(weights, x):
    return [dot(row, x) for row in weights]


def choose(scores, k=2):
    """Break ties by expert ID. Use a positive selected sum."""
    assert 1 <= k <= len(scores)
    ids = sorted(range(len(scores)), key=lambda e: (-scores[e], e))[:k]
    total = sum(scores[i] for i in ids)
    assert total > 0
    return ids, [scores[i] / total for i in ids]


def copy_or_alias():
    identity = [[1, 0], [0, 1]]
    hidden = [sigmoid(1), 0]
    copies = [deepcopy(identity) for _ in range(4)]
    shared = [deepcopy(identity)] * 4
    for bank, count, expected in [(copies, 4, [1]), (shared, 1, [0, 1, 2, 3])]:
        assert len({id(matrix) for matrix in bank}) == count
        before = [project(w, hidden) for w in bank]
        bank[1][0][0] = 0
        after = [project(w, hidden) for w in bank]
        assert [i for i in range(4) if before[i] != after[i]] == expected
        assert all(after[i] == [0, 0] for i in expected)


def wider_hidden():
    old = [[1, 0], [0, 1]]
    new = [row + [0] for row in old]
    for z in ROWS:
        hidden = [x * x * sigmoid(x) for x in z]
        extra = sum(z) ** 2 * sigmoid(sum(z))
        assert project(new, hidden + [extra]) == project(old, hidden)
    assert 4 * (3 * 2 * 3 - 3 * 2 * 2) == 24


ROWS = [(1, 0), (0, 1), (1, 1), (-1, 1)]
ROUTER = [(2, -1), (-1, 2), (1, 1), (-2, -4)]


def route(z, k=2):
    return choose([sigmoid(v) for v in project(ROUTER, z)], k)


def token_order():
    flat = [ROWS[b * 2 + t] for b in range(2) for t in range(2)]
    swapped = [ROWS[b * 2 + t] for t in range(2) for b in range(2)]
    assert project(ROUTER, flat[1]) == [-1, 2, 1, -4]
    assert project(ROUTER, swapped[1]) == [1, 1, 2, -6]
    assert len(flat) == len(swapped) == 4


def common_shift():
    for a, b, gates in [(log(3), 0, (3/5, 2/5)), (0, -log(3), (2/3, 1/3))]:
        assert sigmoid(a) > sigmoid(b)
        for x, gate, softmax in zip((a, b), gates, (3/4, 1/4), strict=True):
            near(sigmoid(x) / (sigmoid(a) + sigmoid(b)), gate)
            near(exp(x) / (exp(a) + exp(b)), softmax)


def expert(e, z):
    return [(e + 1) * u * sigmoid(u) * u for u in z]


def zero_input():
    assert [sigmoid(v) for v in project(ROUTER, (0, 0))] == [0.5] * 4
    ids, gates = route((0, 0))
    assert ids == [0, 1] and gates == [0.5, 0.5]
    # Every expert in the example has zero output at zero input.
    for pair in ([0, 1], [3, 2]):
        outputs = [expert(e, (0, 0)) for e in pair]
        assert [dot(gates, col) for col in zip(*outputs)] == [0, 0]


def selection_margin():
    # Count hundredths to avoid rounding at the boundary of a tie.
    scores = [40, 60, 90, 10]
    assert scores[2] - 9 > scores[1] + 9
    assert scores[1] - 9 > max(scores[0], scores[3]) + 9
    assert choose(scores)[0] == [2, 1]
    for signs in product((-9, 9), repeat=4):
        moved = [a + b for a, b in zip(scores, signs, strict=True)]
        assert choose(moved)[0] == [2, 1]
    # The first tie changes membership. The second only changes slot order.
    for moved, bound, ids in [([50, 50, 90, 10], 10, [2, 0]),
                              ([40, 75, 75, 10], 15, [1, 2])]:
        assert max(abs(a - b) for a, b in zip(scores, moved, strict=True)) == bound
        assert choose(moved)[0] == ids


def third_slot():
    scores = [Q(i, 100) for i in (60, 30, 10, 5)]
    old, two = choose(scores, 2)
    new, three = choose(scores, 3)
    assert old == [0, 1] and new == [0, 1, 2]
    assert two == [Q(2, 3), Q(1, 3)]
    assert three == [Q(3, 5), Q(3, 10), Q(1, 10)]
    total = sum(scores[i] for i in old)
    extra = scores[new[-1]]
    factor = total / (total + extra)
    assert factor == Q(9, 10)
    assert three[:2] == [g * factor for g in two]
    assert three[2] == 1 - factor
    assert two[0] / two[1] == three[0] / three[1] == 2


def loads(records):
    return [sum(e in ids for ids, _ in records) for e in range(4)]


def swapped_records():
    records = [route(z) for z in ROWS]
    swapped = [records[1], records[0], *records[2:]]
    assert loads(records) == loads(swapped) == [2, 2, 4, 0]
    assert [g for _, g in records] == [g for _, g in swapped]
    assert records[0][0] == [0, 2] and swapped[0][0] == [1, 2]

    def first_feature(record):
        ids, gates = record
        return dot(gates, [expert(e, ROWS[0])[0] for e in ids])

    delta = first_feature(swapped[0]) - first_feature(records[0])
    near(delta, records[0][1][0] * sigmoid(1))
    assert round(delta, 4) == 0.3995


def fresh_accumulator():
    gates = [Q(3, 4), Q(1, 4)]
    contributions = [[w * v for w, v in zip(gates, row, strict=True)]
                     for row in ([4, 8], [-4, 8])]
    assert [sum(row) for row in contributions] == [5, -1]
    assert [row[-1] for row in contributions] == [2, 2]
    assert list(accumulate(map(sum, contributions))) == [5, 4]

    # Row 1 alone starts from zero. The faulty loop carries over row 0.
    def mixture(z):
        ids, w = route(z)
        return dot(w, [expert(e, z)[0] for e in ids])

    first, second = map(mixture, ROWS[:2])
    assert first > 0 and second == 0
    assert second != first + second


def projection_cost():
    expert = 3 * 2 * 2
    router = 4 * 2
    totals = []
    for k, expected in [(1, [1, 2, 1, 0]), (2, [2, 2, 4, 0]), (4, [4] * 4)]:
        counts = loads([route(z, k) for z in ROWS])
        assert counts == expected
        totals.append(sum(counts) * expert + len(ROWS) * router)
    assert totals == [80, 128, 224]
    assert [Q(t, totals[-1]) for t in totals[:2]] == [Q(5, 14), Q(4, 7)]


def gate_derivatives():
    # Only two experts exist, so the selected set is fixed.
    def loss(a, b):
        u, v = sigmoid(a), sigmoid(b)
        return (u + 6 * v) / (u + v)

    a, b, h = log(3), 0, 1e-5
    value = loss(a, b)
    near(value, 3)
    scores = [sigmoid(a), sigmoid(b)]
    analytic = [(v - value) * s * (1 - s) / sum(scores)
                for v, s in zip((1, 6), scores, strict=True)]
    measured = [(loss(a+h, b) - loss(a-h, b)) / (2*h),
                (loss(a, b+h) - loss(a, b-h)) / (2*h)]
    for d, m, expected in zip(analytic, measured, (-3/10, 3/5), strict=True):
        near(d, expected)
        assert abs(d - m) < 1e-9


def loss_direction():
    def mixture(p):
        return [p * u + (1-p) * v for u, v in zip((2, 1), (2, 5))]
    x, y = mixture(Q(1, 4)), mixture(Q(3, 4))
    assert x == [2, 4] and y == [2, 2]
    assert [(b - a) / Q(1, 2) for a, b in zip(x, y, strict=True)] == [0, -4]


def shared_gradient():
    scale = Q(3, 10)
    first = [-scale, 0]
    for z, expected in [([1, 0], [0, 0]), ([1, 1], [0, scale])]:
        second = [scale * feature for feature in z]
        assert [a + b for a, b in zip(first, second, strict=True)] == expected


def perturb_one_clone():
    ids, weights = route(ROWS[0])
    assert ids == [0, 2]
    hidden = [sigmoid(1), 0]
    base = [[1, 0], [0, 1]]
    changed = [[2, 0], [0, 1]]
    before, after = (project(w, hidden)[0] for w in (base, changed))
    near(after - before, sigmoid(1))
    for residual in (0, 3):
        original = residual + dot(weights, [before, before])
        edited = residual + dot(weights, [before, after])
        assert round(edited - original, 4) == 0.3316
        near((edited - original) / (after - before), weights[1])
    assert round(weights[1], 5) == 0.45355


def top_one_loads():
    one = [route(z, 1) for z in ROWS]
    assert [ids[0] for ids, _ in one] == [0, 1, 2, 1]
    assert loads(one) == [1, 2, 1, 0]
    assert all(g == [1] for _, g in one)
    assert sum(max(count - 1, 0) for count in loads(one)) == 1
    occupied = {ids[0] for ids, _ in one[:3]}
    ranked, _ = route(ROWS[3], 4)
    assert ranked == [1, 2, 3, 0]
    assert ranked[0] in occupied and ranked[1] in occupied
    assert ranked[2] not in occupied


CHECKS = (copy_or_alias, wider_hidden, token_order, common_shift, zero_input,
          selection_margin, third_slot, swapped_records, fresh_accumulator,
          projection_cost, gate_derivatives, loss_direction, shared_gradient,
          perturb_one_clone, top_one_loads)

if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the arithmetic checks are active.")
    for number, check in enumerate(CHECKS, 1):
        check()
        print(f"3.{number}: {check.__name__} PASS")
