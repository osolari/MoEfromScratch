"""Worked checks for Chapter 12 using the scalar decoder and standard library."""
from collections import Counter
from dataclasses import replace
from itertools import combinations
import json
from math import isclose

from decoder import Decoder
from source import C, D, E, REF12, checkpoint
from step_02_batch import loads, profile
from step_03_cost import L, R, macs, memory
from step_04_traffic import exchange
from step_05_compare import MODELS, ledger
from step_06_benchmark import summarize, verify


def placements(events):
    """Return (placement, peak, bytes) for every two-expert subset of A."""
    for local in combinations(range(E), 2):
        _, work, volume = exchange(events, local)
        yield local, max(work), volume


def solve():
    if not __debug__:
        raise RuntimeError("Please enable assertions")
    data = json.loads((REF12 / "study.json").read_text())
    state = checkpoint(17)
    model = Decoder(state)

    # 1. The fifth emission requires the first rolling-window rebuild.
    fresh, cached = verify(model, 1, 5)
    assert [x["work"] for x in fresh] == [9, 10, 11, 12, 12]
    assert [x["work"] for x in cached] == [9, 1, 1, 1, 12]
    assert [sum(x["work"] for x in path) for path in (fresh, cached)] == [54, 24]

    # 2. Ordered gates recover the order of the two original affinities.
    q = cached[0]["routes"][0]
    b = state[1][1]
    assert q["ids"] == [3, 2] and q["gates"][0] < q["gates"][1]
    assert isclose(b[3]-b[2], .01) and isclose(b[2], .07)
    # Because 2 wins a tie, selection of 3 first implies s2 - s3 < b3 - b2.

    # 3. Replay the admissions against the per-sequence counters.
    used = q["used"].copy()
    assert used == [5, 6, 4, 3]
    for event, answer in zip(cached[1:4], [[3, 0], [2], [3]], strict=True):
        row = event["routes"][0]
        assert row["served"] == [e for e in row["ids"] if used[e] < C] == answer
        for e in answer:
            used[e] += 1
        assert used == row["used"]
    assert used == [6, 6, 5, 5]

    # 4. Keep each original request fixed and give it the wrong counters.
    events = profile(model, 4)
    prior = events[1]["routes"][:2]
    now = events[2]["routes"][:2]
    assert [r["ids"] for r in now] == [[2, 0], [2, 0]]
    right = [r["served"] for r in now]
    wrong = [[e for e in r["ids"] if c["used"][e] < C]
             for r, c in zip(now, reversed(prior), strict=True)]
    assert right == [[2], [2, 0]] and wrong == right[::-1]

    # 5. Count the four expert groups at each of four emission frontiers.
    buckets = Counter(n for event in events for n in loads(event))
    assert [buckets[n] for n in range(5)] == [7, 1, 2, 1, 5]
    groups = sum(v for k, v in buckets.items() if k)
    served = sum(k*v for k, v in buckets.items())
    assert (groups, served) == (9, 28)

    # 6. A longer prefix can require less arithmetic after admission.
    assert macs(12, 1)-macs(11, 2) == 2*L*D-3*D*R == -704

    # 7. Check both sides of each strict byte threshold.
    for n, size in ((9, 20), (12, 15)):
        weight, before = memory(size-1, n)
        _, after = memory(size, n)
        assert before <= weight < after and after-before == 128*n

    # 8. Count how much work the two declined assignments save.
    step = events[2]
    costs = [macs(step["n"], len(r["served"])) for r in step["routes"]]
    assert sum(costs) == 36160 and 4*macs(11, 2)-sum(costs) == 1536

    # 9. A remote reply travels in the opposite direction.
    matrix, work, volume = exchange([step], (0, 1))
    assert matrix == [[0, 2], [1, 3]] and work == [1, 5]
    a_to_b, b_to_a = (2*D*matrix[0][1], 2*D*matrix[1][0])
    assert (a_to_b, b_to_a) == (64, 32)
    assert 2*(a_to_b + b_to_a) == volume == 192

    # 10. Enumerate rather than assuming a particular owner is best.
    options = list(placements([step]))
    assert min(peak for _, peak, cost in options if cost <= 192) == 3
    assert [a for a, peak, cost in options if peak == 3 and cost <= 192] == [(0, 3), (1, 2)]
    assert [(a, peak) for a, peak, cost in options if cost <= 128] == [((1, 3), 4)]

    # 11. The longer trace sums the loads before taking their maximum.
    feasible = sorted((v, a) for a, peak, v in placements(profile(model, 16)) if peak <= 56)
    assert feasible == [(3264, (0, 2)), (3328, (1, 3))]

    # 12. Include the four new router rows in both weight counts.
    c = MODELS["16x2"]
    total, chosen = ledger(c)
    larger = ledger(replace(c, experts=20))
    assert larger[0]-total == 5*4*(3*512**2+512) == 15738880
    assert larger[1]-chosen == 5*4*512 == 10240

    # 13. Keep total selected width fixed while increasing fanout.
    narrow = ledger(replace(c, choices=4, routed=256))
    assert total-narrow[0] == 31457280
    assert narrow[1] == chosen == 34818048

    # 14. A difference in logits can be invisible to greedy decoding.
    fault, = [f for f in data["faults"] if (f["fault"], f["step"]) == ("reset", 3)]
    assert fault["changed_served"] == fault["changed_logits"] == 11
    assert fault["changed_predictions"] == 0 and fault["max_error"] > 0

    # 15. Synthetic timing pairs in milliseconds, converted to nanoseconds.
    rows = [dict(replay=a*10**6, cache=b*10**6) for a, b in [(6, 2), (10, 10), (120, 20)]]
    old, new, ratio, _ = summarize(rows, 1, 1)
    assert old == new == 10 and ratio == 3
    print(f"Mean nonempty group {served/groups:.3e}")
    print(f"Illustrative paired median {ratio:.2e}  separate ratio {old/new:.2e}")
    print("15 solutions checked")


if __name__ == "__main__":
    solve()
