"""Recompute the opening mixture, entropy contrast and inference accounting."""

import argparse
from fractions import Fraction
import json
from math import exp, fsum, log, log1p, isclose
from pathlib import Path


def entropy(p):
    return -fsum(x * log(x) for x in p if x)


def verify():
    # The opening row selects experts 0 and 2 before either quota is consulted.
    gates = Fraction(9, 17), Fraction(8, 17)
    outputs = (2, 2), (6, 1)
    both = [sum(g * row[j] for g, row in zip(gates, outputs)) for j in (0, 1)]
    partial = [gates[1] * x for x in outputs[1]]
    assert [17 * x for x in both + partial] == [66, 26, 48, 8]
    a, b = (0.97, 0.02, 0.005, 0.005), (0.005, 0.005, 0.97, 0.02)
    entropies = []
    for pair in ((a, b), (a, a)):
        counts = [0] * 4
        for p in pair:
            for i in sorted(range(4), key=p.__getitem__, reverse=True)[:2]:
                counts[i] += 1
        entropies.append((fsum(map(entropy, pair)) / 2, entropy([x / 4 for x in counts]) / log(4)))
    assert isclose(entropies[0][0], entropies[1][0])
    assert [v for _, v in entropies] == [1, 0.5]
    # A bias is added once to the sum of split products. Cross-entropy
    # introduces a second, distinct source of non-additivity.
    contribution, bias = (-1, 14), (3, -2)
    sums = [[v + n * b for v, b in zip(contribution, bias)] for n in (1, 2)]
    assert sums == [[2, 12], [5, 10]]
    baseline, left, right, joint = [log1p(exp(b - a)) for a, b in ((6, 4), (5, 5), (3, 2), (2, 3))]
    separate, together = left + right - 2 * baseline, joint - baseline
    assert (round(separate, 5), round(together, 5)) == (0.75255, 1.18633)
    study = json.loads(
        (Path(__file__).resolve().parents[1] / "reference/ch12/study.json").read_text()
    )
    events = study["events"][:4]
    counters = [events[0]["routes"][0]["used"]]
    for event in events[1:]:
        now = counters[-1].copy()
        route = event["routes"][0]
        accepted = [e for e in route["ids"] if now[e] < 6]
        for expert in accepted:
            now[expert] += 1
        assert accepted == route["served"] and now == route["used"]
        counters.append(now)
    assert counters[-1] == [6, 6, 5, 5] and study["events"][4]["work"] == 12
    loads = [
        [sum(e in device for row in event["routes"] for e in row["served"]) for event in events]
        for device in ((0, 2), (1, 3))
    ]
    barrier = sum(map(max, zip(*loads)))
    aggregate = max(map(sum, loads))
    assert (barrier, aggregate) == (60, 56)
    full, cached = sum(e["n"] for e in events), sum(e["work"] for e in events)
    assert (full, cached) == (42, 12)
    return dict(
        both=list(map(str, both)),
        retained=list(map(str, partial)),
        renormalized=outputs[1],
        entropy_pairs=entropies,
        step_barriers=barrier,
        aggregate=aggregate,
        prefix_rows=full,
        cached_rows=cached,
        device_loads=loads,
        counters=counters,
        split_bias=sums,
        individual_increases=separate,
        joint_increase=together,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    result = verify()
    if parser.parse_args().json:
        print(json.dumps(result, indent=2))
    else:
        for key, value in result.items():
            if key == "entropy_pairs":
                value = [(f"{mean:.6e}", f"{pooled:.3e}") for mean, pooled in value]
            print(key, f"{value:.6e}" if isinstance(value, float) else value)
