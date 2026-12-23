"""One check per Chapter 11 exercise, runnable with the standard library."""
from collections import Counter
from itertools import combinations
from math import fsum, isclose

from engine import Scalar
from exercise_solutions import VARIANTS, coverage, prefix_comparison
from positions import load
from step_01_plan import SEEDS, T
from step_02_data import batches, decode, shift, split
from step_05_probe import grid, reference, select
from step_06_report import REF, endpoints, paired, read


def test_11_01_weights():
    for name, stored in (("one", 6144), ("thin", 3072)):
        a = VARIANTS[name]
        w = Scalar(a, 17).w
        size = sum(len(row) for k, matrix in w.items() if ".bank." in k for row in matrix)
        assert size == stored
        assert a.costs() == (stored, 1536, 64)


def test_11_02_rejected_score():
    def value(s):
        return 2*.4/(s+.4)
    h = 1e-5
    assert value(.6) == .8
    assert isclose((value(.6+h)-value(.6-h))/(2*h), -.8, abs_tol=1e-9)


def test_11_03_held_out():
    train, valid = split()
    def names(rows):
        return {decode(r)[:3] for r in rows if decode(r)[4:] == "gets hen."}
    assert names(valid) == {"cal"}
    assert names(train) == {"ada", "ben", "dia"}


def test_11_04_shuffle():
    train, _ = split()
    for seed in SEEDS:
        Scalar(VARIANTS["bias"], seed)
        first = next(batches(train, 0))
        x, y = shift(first)
        assert decode(first[0]) == "dia sees fox."
        assert decode(x[0])[8] == " " and decode(y[0])[8] == "f"


def test_11_05_repeated_positions():
    _, valid = split()
    calls = [r for r in read("runs") if r["arm"] == "bias"
             and r["seed"] == 17 and r["split"] == "valid"]
    visits = Counter((row, t) for _ in calls for row in valid for t in range(T))
    assert len(visits) == 192 and visits.total() == 960 and set(visits.values()) == {5}


def test_11_06_admissions():
    trace = select(read("probes"), 17, 48)
    bins = Counter(map(len, trace["served"]))
    assert bins == {0: 3, 1: 22, 2: 167}
    assert tuple(bins[i] for i in range(3)) == coverage(192, 28, 3)


def test_11_07_gate_mass():
    trace = select(read("probes"), 17, 48)
    lost = [g for ids, gates, kept in zip(trace["ids"], trace["gates"], trace["served"],
                                          strict=True)
            for e, g in zip(ids, gates, strict=True) if e not in kept]
    assert len(lost) == 28 and round(fsum(lost)/len(lost), 4) == .5238
    assert isclose(fsum(lost)/192, endpoints(read("runs"), "bias")[17]["lost"])


def test_11_08_auxiliary():
    rows = {r["arm"]: r for r in read("runs") if r["seed"] == 17
            and r["split"] == "train" and r["step"] == 0}
    a, b = rows["aux"], rows["shared"]
    assert a["lm"] == b["lm"] and a["counts"] == b["counts"]
    assert isclose(a["total"] - b["total"], .1*a["aux"])
    assert round(a["total"] - b["total"], 6) == .107139


def test_11_09_joint_wins():
    runs = read("runs")
    shared, bias = endpoints(runs, "shared"), endpoints(runs, "bias")
    assert sum(shared[s]["rejected"]-bias[s]["rejected"] for s in SEEDS) == 182
    assert [s for s in SEEDS if bias[s]["rejected"] < shared[s]["rejected"]
            and bias[s]["lm"] < shared[s]["lm"]] == [43, 83]


def test_11_10_deletion():
    d = dict(zip(SEEDS, paired(read("runs"), "bias", "shared", "lm"), strict=True))
    means = {s: fsum(d[t] for t in SEEDS if t != s)/4 for s in SEEDS}
    assert round(fsum(d.values())/5, 6) == .006666
    assert [s for s in SEEDS if means[s] < 0] == [61]
    assert round(means[61], 6) == -.003247


def test_11_11_exception():
    g = grid(select(read("probes"), 17, 48), 9)
    assert g[2][2] == {0, 2}
    assert sum(pair == {0, 3} for row in g for pair in row) == 15
    scores = [len(a & b) for col in zip(*g) for a, b in combinations(col, 2)]
    assert scores.count(1) == 3 and sum(scores) == 45


def test_11_12_tails():
    probes = read("probes")
    for seed, tail in ((17, 13824), (29, 8)):
        score, _, above, n = reference(grid(select(probes, seed, 48), 9))
        assert (score, above, n) == (45, tail, 24**3)


def test_11_13_prefix():
    logits, ids = prefix_comparison()
    assert logits[:9] == logits[T:T+9] and logits[9] != logits[T+9]
    assert ids[8] == ids[T+8] == [3, 2]
    assert ids[9] == ids[T+9][::-1] == [0, 3]


def test_11_14_seed_guard():
    rows = endpoints(read("runs"), "bias")
    missing = [r for s, r in rows.items() if s != 83]
    for invalid in (missing, missing + [rows[17]]):
        try:
            endpoints(invalid, "bias")
        except ValueError:
            continue
        raise AssertionError("Incomplete or duplicate seeds were accepted")


def test_11_15_capacity():
    arm = VARIANTS["bias"]
    model = Scalar(arm, 17)
    model.w, model.b = load(REF, 17, arm)
    x, y = shift(split()[1])
    p, q = [model.forward(x, y, cap=c) for c in (6, 9)]
    assert p.metrics[1]["ids"] == q.metrics[1]["ids"]
    assert [sum(map(len, r.metrics[1]["served"])) for r in (p, q)] == [356, 384]
    assert round(p.lm, 6) == 1.191421 and round(q.lm, 6) == 1.192080
