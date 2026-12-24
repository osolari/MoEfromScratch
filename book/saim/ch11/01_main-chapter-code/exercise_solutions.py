"""Worked checks for Chapter 11. Use the archived runs and standard Python."""
if __name__ == "__main__" and not __debug__:
    raise SystemExit("Run without -O so the arithmetic checks are active.")

from math import fsum, isclose

from engine import Scalar, Trial
from positions import load
from step_01_plan import ARMS, D, E, SEEDS, T
from step_02_data import batches, decode, shift, split, VERBS, NOUNS
from step_05_probe import grid, overlap, reference, select
from step_06_report import REF, endpoints, leave_one_out, paired, read

VARIANTS = {a.name: a for a in ARMS}


def coverage(tokens, rejected, empty):
    one = rejected - 2*empty
    both = tokens - empty - one
    if min(empty, one, both) < 0:
        raise ValueError("Inconsistent top-two coverage")
    return empty, one, both


def prefix_comparison():
    arm = VARIANTS["bias"]
    train, valid = split()
    rows = [valid[0], train[0]]
    assert list(map(decode, rows)) == ["ada sees fox.", "ada sees dog."]
    p = Trial(arm, *load(REF, 17, arm)).run(*shift(rows))
    return p.logits, p.metrics[1]["ids"]


def solve():
    # 1. Stored and selected projection weights, then the router.
    for name, stored in [("one", 6144), ("thin", 3072)]:
        a = VARIANTS[name]
        assert a.costs() == (stored, 1536, 64)
        assert 3*D*E*a.r == stored and 3*D*a.k*a.r == 1536

    # 2. A rejected score still changes the denominator.
    s0, s1 = .6, .4
    value = 2*s1/(s0+s1)
    slope = -2*s1/(s0+s1)**2
    assert (value, slope) == (.8, -.8)

    # 3. Invert the split for the verb and noun pair.
    train, valid = split()
    i = (NOUNS.index("hen")-VERBS.index("gets")) % 4
    assert i == 2
    assert [decode(r) for r in valid if decode(r).endswith(" gets hen.")] == ["cal gets hen."]
    assert sum(decode(r).endswith(" gets hen.") for r in train) == 3

    # 4. Replay epoch zero and check the shift.
    first = next(batches(train, 0))
    x, y = shift(first)
    assert decode(first[0]) == "dia sees fox."
    assert (decode(x[0])[8], decode(y[0])[8]) == (" ", "f")

    # 5. Score the same positions at all five checkpoints.
    runs = read("runs")
    checks = [r for r in runs if (r["arm"], r["seed"], r["split"]) == ("bias", 17, "valid")]
    assert [r["step"] for r in checks] == [0, 12, 24, 36, 48]
    assert len(valid)*T == 192 and sum(r["targets"] for r in checks) == 960

    # 6. Reconcile counts of tokens and requests.
    final = endpoints(runs, "bias")[17]
    bins = coverage(final["targets"], final["rejected"], final["empty"])
    assert bins == (3, 22, 167) and bins[1]+2*bins[2] == 356

    # 7. Recover the average gate conditional on rejection.
    mass = final["lost"]*final["targets"]
    rejected_mean = mass/final["rejected"]
    assert round(mass, 4) == 14.6665 and round(rejected_mean, 4) == .5238

    # 8. Isolate the contribution of the auxiliary objective.
    a, b = [Scalar(VARIANTS[name], 17).forward(x, y) for name in ("aux", "shared")]
    assert a.logits == b.logits and a.metrics == b.metrics
    assert round(a.lm, 6) == 3.694863 and round(a.penalty, 6) == 1.071391
    assert isclose(a.total-b.total, .1*a.penalty)

    # 9. Pair within seeds before counting joint wins.
    saved = paired(runs, "shared", "bias", "rejected")
    delta = paired(runs, "bias", "shared", "lm")
    wins = [s for s, n, d in zip(SEEDS, saved, delta, strict=True) if n > 0 and d < 0]
    assert saved == [38, 50, 46, 30, 18] and sum(saved) == 182
    assert wins == [43, 83]

    # 10. Delete one complete pair at a time.
    avg = fsum(delta)/len(delta)
    deleted = dict(zip(SEEDS, leave_one_out(delta), strict=True))
    assert [s for s, d in deleted.items() if d < 0] == [61]
    assert (round(avg, 6), round(deleted[61], 6)) == (.006666, -.003247)

    # 11. Locate the single exceptional cell.
    probes = read("probes")
    g = grid(select(probes, 17, 48), 9)
    rare = [(verb, noun, pair) for verb, row in zip(VERBS, g, strict=True)
            for noun, pair in zip(NOUNS, row, strict=True) if pair != {0, 3}]
    assert rare == [("buys", "cat", {0, 2})] and overlap(g) == 48-3

    # 12. Match the observed scores, then compare reference distributions.
    h = grid(select(probes, 29, 48), 9)
    assert reference(g) == (45, 45., 13824, 13824)
    assert reference(h) == (45, 30.75, 8, 13824)

    # 13. Compare ordered requests and sets at two adjacent positions.
    logits, ids = prefix_comparison()
    assert logits[:9] == logits[T:T+9]
    assert ids[8] == ids[T+8] == [3, 2]
    assert ids[9] == [0, 3] and ids[T+9] == [3, 0]

    # 14. A duplicate can hide a missing seed.
    rows = endpoints(runs, "bias")
    copy = [rows[17] if s == 83 else rows[s] for s in SEEDS]
    assert len(copy) == 5
    try:
        endpoints(copy, "bias")
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate seed accepted")

    # 15. Reopen queues with the weights and bias held fixed.
    sweep = {r["capacity"]: r for r in read("capacity") if r["seed"] == 17}
    p, q = sweep[6], sweep[9]
    assert p["counts"] == q["counts"] == [111, 88, 89, 96]
    assert p["bias"] == q["bias"] and (p["rejected"], q["rejected"]) == (28, 0)
    assert (round(p["lm"], 6), round(q["lm"], 6)) == (1.191421, 1.192080)
    print(f"Mean rejected gate {rejected_mean:.5e}")
    print(f"Bias minus Shared {avg:+.5e}  omit seed 61 {deleted[61]:+.5e}")
    print("15 solutions checked")


if __name__ == "__main__":
    solve()
