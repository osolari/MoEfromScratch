from math import fsum, log, isfinite
from step_01_plan import E


def routing(ids, served, gates):
    n, k = len(ids), len(ids[0])
    counts = [0]*E
    kept = empty = 0
    lost = []
    for row, used, g in zip(ids, served, gates, strict=True):
        assert len(set(row)) == len(row) == k
        assert set(used) <= set(row) and len(set(used)) == len(used)
        assert abs(fsum(g[e] for e in row)-1) < 1e-10
        kept += len(used)
        empty += not used
        for e in row:
            counts[e] += 1
            if e not in used:
                lost.append(g[e])

    requests = n*k
    assert sum(counts) == requests == kept+len(lost)
    f = [v/requests for v in counts if v]
    entropy = -fsum(p*log(p) for p in f)/log(E)
    return dict(counts=counts, peak=E*max(f), entropy=entropy,
                rejected=requests-kept, drop=len(lost)/requests,
                empty=empty, uncovered=empty/n, lost=fsum(lost)/n)


def record(seed, arm, step, split, p, n):
    if not all(map(isfinite, (p.lm, p.penalty, p.total))):
        raise ValueError("Nonfinite measurement")
    row = dict(seed=seed, arm=arm.name, step=step, split=split,
               targets=n, lm=p.lm, aux=p.penalty, total=p.total)
    if arm.k:
        a = p.metrics[1]
        assert len(a["ids"]) == n
        row.update(routing(a["ids"], a["served"], a["gates"]))
        assert row["counts"] == a["counts"]
        row["bias"] = list(p.b[1])
    return row


def flags(row):
    if row.get("drop", 0) > .25:
        yield "high drop"
    if row.get("peak", 0) >= 2:
        yield "concentrated"
    if row["lm"] > log(29) + 1:
        yield "large loss"


if __name__ == "__main__":
    ids = [[0, 1]]*3 + [[0, 2]] + [[2, 3]]*3 + [[3, 1]]
    used = [ids[0], ids[1], [], [2], ids[4], ids[5], [], [1]]
    gates = [dict.fromkeys(row, .5) for row in ids]
    m = routing(ids, used, gates)
    print("Demand", m["counts"], "rejections", m["rejected"])
    for key in ("peak", "entropy", "drop", "uncovered", "lost"):
        print(key, f"{m[key]:.3e}")
