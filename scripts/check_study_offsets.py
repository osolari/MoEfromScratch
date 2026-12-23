"""Check the Chapter 11 comparison of two sets of weights and two offsets.

Run from the cumulative project root with Python 3.12 or later.

    python scripts/check_study_offsets.py

Within each seed, preserve expert IDs and transfer the entire final
selection vector between two identically shaped models. Score each
combination on all validation rows without updating weights or offsets.
"""
import json
from math import exp, fsum, isclose, log
from pathlib import Path
import sys

DATA = Path(__file__).resolve().parents[1] / "book/saim"
sys.path.insert(0, str(DATA / "ch11" / "01_main-chapter-code"))
from engine import Trial
from positions import load
from step_01_plan import ARMS, C, E, SEEDS, T
from step_02_data import shift, split
from step_06_report import REF, endpoints, read


def score(seed, arm, weights, offsets, inputs, targets):
    p = Trial(arm, weights, {1: list(offsets)}).run(inputs, targets)
    router = p.metrics[1]
    requests = router["ids"]
    admissions = router["served"]
    n = len(inputs) * T
    assert len(requests) == len(admissions) == len(p.logits) == n == 192
    losses = []
    rejected = empty = 0
    for i, logits in enumerate(p.logits):
        j, t = divmod(i, T)
        if t == 0:
            slots = [C] * E
        assert len(set(requests[i])) == arm.k == 2
        kept = [e for e in requests[i] if slots[e]]
        assert admissions[i] == kept
        for e in kept:
            slots[e] -= 1
        rejected += arm.k - len(kept)
        empty += not kept
        maximum = max(logits)
        losses.append(log(fsum(exp(x-maximum) for x in logits))
                      + maximum - logits[targets[j][t]])
    assert isclose(fsum(losses)/n, p.lm, rel_tol=0, abs_tol=1e-12)
    return dict(seed=seed, weights=arm.name, offsets=offsets, lm=p.lm,
                rejected=rejected, empty=empty)


def check():
    if not __debug__:
        raise RuntimeError("Run without -O so all checks are enabled.")
    arms = {a.name: a for a in ARMS if a.name in ("shared", "bias")}
    rows = read("runs")
    expected = {name: endpoints(rows, name) for name in arms}
    held = split()[1]
    assert b"".join(held) == (REF/"valid.bin").read_bytes()
    inputs, targets = shift(held)
    cells = {a+"_"+b: [] for a in arms for b in ("zero", "saved")}
    for s in SEEDS:
        states = {key: load(REF, s, a) for key, a in arms.items()}
        vectors = {"zero": states["shared"][1][1], "saved": states["bias"][1][1]}
        assert vectors["zero"] == [0.]*E and any(vectors["saved"])
        assert states["shared"][0].keys() == states["bias"][0].keys()
        for key, arm in arms.items():
            for offset, value in vectors.items():
                r = score(s, arm, states[key][0], value, inputs, targets)
                if (key=="bias") == (offset=="saved"):
                    ref = expected[key][s]
                    assert all(r[k] == ref[k] for k in ("empty", "rejected"))
                    assert r["offsets"] == ref["bias"]
                    assert isclose(r["lm"], ref["lm"], rel_tol=0, abs_tol=1e-12)
                cells[key+"_"+offset].append(r)
    means, changes = {}, {}
    for key, group in cells.items():
        means[key] = dict(lm=fsum(r["lm"] for r in group)/len(group),
                          rejected=sum(r["rejected"] for r in group),
                          empty=sum(r["empty"] for r in group))
    for arm in arms:
        changes[arm] = {}
        for metric in ("lm", "rejected"):
            x, y = cells[arm+"_zero"], cells[arm+"_saved"]
            d = [b[metric]-a[metric] for a,b in zip(x,y,strict=True)]
            changes[arm][metric] = dict(deltas=d, mean=fsum(d)/len(d),
                                        lower=sum(v<0 for v in d))
    direct = changes["bias"]["lm"]["mean"]
    history = means["bias_zero"]["lm"] - means["shared_zero"]["lm"]
    combined = means["bias_saved"]["lm"] - means["shared_zero"]["lm"]
    assert isclose(direct + history, combined, rel_tol=0, abs_tol=1e-12)
    assert direct < 0 < changes["shared"]["lm"]["mean"]
    assert changes["bias"]["lm"]["lower"] == 4
    assert all(r["rejected"]["lower"] == 5 for r in changes.values())
    return dict(seeds=SEEDS, quota=C, targets=192*len(SEEDS), requests=384*len(SEEDS),
                summaries=means, saved_minus_zero=changes,
                zero_offset_weight_change=history, trained_pair_change=combined, cells=cells)


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, allow_nan=False))
