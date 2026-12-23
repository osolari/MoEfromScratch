"""Reproduce the Chapter 11 derivative checks with Python 3.12+.

Probe the total objective at fixed controller state. A finite difference
is accepted only where both expert selections and admissions stay fixed.
The original Chapter 10 equations supply a second check in the four
variants they support, including the bias immediately after feedback.
"""
from math import fsum, sqrt, sumprod
from pathlib import Path
from random import Random
import json
import sys

CODE = Path(__file__).resolve().parents[1] / "book/saim/ch11/01_main-chapter-code"
sys.path.insert(0, str(CODE))
from engine import Pass, Scalar, Trial
from step_01_plan import ARMS, B, SEEDS, T
from step_02_data import batches, shift, split

ROUTER = "blocks.1.ffn.router.weight"


def decisions(p):
    return {i: (r["ids"], [sorted(row) for row in r["served"]])
            for i, r in p.metrics.items()}


def max_difference(x, y):
    return max(abs(a-b) for left, right in zip(x, y, strict=True)
               for a, b in zip(left, right, strict=True))


def compare_ch10(p, x, y):
    ref = Pass(p.cfg, p.w, p.b).run(x, y, backward=True)
    assert decisions(p) == decisions(ref)
    assert p.grad.keys() == ref.grad.keys()
    diff = dict(logits=max_difference(p.logits, ref.logits),
                total=abs(p.total-ref.total),
                gradient=max(max_difference(p.grad[k], ref.grad[k]) for k in p.grad))
    assert max(diff.values()) < 1e-12, diff
    return diff


def directional(arm, p, x, y, names):
    # Give identically named tensors the same signs in matched variants.
    signs = {}
    for name in names:
        rng = Random(f"direction/{name}")
        signs[name] = [[rng.choice((-1, 1)) for _ in row] for row in p.w[name]]
    length = sqrt(sum(len(r) for mat in signs.values() for r in mat))
    exact = fsum(sumprod(a, b) for key in names if key in p.grad
                 for a, b in zip(signs[key], p.grad[key], strict=True))/length

    def probe(h):
        w = p.w.copy()
        for key in names:
            w[key] = [[v+h*d/length for v, d in zip(row, step, strict=True)]
                      for row, step in zip(p.w[key], signs[key], strict=True)]
        return Trial(arm, w, p.b, p.cfg.cap).run(x, y)

    h = 1e-5
    for _ in range(6):
        left, right = probe(-h), probe(h)
        if decisions(left) == decisions(p) == decisions(right):
            break
        h /= 10
    else:
        raise RuntimeError(f"No stable routing interval for {arm.name}")
    estimate = (right.total-left.total)/(2*h)
    error = abs(estimate-exact)
    assert error < 2e-8, (arm.name, exact, estimate)
    return dict(step=h, analytic=exact, centered=estimate, error=error)


def audit():
    train, _ = split()
    stream = batches(train, 0)
    pairs = [shift(next(stream)) for _ in range(2)]
    assert all(len(x) == B and all(len(row) == T for row in x) for x, y in pairs)
    results, directions, checks = [], [], []
    for arm in ARMS:
        model = Scalar(arm, SEEDS[0])
        for step, (x, y) in enumerate(pairs):
            p = model.forward(x, y, train=True)
            item = dict(arm=arm.name, step=step, lm=p.lm, total=p.total,
                        all_weights=directional(arm, p, x, y, sorted(p.w)))
            directions.append(item["all_weights"])
            if arm.k:
                item["router"] = directional(arm, p, x, y, [ROUTER])
                directions.append(item["router"])
                maximum = max(abs(v) for row in p.grad[ROUTER] for v in row)
                item["max_abs_router_gradient"] = maximum
                if arm.k == 1:
                    assert maximum == item["router"]["centered"] == 0.
                else:
                    assert maximum > 0
            if not arm.k or (arm.k == 2 and arm.s):
                item["chapter10_max_abs_difference"] = compare_ch10(p, x, y)
                checks.append(item["chapter10_max_abs_difference"])
            if step and arm.mode == "bias":
                assert any(p.b[1])
            results.append(item)
            if step == 0:
                model.update(p)
    return dict(seed=SEEDS[0], batch=B, length=T, directions=len(directions),
                max_error=max(d["error"] for d in directions),
                comparisons=len(checks),
                max_ch10_difference=max(max(d.values()) for d in checks),
                results=results)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
