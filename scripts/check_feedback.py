"""Audit Chapter 9 with separate expert matrices, grouped queues and reverse mode.

Python 3.12 or later. This audit shares the frozen checkpoint reader and the
input states from Chapter 6. It trains its own W and bias trajectory. The
reference implementation is invoked separately for decisions and derivatives.
"""
import csv
import json
from math import exp, fsum, log, sqrt, sumprod
from pathlib import Path
import string
import sys

A = Path(__file__).resolve().parents[1] / "book/saim"
sys.path[:0] = [str(A / "tools"), str(A / "ch09/01_main-chapter-code"),
                str(A / "ch08/01_main-chapter-code/tests")]
from audit_frozen import before_last, weights
from check_explicit_bank import copied, expert
from window_overlap import make_split, spans
import experiments as reference
del sys.path[:3]


def panel(w, documents):
    shared = copied(w, 0, 32, 1.)
    bank = [copied(w, start, 16, 2.) for start in (32, 32, 48, 48)]
    alphabet = " .\n" + string.ascii_lowercase
    data = []
    for text in spans(documents, 17)[:78:11]:
        ids = [alphabet.index(ch) for ch in text]
        states, features = before_last(ids, w)
        for u, z, y in zip(states, features, ids[1:], strict=True):
            data.append((u, z, y, expert(shared, z), [expert(m, z) for m in bank]))
    assert len(data) == 128
    return data


def probabilities(values):
    maximum = max(values)
    positive = [exp(v-maximum) for v in values]
    total = fsum(positive)
    return [v/total for v in positive]


def head_gradient(state, target, w):
    """Backpropagate through the full vocabulary, projection and LayerNorm."""
    d = len(state)
    mean = fsum(state)/d
    centered = [x-mean for x in state]
    std = sqrt(sumprod(centered, centered)/d + 1e-5)
    unit = [x/std for x in centered]
    features = [x*a+b for x,a,b in zip(unit, w[20], w[21])]
    output = [sumprod(row, features) for row in w[22]]
    diff = probabilities(output)
    loss = -log(diff[target])
    diff[target] -= 1
    upstream = [a*sumprod(col, diff) for a,col in zip(w[20], zip(*w[22]))]
    avg, covariance = fsum(upstream)/d, sumprod(upstream, unit)/d
    grad = [(v-avg-x*covariance)/std for v,x in zip(upstream, unit)]
    return output, loss, grad


def evaluate(w, rows, matrix, bias, alpha):
    logits = [[sumprod(r, z) for r in matrix] for _, z, *_ in rows]
    prob = [probabilities(x) for x in logits]
    scores = [[1/(1+exp(-x)) for x in row] for row in logits]
    rank = [[a+b for a,b in zip(s, bias)] for s in scores]
    ordered = [sorted(range(4), key=lambda e: (-r[e], e)) for r in rank]
    gap = min(r[o[1]]-r[o[2]] for r,o in zip(rank, ordered))
    ids = [o[:2] for o in ordered]
    # Build a queue for each window and expert before taking the first eight.
    queues = [[[] for _ in range(4)] for _ in range(8)]
    for n, pair in enumerate(ids):
        for e in pair:
            queues[n//16][e].append(n)
    counts = [sum(len(window[e]) for window in queues) for e in range(4)]
    active = [set() for _ in rows]
    for window in queues:
        for e, queue in enumerate(window):
            for n in queue[:8]:
                active[n].add(e)
    f = [m/256 for m in counts]
    pbar = [fsum(col)/128 for col in zip(*prob)]
    penalty = 4*sumprod(f,pbar)
    entropy = -fsum(v*log(v) for row in prob for v in row)/128
    gradients = [[0.]*32 for _ in range(4)]
    choices, losses, vocab = [], [], []
    for n, (u,z,y,shared,bank) in enumerate(rows):
        choices.append((*ids[n], *(e in active[n] for e in ids[n])))
        denom = fsum(scores[n][e] for e in ids[n])
        g = {e:scores[n][e]/denom for e in ids[n]}
        branch = shared.copy()
        for e in active[n]:
            for j, value in enumerate(bank[e]):
                branch[j] += g[e]*value
        state = [a+b for a,b in zip(u,branch)]
        output, loss, adjoint = head_gradient(state, y, w)
        vocab.append(output)
        losses.append(loss)
        # Differentiate the two normalized coefficients independently, including
        # the denominator contribution of a selected but rejected expert.
        dg = {e:sumprod(adjoint, bank[e]) if e in active[n] else 0. for e in ids[n]}
        common = fsum(g[e]*dg[e] for e in ids[n])
        for e in range(4):
            # Explicit softmax Jacobian for the auxiliary term.
            p = prob[n]
            derivative = 4*alpha*fsum(f[i]*p[i]*((i == e)-p[e]) for i in range(4))
            if e in g:
                s = scores[n][e]
                derivative += (dg[e]-common)/denom*s*(1-s)
            for j, x in enumerate(z):
                gradients[e][j] += derivative*x/128
    lm = fsum(losses)/128
    metrics = dict(lm=lm, aux=penalty, total=lm+alpha*penalty, peak=max(counts)/64,
                   entropy=entropy, dropped=256-sum(map(len, active)))
    metrics.update({f"m{e}":x for e,x in enumerate(counts)})
    metrics.update({f"b{e}":b for e,b in enumerate(bias)})
    return metrics, gradients, choices, gap, vocab


def difference(a, b):
    return max(abs(x-y) for u,v in zip(a,b,strict=True) for x,y in zip(u,v,strict=True))


def audit():
    w = weights()
    rows = [panel(w, split) for split in make_split(17)]
    direct = [reference.split_panel(p, w) for p in reference.prepare(w)]
    with (A/"reference/ch09/runs.csv").open(newline="") as stream:
        saved = list(csv.DictReader(stream))
    assert len(saved) == 126
    count, max_row, max_grad, max_weights, min_gap = 0, 0., 0., 0., 1.
    for run, alpha in (("task", 0.), ("aux", .1), ("bias", 0.)):
        matrix = [[sign * float(i==e//2) for i in range(32)]
                  for e, sign in enumerate((1.,-1.,1.,-1.))]
        ticks = [0]*4
        other = (reference.initial(), [0.]*4)
        for step in range(21):
            bias = [i/100 for i in ticks]
            max_weights = max(max_weights, difference(matrix, other[0]))
            for k, split in enumerate(("train","valid")):
                metrics, grad, route, margin, output = evaluate(w, rows[k], matrix, bias, alpha)
                ref, expected, decisions = reference.evaluate(*other, direct[k], w, alpha, True)
                row = saved[count]
                assert (row["run"], int(row["step"]), row["split"]) == (run,step,split)
                assert route == decisions, (run,step,split)
                assert set(row) == set(metrics) | {"step","run","split"}
                for key, value in metrics.items():
                    diff = max(abs(value-float(row[key])), abs(value-ref[key]))
                    assert diff < 1e-12, (run,step,split,key,diff)
                    max_row = max(max_row, diff)
                min_gap = min(min_gap, margin)
                max_grad = max(max_grad, difference(grad, expected))
                if k == 0:
                    train_grad, requests = grad, [metrics[f"m{e}"] for e in range(4)]
                    ref_train_grad, ref_train = expected, ref
                count += 1
            if step < 20:
                matrix = [[v-.1*d for v,d in zip(r,g)] for r,g in zip(matrix,train_grad)]
                if run == "bias":
                    ticks = [b+(m<64)-(m>64) for b,m in zip(ticks,requests)]
                other = reference.update(other, ref_train_grad, ref_train, .01 if run=="bias" else 0.)
    assert max_grad < 1e-12 and max_weights < 1e-12 and min_gap > 0
    reset, _, new, _, without = evaluate(w, rows[1], matrix, [0.]*4, 0.)
    changes = sum(set(a[:2]) != set(b[:2]) for a,b in zip(route,new))
    assert changes == 22 and reset["dropped"] == 38 and metrics["dropped"] == 22
    return dict(method="Separate expert projections, grouped queues and reverse-mode derivatives",
                states=count, targets=count*128, requests=count*256,
                gradients_compared=count*128, max_absolute_gradient_error=max_grad,
                max_absolute_metric_error=max_row, max_absolute_router_error=max_weights,
                minimum_selection_gap=min_gap, reset_changed_sets=changes,
                reset_loss=reset["lm"], reset_dropped=reset["dropped"],
                reset_max_logit_change=difference(output, without))


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
