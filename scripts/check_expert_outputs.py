"""Replay Chapter 7 with four separate down matrices. Python 3.12+.

Reuse the checkpoint, frozen activations and router updates. Reconstruct every
admission by grouping the requests before truncation and form each expert's
output as a vector. Check routing, per-target predictions and the record keys
against the scalar reduction used for the router gradient calculation.
"""
import csv
import json
import sys
from math import exp, log, log1p, fsum, sumprod
from pathlib import Path
from itertools import batched
from random import Random

ROOT = Path(__file__).resolve().parents[1] / "book/saim"
sys.path.insert(0, str(ROOT / "tools"))
from audit_frozen import ffn, head, weights
from audit_training import evaluate, initial, prepare, prediction
from window_overlap import make_split, spans
from compare_training import load

def output_bank(w, panel):
    """Cache the four frozen experts separately for every input."""
    down = [[[s*x for x in row] for row in w[19]] for s in (0.5, 1, 1.5, 2)]
    return [[ffn(x, w[17], w[18], d) for d in down] for _, _, x, _, _ in panel]

def check(router, panel, w, vectors, paths, fixed=None):
    losses, drops, counts, smallest, largest = [], 0, [0]*4, float("inf"), 0.
    for start in range(0, len(panel), 16):
        table = [[] for _ in range(4)]
        gates = []
        for t in range(16):
            n = start+t
            logits = [sumprod(row, panel[n][2]) for row in router]
            rank = sorted(range(4), key=lambda i:(-logits[i],i))
            smallest = min(smallest, logits[rank[1]] - logits[rank[2]])
            if fixed is not None:
                selected = fixed[n][0]
            else:
                selected = tuple(rank[:2])
                assert selected == paths[n][0]
            a,b = selected
            for e in selected:
                table[e].append(t)
                counts[e] += 1
            # Compute softmax over the two log-sigmoid scores as in Chapter 5.
            delta = log1p(exp(-logits[a])) - log1p(exp(-logits[b]))
            gates.append({a:1/(1+exp(delta)), b:1/(1+exp(-delta))})
        out = [[0.]*32 for _ in range(16)]
        active = [set() for _ in range(16)]
        for e, queue in enumerate(table):
            drops += len(queue[8:])
            for t in queue[:8]:
                active[t].add(e)
                for j, v in enumerate(vectors[start+t][e]):
                    out[t][j] += gates[t][e]*v
        for t, branch in enumerate(out):
            n = start+t
            ids, scales = (fixed if fixed is not None else paths)[n]
            assert active[t] == {e for e,s in zip(ids,scales) if s}
            pos,u,x,f,y = panel[n]
            assert t == pos
            vocab = head(u, branch, w)
            # Subtract the target's logit before exponentiation.
            nll = log(fsum(exp(v-vocab[y]) for v in vocab))
            scale = fsum(s*gates[t][e] for e,s in zip(ids,scales))
            scalar = prediction(u, f, scale, y, w, False)[0]
            largest = max(largest, abs(scalar-nll))
            losses.append(nll)
    return losses, (drops, *counts), smallest, largest

def replay():
    reference = ROOT/"reference/ch07"
    records = load(reference/"training.csv")
    with (reference/"switch.csv").open() as fh:
        trace = list(csv.DictReader(fh))
    a,b = [spans(x,17) for x in make_split(17)]
    indices = list(range(0,88,11))
    train, val = [[s[i] for i in indices] for s in (a,b)]
    assert not set(train).intersection(val)
    assert sum(x in set(a) for x in val) == 7
    w = weights()
    panels = prepare(w)
    banks = [output_bank(w,p) for p in panels]
    worst, avg, gap = 0., 0., float("inf")
    checked, errors = 0, []
    rng = Random(22)
    for name,alpha,beta in (("task",0.,0.),("balance",.1,0.),("both",.1,.01)):
        router = initial()
        for step in range(21):
            for idx, split in enumerate(("train","valid")):
                p = panels[idx]
                r, grad, paths = evaluate(router,p,w,alpha,beta,idx==0)
                scores, hard, margin, diff = check(router,p,w,banks[idx],paths)
                recorded = records[name,step,split]
                assert hard == tuple(recorded[k] for k in ("dropped","m0","m1","m2","m3"))
                gap, worst = min(margin,gap), max(diff,worst)
                avg = max(avg, abs(recorded["lm"]-fsum(scores)/len(p)))
                checked += len(p)
                if idx==0:
                    update = grad
                    if name=="balance" and step==10:
                        prior = paths
                    if name=="balance" and step==11:
                        mixed = check(router,p,w,banks[idx],paths,prior)[0]
                        for i,(row,actual,frozen) in enumerate(zip(trace,scores,mixed,strict=True)):
                            assert int(row["window"])*16+int(row["position"]) == i
                            assert abs(actual-float(row["actual"])) < 1e-12
                            assert abs(frozen-float(row["fixed"])) < 1e-12
                    # Probe a fresh fixed direction on each smooth branch.
                    direction = [list(row) for row in batched([rng.choice((-1.,1.))/128**.5 for _ in range(128)],32)]
                    exact = fsum(sumprod(row,d) for row,d in zip(grad,direction))
                    samples = []
                    h = 1e-6
                    for scale in (-h,h):
                        moved = [[v+scale*z for v,z in zip(row,d)] for row,d in zip(router,direction)]
                        new,_,choices = evaluate(moved,p,w,alpha,beta,False)
                        assert choices==paths
                        samples.append(new["total"])
                    errors.append(abs((samples[1]-samples[0])/(2*h)-exact))
            if step<20:
                router = [[v-.1*d for v,d in zip(row,g)] for row,g in zip(router,update)]
    assert checked==126*128 and len(errors)==63
    assert worst < 1e-12 and avg < 1e-12 and max(errors)<1e-8
    return dict(method="Explicit expert matrices, grouped admissions, scalar router updates",
                records=len(records), targets=checked, switch_positions=len(trace),
                panel_matches=0, validation_windows_in_dense_pool=7,
                min_second_third_logit_gap=gap, max_per_target_nll_difference=worst,
                max_mean_nll_difference=avg, fixed_branch_directions=len(errors),
                max_directional_derivative_error=max(errors))

if __name__=="__main__":
    print(json.dumps(replay(),indent=2))
