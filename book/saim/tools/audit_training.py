"""Chapter 7. Train only a 4 x 32 router using explicit derivatives.

Python 3.12 or later, standard library. This independent calculation uses
the fixed checkpoint reader from Chapter 6. It never imports the PyTorch
reader model. Factorization requires the four specified scaled FFN copies.
"""
import argparse
import csv
import json
from hashlib import sha256
from math import exp, log, log1p, sqrt, fsum, sumprod, isfinite
from sys import float_info
from pathlib import Path
import string

from audit_frozen import REF, before_last, ffn, weights, head
from window_overlap import make_split, spans

ARMS = {"task": (0., 0.), "balance": (.1, 0.), "both": (.1, .01)}
SCALES = (.5, 1., 1.5, 2.)
INDEX = range(0, 88, 11)
HEADER = "run step split lm aux z total peak empty dropped entropy max_abs m0 m1 m2 m3".split()


def prepare(w):
    """Cache only terms independent of the router."""
    corpus = make_split(17)
    record = json.loads((REF/"metrics.json").read_text())
    assert sha256(json.dumps(corpus).encode()).hexdigest() == record["split_sha256"]
    alphabet = " .\n" + string.ascii_lowercase
    panels = []
    for docs in corpus:
        seq = spans(docs, 17)
        panel = []
        for i in INDEX:
            window = [alphabet.index(ch) for ch in seq[i]]
            u, z = before_last(window, w)
            for t, (r, x, target) in enumerate(zip(u, z, window[1:], strict=True)):
                panel.append((t, r, x, ffn(x, *w[17:20]), target))
        assert len(panel) == 128
        panels.append(panel)
    return panels


def softmax(scores):
    m = max(scores)
    q = [exp(v-m) for v in scores]
    s = fsum(q)
    return [v/s for v in q], m + log(s)


def sigmoid(v):
    if not isfinite(v):
        raise ValueError("Nonfinite router logit")
    # Match rounded tensor rankings even when exp(-v) would overflow.
    if v < -log(float_info.max):
        return 0.
    return 1 / (1 + exp(-v))


def selected_weights(logits, scores, ids, *, require_mass):
    """Ch. 7 sorts logits directly. Ch. 8 onward requires positive selected mass."""
    values = [scores[e] for e in ids]
    total = fsum(values)
    if require_mass and not total:
        raise ValueError("Invalid selected sum")
    if min(values) >= sqrt(float_info.min):
        return [v / total for v in values]
    chosen = [logits[e] for e in ids]
    logs = [min(v, 0.) - log1p(exp(-abs(v))) for v in chosen]
    return softmax(logs)[0]


def prediction(u, f, scale, y, w, backward):
    # Compute derivative of the final LayerNorm and head along direction f.
    branch = [scale*v for v in f]
    logits = head(u, branch, w)
    probs, h = softmax(logits)
    loss = h - logits[y]
    if not backward:
        return loss, None
    probs[y] -= 1
    x = [a+b for a,b in zip(u, branch)]
    mu, df = fsum(x)/32, fsum(f)/32
    centered = [v-mu for v in x]
    inv = 1/sqrt(sumprod(centered,centered)/32 + 1e-5)
    change = sumprod(centered,f)/32 * inv**2
    direction = [g*inv*(v-df-a*change)
                 for v,a,g in zip(f,centered,w[20])]
    return loss, sumprod(probs, [sumprod(row,direction) for row in w[22]])


def initial():
    return [[scale*float(i == e//2) for i in range(32)]
            for e,scale in enumerate([1.,-1.,1.,-1.])]


def evaluate(router, panel, w, alpha, beta, backward=True, capacity=8):
    """Update counts in token order. Do not differentiate the decisions."""
    n = len(panel)
    choices, records, task, squares, entropies = [], [], [], [], []
    peak = 0.
    counts = [0]*4
    dropped = 0
    for t, u, x, f, y in panel:
        if t == 0:
            local = [0]*4
        logits = [sumprod(row,x) for row in router]
        peak = max(peak,max(map(abs,logits)))
        p,h = softmax(logits)
        squares.append(h*h)
        entropies.append(h-sumprod(p,logits))
        ids = sorted(range(4),key=lambda e:-logits[e])[:2]
        scores = [sigmoid(v) for v in logits]
        sig = [scores[e] for e in ids]
        gates = selected_weights(logits, scores, ids, require_mass=False)
        factors = []
        for e in ids:
            keep = local[e] < capacity
            local[e] += 1
            counts[e] += 1
            dropped += int(not keep)
            factors.append(SCALES[e] if keep else 0.)
        scale = sumprod(factors,gates)
        loss,slope = prediction(u, f, scale, y, w, backward)
        task.append(loss)
        choices.append((tuple(ids),tuple(factors)))
        records.append((p,h,x,slope,sig,gates,scale))
    fractions = [m/(2*n) for m in counts]
    prob = [fsum(r[0][e] for r in records)/n for e in range(4)]
    lm, aux, z = fsum(task)/n, 4*sumprod(fractions,prob), fsum(squares)/n
    if not (isfinite(z) and isfinite(aux)):
        raise ValueError("Nonfinite router penalty")
    metrics = dict(lm=lm,aux=aux,z=z,total=lm+alpha*aux+beta*z,
                   peak=max(counts)/(n/2),empty=counts.count(0),dropped=dropped,
                   entropy=fsum(entropies)/n,max_abs=peak)
    metrics.update({f"m{e}":m for e,m in enumerate(counts)})
    grad = [[0.]*32 for _ in range(4)]
    if backward:
        for (ids,factors),(p,h,x,slope,sig,gates,scale) in zip(choices,records):
            dot = sumprod(fractions,p)
            dl = [p[e]*(4*alpha*(fractions[e]-dot)+2*beta*h) for e in range(4)]
            for j,e in enumerate(ids):
                dl[e] += slope*gates[j]*(1-sig[j])*(factors[j]-scale)
            for g,d in zip(grad,dl):
                for i,v in enumerate(x):
                    g[i] += d*v/n
    return metrics,grad,choices


def walk(w, panels, steps=20, rate=.1):
    for run,(alpha,beta) in ARMS.items():
        router = initial()
        for step in range(steps+1):
            train,grad,_ = evaluate(router,panels[0],w,alpha,beta)
            valid,_,_ = evaluate(router,panels[1],w,alpha,beta,False)
            for split,report in (("train",train),("valid",valid)):
                yield dict(run=run,step=step,split=split,**report)
            if step < steps:
                router = [[v-rate*d for v,d in zip(row,g)]
                          for row,g in zip(router,grad)]


def finite_differences(w, panel, eps=1e-6):
    """Perturb every trainable entry and check that neither mask changed."""
    router = initial()
    alpha,beta = ARMS["both"]
    _,grad,choices = evaluate(router,panel,w,alpha,beta)
    errors = []
    for e,row in enumerate(router):
        for i,original in enumerate(row):
            values = []
            for sign in (-1,1):
                row[i] = original + sign*eps
                r,_,chosen = evaluate(router,panel,w,alpha,beta,False)
                assert chosen == choices
                values.append(r["total"])
            row[i] = original
            numeric = (values[1]-values[0])/(2*eps)
            errors.append(abs(numeric-grad[e][i]))
    assert len(errors)==128 and max(errors) < 1e-8
    return len(errors),max(errors)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    w = weights()
    panels = prepare(w)
    rows = list(walk(w,panels))
    if args.output:
        with args.output.open("x",newline="") as stream:
            writer = csv.DictWriter(stream,HEADER,lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print("Run      split  step  LM          peak     dropped  z")
    for r in rows:
        if r["step"]==20 or (not r["step"] and r["run"]=="task"):
            print(f"{r['run']:<8} {r['split']:5} {r['step']:4}  {r['lm']:.5e} "
                  f"{r['peak']:.3e}  {r['dropped']:3}    {r['z']:.4e}")
    if args.check:
        n,error = finite_differences(w,panels[0])
        print(f"Coordinates {n}  max absolute error {error:.2e}")


if __name__=="__main__":
    main()
