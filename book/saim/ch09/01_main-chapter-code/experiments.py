"""Chapter 9. Router training in Python 3.12+ with explicit derivatives.

Each routed pair contributes v1 + g0*(v0-v1). A rejected value is zero.
The final normalization and head supply the directional derivative for g0.
This reuses the Chapter 7 checkpoint reader, panels, and head derivative.
"""
import argparse
import csv
from fractions import Fraction as Q
from math import fsum, sumprod
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from audit_training import initial, prediction, prepare, softmax, weights
from audit_training import sigmoid, selected_weights
from audit_frozen import ffn
sys.path.pop(0)

ARMS = {"task": (0., 0.), "aux": (.1, 0.), "bias": (0., .01)}
RATES = (0., .001, .005, .01, .02, .05)
FIELDS = "run step split lm aux total peak entropy dropped m0 m1 m2 m3 b0 b1 b2 b3".split()


def channels(x, w, lo, hi):
    return ffn(x, w[17][lo:hi], w[18][lo:hi],
               [row[lo:hi] for row in w[19]])


def split_panel(panel, w):
    rows = []
    for t, u, x, f, y in panel:
        s = channels(x, w, 0, 32)
        a = channels(x, w, 32, 48)
        b = channels(x, w, 48, 64)
        assert max(abs(i+j+k-v) for i,j,k,v in zip(s,a,b,f)) < 1e-12
        base = [v+c for v,c in zip(u,s)]
        rows.append((t, base, x, ([2*v for v in a], [2*v for v in b]), y))
    return rows


def evaluate(router, bias, rows, w, alpha, backward=False):
    counts, records, trace = [0]*4, [], []
    losses, entropy = [], []
    for t, base, x, pieces, target in rows:
        if t == 0:
            local = [0]*4
        logits = [sumprod(r,x) for r in router]
        p, partition = softmax(logits)
        entropy.append(partition-sumprod(p,logits))
        scores = [sigmoid(v) for v in logits]
        ids = sorted(range(4),key=lambda e: -(scores[e]+bias[e]))[:2]
        i,j = ids
        g, _ = selected_weights(logits, scores, ids, require_mass=True)
        keep = [local[e]<8 for e in ids]
        for e in ids:
            local[e] += 1
            counts[e] += 1
        a,b = [pieces[e//2] if k else [0.]*32 for e,k in zip(ids,keep)]
        origin = [c+v for c,v in zip(base,b)]
        direction = [v-u for v,u in zip(a,b)]
        loss, slope = prediction(origin,direction,g,target,w,backward)
        losses.append(loss)
        trace.append((i,j,keep[0],keep[1]))
        records.append((x,p,scores,i,j,g,slope))
    n = len(rows)
    f = [m/(2*n) for m in counts]
    lm = fsum(losses)/n
    aux = 4*fsum(sumprod(f,r[1]) for r in records)/n
    metrics = dict(lm=lm,aux=aux,total=lm+alpha*aux,
                   peak=max(counts)/(n/2),entropy=fsum(entropy)/n,
                   dropped=sum(2-int(a)-int(b) for _,_,a,b in trace))
    metrics.update({f"m{e}":m for e,m in enumerate(counts)})
    metrics.update({f"b{e}":v for e,v in enumerate(bias)})
    grad = [[0.]*32 for _ in router]
    if backward:
        for x,p,s,i,j,g,slope in records:
            center = sumprod(f,p)
            dl = [4*alpha*v*(share-center) for v,share in zip(p,f)]
            q = slope*g*(1-g)
            dl[i] += q*(1-s[i])
            dl[j] -= q*(1-s[j])
            for d,row in zip(dl,grad):
                for h,v in enumerate(x):
                    row[h] += d*v/n
    return metrics,grad,trace


def update(state, grad, record, rate):
    W,b = state
    router = [[v-.1*d for v,d in zip(row,g)] for row,g in zip(W,grad)]
    errors = [64-record[f"m{e}"] for e in range(4)]
    bias = [v+rate*((d>0)-(d<0)) for v,d in zip(b,errors)]
    return router,bias


def walk(w, panels, name, alpha, rate, start=0, stop=20, state=None):
    state = (initial(),[0.]*4) if state is None else state
    records = []
    for t in range(start,stop+1):
        train,grad,_ = evaluate(*state,panels[0],w,alpha,True)
        valid,_,_ = evaluate(*state,panels[1],w,alpha)
        for split,row in (("train",train),("valid",valid)):
            records.append(dict(run=name,step=t,split=split,**row))
        if t<stop:
            state = update(state,grad,train,rate)
    return records,state


def thresholds():
    # Rational scores make the exact three-way tie unambiguous.
    raw = [Q(n,10) for n in (6,5,4,2)]
    for k in range(21):
        d = Q(k,100)
        rank = [raw[0]-d,raw[1],raw[2]+d,raw[3]]
        i,j = sorted(range(4),key=lambda e:-rank[e])[:2]
        assert j == 1
        yield [float(d),i,j,float(raw[j]/(raw[i]+raw[j])),
               float(rank[j]/(rank[i]+rank[j]))]


def table(path, names, rows):
    with path.open("x",newline="") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(names)
        writer.writerows(rows)


def study(output=None):
    w = weights()
    panels = [split_panel(p,w) for p in prepare(w)]
    controls = {r:walk(w,panels,name,a,r)
                for name,(a,r) in ARMS.items() if name!="aux"}
    aux,_ = walk(w,panels,"aux",.1,0.)
    bias,state = controls[.01]
    rows = controls[0.][0]+aux+bias
    first,mid = walk(w,panels,"bias",0.,.01,stop=10)
    last,restored = walk(w,panels,"bias",0.,.01,start=10,state=mid)
    assert first[:-2]+last==bias and restored==state
    actual,_,old = evaluate(*state,panels[1],w,0.)
    reset,_,new = evaluate(state[0],[0.]*4,panels[1],w,0.)
    changes = sum(set(a[:2])!=set(b[:2]) for a,b in zip(old,new))
    assert changes>0
    print("Validation at state 20  LM   peak   drops")
    for r in rows:
        if r["step"]==20 and r["split"]=="valid":
            print(f"{r['run']:5} {r['lm']:.6e} {r['peak']:.5e} {r['dropped']:3d}")
    print("Restored at 10  identical continuation")
    print("Reset bias      changed sets",changes)
    print(f"Reset LM        {reset['lm']:.6e}  drops {reset['dropped']}")
    if output:
        output.mkdir(parents=True,exist_ok=False)
        table(output/"runs.csv",FIELDS,([r[k] for k in FIELDS] for r in rows))
        table(output/"thresholds.csv","d first second true1 wrong1".split(),thresholds())
        sweep = []
        for rate in RATES:
            logs,_ = controls[rate] if rate in controls else walk(w,panels,"bias",0.,rate)
            for r in logs:
                sweep.append([rate]+[r[k] for k in FIELDS[1:]])
        table(output/"rates.csv",["rate"]+FIELDS[1:],sweep)


def run_c032(folder):
    """Follow all six feedback rates and the separate auxiliary-only comparator."""
    import step_05_compare as reader
    from c032_router import compare, histories

    arms = dict(ARMS)
    arms.update({f'rate{rate}': (0., rate) for rate in RATES if rate not in (0., .01)})
    report, rows = compare(9, reader, arms, folder, feedback=sys.modules[__name__])
    histories(report, rows)
    return report



if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path)
    study(parser.parse_args().output)
