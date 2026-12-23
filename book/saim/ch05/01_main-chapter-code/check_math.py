"""Independent Chapter 5 arithmetic. Run with no argument or a section number 1..6."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from math import exp, fsum, isclose, log, log1p
from pathlib import Path
import random

X = [(1, 0), (0, 1), (1, 1), (-1, 1)]
# Scores in hundredths. Ratios are computed with exact rational arithmetic.
A = [(10, 80, 15, 20), (60, 10, 40, 20), (10, 51, 49, 20), (10, 70, 20, 30)]
PAIRS = [(1, 3), (0, 2), (1, 2), (1, 3)]
W = [(2, -1), (-1, 2), (1, 1), (-2, -4)]


def check(value):
    if not value:
        raise ArithmeticError("Chapter 5 check failed")


def ss(x, places=4):
    return f"{float(x):.{places}e}"


def vec(x, places=4):
    return "[" + ", ".join(ss(v, places) for v in x) + "]"


def sigmoid(x):
    return 1 / (1 + exp(-x))


def expert(e, x):
    return (e + 1) * x * x * sigmoid(x)


def requests(row, k):
    ids = sorted(range(len(row)), key=lambda i: (-row[i], i))[:k]
    total = sum(row[e] for e in ids)
    return [(e, Q(row[e], total)) for e in ids]


def trial(rows, k, c):
    loads = Counter()
    paths = []
    for row in rows:
        pair = []
        for e, w in requests(row, k):
            keep = c is None or loads[e] < c
            loads[e] += 1
            pair.append((e, w, keep))
        paths.append(pair)
    freq = [i / (k * len(rows)) for i in loads.values()]
    r = [sum(keep for _, _, keep in path) for path in paths]
    lost = sum(w for path in paths for _, w, keep in path if not keep)
    stats = dict(k=k, c=c, loads=[loads[i] for i in range(len(rows[0]))],
                 dropped=k*len(rows)-sum(r), partial=sum(0 < v < k for v in r),
                 empty=r.count(0), entropy=-fsum(p*log(p) for p in freq),
                 lost=float(lost/len(rows)), peak=float(sum(row[0][1] for row in paths)/len(rows)))
    return paths, stats


def paths():
    for k in (1, 2):
        positioned, stats = trial(A, k, None)
        ids = [tuple(e for e, _, _ in path) for path in positioned]
        check(ids == [pair[:k] for pair in PAIRS])
        loads = stats["loads"]
        check(loads == ([1, 3, 0, 0] if k == 1 else [1, 3, 2, 2]))
        print("K", k, " loads", loads, " occupied experts", sum(n > 0 for n in loads))
    print("Pairs:", [list(row) for row in ids])
    print("Expert projection MACs:", 4*12, "and", 8*12)


def gates():
    paths, _ = trial(A, 2, None)
    for n, path in enumerate(paths):
        w = [v for _, v, _ in path]
        check(sum(w) == 1)
        print("Row", n, " gates", vec(w, 2))
    u = sigmoid(1)
    y = 2.4*u
    grad = [0., 2*u-y, 0., 4*u-y]
    def value(a, b):
        return (a*2*u + b*4*u)/(a+b)
    h = 1.e-5
    for da, db, j in [(h, 0, 1), (0, h, 3)]:
        d = (value(.8+da, .2+db) - value(.8-da, .2-db)) / (2*h)
        check(abs(d-grad[j]) < 1.e-9)
    check(abs(.8*grad[1] + .2*grad[3]) < 1.e-14)
    print("First feature:", ss(y, 5))
    print("Score derivatives:", vec(grad, 5))


def dispatch():
    for c in (None, 2, 1):
        paths, stats = trial(A, 2, c)
        grouped = [[0., 0.] for _ in X]
        for e in range(4):
            for n, path in enumerate(paths):
                for i, w, ok in path:
                    if i == e and ok:
                        for d, x in enumerate(X[n]):
                            grouped[n][d] += float(w)*expert(e, x)
        for n, path in enumerate(paths):
            scale = sum(w*(i+1) for i,w,ok in path if ok)
            for d, x in enumerate(X[n]):
                check(isclose(grouped[n][d], float(scale)*x*x*sigmoid(x), abs_tol=1.e-13))
        r = [sum(ok for i, w, ok in path) for path in paths]
        check(r == {None:[2,2,2,2],2:[2,2,2,1],1:[2,2,0,0]}[c])
        print("Capacity", c, "paths", r, "last row", vec(grouped[-1]))
    print("Swapped first row:", vec([3.6*sigmoid(1), 0.], 5))


def compare():
    rng = random.Random(17)
    sampled = [[rng.randint(1, 99) for _ in range(4)] for _ in range(16)]
    result = {}
    print("K c loads  rejected partial empty lost_mass")
    for name, rows in [("worked", A), ("sampled", sampled)]:
        records = []
        for k in [1, 2]:
            for c in (len(rows)//4, len(rows)//2):
                _, r = trial(rows,k,c)
                check(r['dropped'] == sum(max(0, a-c) for a in r['loads']))
                print(k, c, r['loads'], r['dropped'], r['partial'], r['empty'], ss(r['lost']))
                records.append(r)
        result[name] = records
    check(isclose(result["worked"][3]["lost"], .175))
    return result


def stable():
    def logsigmoid(t):
        return min(t, 0.) - log1p(exp(-abs(t)))
    def pair(a, b):
        s, t = logsigmoid(a), logsigmoid(b)
        u = exp(t-s)
        return (1/(1+u), u/(1+u))
    w = pair(-1000., -1001.)
    check(isclose(w[0],sigmoid(1)) and exp(-1000.) == 0)
    print("Negative pair:",vec(w,5))
    print("Positive pair:",vec(pair(101.,100.),5))
    print("Clamped sum:", ss((8.e-13+2.e-13)/1.e-8,2))
    print("Rescaled pair:", vec([Q(8,10),Q(2,10)],2))
    a,b = .3,-.6
    p,q = pair(a,b)
    grad = (p*q*sigmoid(-a),-p*q*sigmoid(-b),0.)
    h=1.e-5
    for da,db,j in [(h,0,0),(0,h,1)]:
        d=(pair(a+da,b+db)[0]-pair(a-da,b-db)[0])/(2*h)
        check(abs(d-grad[j])<1.e-9)
    print("Gradient:",vec(grad,4))


def layer():
    x,y=X[0]
    logits=[x*a+y*b for a,b in W]
    ids=sorted(range(4),key=lambda e:-logits[e])[:2]
    scores=[sigmoid(logits[i]) for i in ids]
    w=[s/sum(scores) for s in scores]
    out=[fsum(w[j]*expert(i,v) for j,i in enumerate(ids)) for v in X[0]]
    check(ids==[0,2] and abs(out[0]-1.3942)<.00001 and out[1]==0)
    print("Row 0",ids,vec(w,5),vec(out,5))
    print("Targets",643*16,"requests",643*16*2)
    print("Parameters",23168+3*3*32*64+4*32)
    print("Branch MACs per fully served row",4*32+2*3*32*64)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section",nargs="?",type=int,choices=range(1,7))
    parser.add_argument("--json", type=Path)
    args=parser.parse_args()
    if args.json and args.section not in (4,None):
        parser.error("Use --json with Section 4 or all sections")
    for n,func in enumerate((paths,gates,dispatch,compare,stable,layer),1):
        if args.section in (None,n):
            value=func()
            if value is not None and args.json:
                with args.json.open("x") as stream:
                    json.dump(value,stream,indent=2,allow_nan=False)
