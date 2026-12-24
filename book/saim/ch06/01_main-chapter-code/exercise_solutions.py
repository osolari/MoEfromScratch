"""Recalculate the fifteen solutions with scalar Python, from the code directory."""
if __name__ == "__main__" and not __debug__:
    raise SystemExit("Run without -O so the arithmetic checks are active.")

from fractions import Fraction
from math import ceil, isclose
import csv
from pathlib import Path
from check_math import X, G, IDS, W, ORDER, LONG, admitted, slots, output, sigmoid

ROOT = Path(__file__).resolve().parents[2]


def solve():
    b,j=divmod(23,2)
    window,t=divmod(b,5)
    assert (b,window,t,j,4*window+2,2*b)==(11,2,1,1,10,22)
    yield "decode"
    order=[3*k+i for i in range(3) for k in range(2)]
    assert order==[0,3,1,4,2,5] and X[order[8//2]][0]==3!=X[4][0]
    yield "layout"
    assert (ORDER.index(8),ORDER.index(9),ORDER[6])==(8,6,9)
    yield "inverse"
    ids=[2,0,0,2,2,3]
    sort=sorted(range(6),key=ids.__getitem__)
    counts=[ids.count(i) for i in range(4)]
    starts=[sum(counts[:i]) for i in range(4)]
    assert counts==[2,0,3,1] and starts==[0,2,2,5]
    assert sort==[1,2,0,3,4,5]
    assert [i for i in sort if ids[:i].count(ids[i])>=2]==[4]
    yield "absent"
    busy=[sum(min(c,sum(e in row for row in LONG)) for e in range(4))
          for c in (7,8)]
    assert busy==[21,22] and [4*c-b for c,b in zip((7,8),busy)]==[7,10]
    assert 4*3*4*4==192
    yield "marginal"
    assert [ceil(6*f) for f in (Fraction(7,6), Fraction(7,6)+Fraction(1,10000),
                                Fraction(4,3),Fraction(4,3)+Fraction(1,10000))]==[7,8,8,9]
    yield "threshold"
    local=[i for i,keep in enumerate(admitted(1)) if keep]
    pooled=[i for i,e in enumerate(G) if sum(q%4==e%4 for q in G[:i])<2]
    assert local==[0,1,2,3,6,7,9,11] and pooled==[0,1,2,3,4,5,7,9]
    yield "isolation"
    u=sigmoid(1)
    assert all(isclose(output(c)[4][1]/u,p) for c,p in [(1,.1),(2,1.9)])
    assert isclose(1-output(1)[4][1]/u,.9)
    yield "survivor"
    grid=dict(slots(2))
    assert len(grid)==12 and 4*(16-len(grid))==16
    values=[[0]*4 if p in grid else [7]*4 for p in range(16)]
    assert sum(map(sum,values))==112 and all(sum(values[p])==0 for p in grid)
    yield "padding"
    revised=W.copy()
    revised[6:8]=reversed(revised[6:8])
    assert isclose(output(1,w=revised)[3][1]-output(1)[3][1],.8*u)
    yield "pairing"
    eps=1.e-5
    for k,expected in enumerate([-.1*u,.9*u]):
        def value(delta):
            a,b=(.9+delta,.1) if k==0 else (.9,.1+delta)
            return b*u/(a+b)
        assert abs((value(eps)-value(-eps))/(2*eps)-expected)<1.e-9
    assert admitted(1)[8:10]==[False,True]
    yield "derivatives"
    # Two separate rules under decoupled weight decay, no momentum.
    def update(theta,grad):
        return theta if grad is None else theta*(1-.1*.01)-.1*grad
    assert update(1.,None)==1. and update(1.,0.)==.999
    yield "unused"
    assert [(a+2*b,2*a+b) for a,b in [(1,1),(1,2)]]==[(3,3),(5,4)]
    yield "probe"
    with (ROOT/"reference/ch06/decoder.csv").open() as data:
        runs={r["case"]:r for r in csv.DictReader(data)}
    row=runs["8"]
    n,d,b=(int(row[k]) for k in ["targets","dropped","empty"])
    assert (d-2*b,n-d+b,2*n-d)==(2126,7662,17450)
    assert round(100*d/(2*n),2)==15.19
    yield "work"
    baseline=float(runs["dense"]["nll"])
    assert float(runs["14"]["nll"])<baseline<float(runs["15"]["nll"])
    assert all(int(runs[str(i)]["empty"])==0 for i in (14,15,16))
    yield "monotonicity"


if __name__=="__main__":
    for i,name in enumerate(solve(),1):
        print(f"6.{i} {name} PASS")
