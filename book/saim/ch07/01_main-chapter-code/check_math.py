"""Check one section or all six using only standard-library arithmetic."""
import argparse
from math import exp, fsum, log, sqrt, sumprod
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools"))
from audit_training import (evaluate, initial, prepare, softmax, weights, walk)
sys.path.pop(0)
from moefs_display import sci

ROW = [log(v) for v in (4,2,1,1)]
REPEAT = [ROW]*4
ROTATE = [ROW[-i:]+ROW[:-i] for i in range(4)]


def fields(rows):
    hard = [0]*4
    mass = [0.]*4
    for x in rows:
        for e in sorted(range(4),key=lambda e:-x[e])[:2]:
            hard[e] += 1
        for e,p in enumerate(softmax(x)[0]):
            mass[e] += p/len(rows)
    return hard, mass, 4*sumprod(hard,mass)/(2*len(rows))


def norm(g):
    return sqrt(fsum(v*v for row in g for v in row))


def checks(i):
    if i==1:
        for x in [REPEAT,ROTATE]:
            m = fields(x)[0]
            served = [min(2,v) for v in m]
            print("Requests",m,"admitted",served)
            print("Peak",sci(max(m)/2,1),"empty",m.count(0),"drops",8-sum(served))
        assert fields(REPEAT)[0]==[4,4,0,0] and m==[2]*4
    elif i==2:
        for x,expected in zip([REPEAT,ROTATE,[[0]*4]*4],[1.5,1.,1.]):
            m,p,a = fields(x)
            assert abs(a-expected)<1e-14
            print("Counts",m,"auxiliary",sci(a))
        grad = []
        for e in range(4):
            losses = []
            for d in [-1e-5,1e-5]:
                x = [r.copy() for r in REPEAT]
                x[0][e]+=d
                losses.append(fields(x)[2])
            grad.append((losses[1]-losses[0])/2e-5)
        assert max(abs(v-g) for v,g in zip(grad,[1/16,1/32,-3/64,-3/64]))<1e-9
        print("First row",sci(grad,5))
    elif i==4:
        for row in [ROW,[v-log(8) for v in ROW],[20*v for v in ROW]]:
            p,h = softmax(row)
            a,b = [1/(1+exp(-v)) for v in row[:2]]
            print("p0",sci(p[0],6),"gate0",sci(a/(a+b),6),
                  "z",sci(h*h if abs(h)>1e-14 else 0.,5))
        assert abs(softmax([v-log(8) for v in ROW])[1])<1e-14
        assert p[0]>.99999 and abs(a/(a+b)-.5)<1e-6
    else:
        w=weights()
        panels=prepare(w)
        if i==3:
            r,g,_=evaluate(initial(),panels[0],w,.1,0.)
            assert len(g)*len(g[0])==128 and norm(g)>0
            for key in ["lm","aux","total"]:
                print(key,sci(r[key],6))
            print("Gradient norm",sci(norm(g),5))
        if i==5:
            r,g,_=evaluate(initial(),panels[0],w,.1,.01)
            u=[[x-.1*d for x,d in zip(line,grad)]
               for line,grad in zip(initial(),g)]
            after=evaluate(u,panels[0],w,.1,.01)[0]
            for j,m in enumerate((r,after)):
                print("State",j,"entropy",sci(m["entropy"],6),
                      "max abs",sci(m["max_abs"],6))
                print("Demand",[m[f"m{e}"] for e in range(4)],"drops",m["dropped"])
            print("Router change",sci(.1*norm(g),5))
        if i==6:
            rows=list(walk(w,panels))
            assert len(rows)==126
            a,b=[r for r in rows if r["split"]=="valid" and r["step"]==20
                 and r["run"] in ("task","both")]
            print("Records",len(rows),"targets per panel",len(panels[0]))
            print("Combined minus task at state 20 on validation")
            print("LM",sci(b["lm"]-a["lm"],6),"drops",b["dropped"]-a["dropped"])
            assert a["dropped"]-b["dropped"]==2 and b["lm"]>a["lm"]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("section",nargs="?",type=int,choices=range(1,7))
    section=p.parse_args().section
    for k in ([section] if section else range(1,7)):
        checks(k)
