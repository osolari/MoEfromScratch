"""Execute the six worked calculations without PyTorch."""
import argparse
from fractions import Fraction as Q
from math import exp,log
from pathlib import Path
import csv

REF = Path(__file__).resolve().parents[2]/"reference/ch09"


def cost():
    def objective(x,a):
        return .4-.02*(x-log(3))+a*2/(1+exp(-x))
    for alpha in (0.,.1):
        x,h = log(3),1e-5
        slope = (objective(x+h,alpha)-objective(x-h,alpha))/(2*h)
        assert abs(slope+.02-alpha*3/8)<1e-10
        print(f"alpha {alpha:.1e}  total {objective(x,alpha):.2e}  "
              f"slope {slope:+.3e}  step {-.1*slope:+.3e}")


def state():
    w = [1.,-1.,1.,-1.]+[0.]*124
    new = [x-.1*2*x for x in w]
    print("Projection weights",len(w),"buffer entries",4)
    print(f"Weight change {sum((x-y)**2 for x,y in zip(w,new))**.5:.3e}")


def route(d):
    s = [Q(k,10) for k in (6,5,4,2)]
    r = [s[0]-d,s[1],s[2]+d,s[3]]
    i,j = sorted(range(4),key=lambda e:-r[e])[:2]
    return [i,j],s[j]/(s[i]+s[j]),r[j]/(r[i]+r[j])


def choice():
    for k in (0,8,10,12,14):
        ids,g,bad = route(Q(k,100))
        print(f"d {k/100:.2e}  IDs {ids}  ID 1 gate {float(g):.5e}  "
              f"wrong {float(bad):.5e}")


def sign(counts):
    total = sum(counts)
    return [(total>len(counts)*m)-(total<len(counts)*m) for m in counts]


def feedback():
    def tick(counts):
        return [format(.02*v,"+.2e") for v in sign(counts)]
    print("From requests"," ".join(tick([8,2,1,1])))
    print("From admissions"," ".join(tick([2,2,1,1])))
    b = [0,0]
    for _ in range(3):
        ids = int(51+b[0]<49+b[1])
        counts = [0,0]
        counts[ids] = 2
        print("Rank in hundredths",[51+b[0],49+b[1]],"requests",counts)
        b = [x+2*v for x,v in zip(b,sign(counts))]


def records():
    with (REF/"runs.csv").open(newline="") as stream:
        return {(r["run"],int(r["step"]),r["split"]):r
                for r in csv.DictReader(stream)}


def methods():
    rows = records()
    for arm in ("task","aux","bias"):
        r = rows[arm,20,"valid"]
        m = [int(r[f"m{i}"]) for i in range(4)]
        floor = sum(max(n-64,0) for n in m)
        print(f"{arm:5}  {m}  pooled {floor}  extra {int(r['dropped'])-floor}")
    a,b = (rows[k,20,"valid"] for k in ("task","bias"))
    print(f"Bias minus task  LM {float(b['lm'])-float(a['lm']):+.6e}  "
          f"reject rate {(int(b['dropped'])-int(a['dropped']))/256:+.4e}")


def restart():
    ids,g,_ = route(Q(12,100))
    y = [2+1+9*(1-g),3-1+9*g]
    print("IDs",ids,"output"," ".join(format(float(x),".2e") for x in y))
    print("Records",11*2,"+",11*2,"-",2,"=",21*2)
    r = records()["bias",10,"train"]
    print("Saved bias"," ".join(f"{float(r[f'b{e}']):+.2e}" for e in range(4)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("section",nargs="?",type=int,choices=range(1,7))
    selected = p.parse_args().section
    for i,fn in enumerate((cost,state,choice,feedback,methods,restart),1):
        if selected in (None,i):
            fn()
