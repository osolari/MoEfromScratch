"""Numerical checks for Exercises 7.1–7.15. No tensor package required."""
if __name__ == "__main__" and not __debug__:
    raise SystemExit("Run without -O so the arithmetic checks are active.")

import csv
from fractions import Fraction as Q
from math import exp, isclose, log
from pathlib import Path
from check_math import ROW, REPEAT, fields, softmax
from experiments import gates


def verify():
    def ok(n,name,test):
        assert test, name
        print(f"7.{n} {name} PASS")
    choices=[(0,1),(0,2),(0,1),(0,3)]
    m=[sum(e in row for row in choices) for e in range(4)]
    ok(1,"shares",m==[4,2,1,1] and max(m)/(sum(m)/4)==2 and m[0]/4==1)
    drops=lambda m:sum(max(0,x-1) for x in m)
    ok(2,"admission",[drops(row) for row in ([4,4,0,0],[3,3,1,1])]==[6,4])
    p=[Q(51,100),Q(51,100),Q(1,100)]
    f=sum(x>Q(1,2) for x in p)/Q(3)
    mean=sum(p)/3
    ok(3,"below_one",2*(f*mean+(1-f)*(1-mean))==Q(403,450))
    counts,prob,a=fields(REPEAT)
    wrong=sum(x*y for x,y in zip(counts,prob))
    ok(4,"factor",wrong==3 and .05*wrong==.1*a)
    h=1e-5
    def derivative(fn):return (fn(h)-fn(-h))/(2*h)
    v=derivative(lambda d:fields([[ROW[0],ROW[1],d,0]]+REPEAT[1:])[2])
    ok(5,"unused",abs(v+3/64)<1e-9)
    ok(6,"weight",Q(3,100)/(Q(3,2)-1)==Q(6,100))
    v=derivative(lambda d:gates([ROW[0]+d,*ROW[1:]],[0,1])[1])
    ok(7,"rejection",abs(v+6/121)<1e-9)
    x=[log(v) for v in [.97,.01,.01,.01]]
    ok(8,"sharp",abs(softmax(x)[1])<1e-12 and isclose(fields([x]*4)[2],1.96))
    ok(9,"squares",sum(x*x for x in (2,-2))/2==4 and sum((2,-2))==0)
    x=[12,0,0,0]
    ok(10,"confidence",softmax(x)[0][0]>.99998 and round(gates(x,[0,1])[0],5)==.66667)
    ok(11,"merge",max([1,1,3,3])/2==1.5)
    keep=lambda row:sum(min(2,x) for x in row)
    ok(12,"windows",16-keep([4,4,0,0])-keep([0,0,4,4])==8)
    ok(13,"bound",sum(max(0,x-64) for x in [38,90,66,62])==28)
    path=Path(__file__).resolve().parents[2]/"reference/ch07/training.csv"
    with path.open() as f:
        final={r["run"]:r for r in csv.DictReader(f)
               if r["split"]=="valid" and r["step"]=="20"}
    a,b=final["task"],final["both"]
    ok(14,"paired",int(a["dropped"])-int(b["dropped"])==2 and
       isclose(float(b["lm"])-float(a["lm"]),.00070957442,abs_tol=1e-10))
    shifted=[v-log(8) for v in ROW]
    ok(15,"common_shift",isclose(fields([shifted]*4)[2],1.5) and
       isclose(gates(shifted,[0,1])[0],5/8) and isclose(gates(ROW,[0,1])[0],6/11))


if __name__=="__main__":
    verify()
