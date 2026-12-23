"""Compare the three Chapter 9 trajectories, including bias timing and quota counts."""
import argparse
import csv
from math import isfinite, log
from pathlib import Path

HEADER = "run step split lm aux total peak entropy dropped m0 m1 m2 m3 b0 b1 b2 b3".split()
INTS = ("step","dropped","m0","m1","m2","m3")
ARMS = ("task","aux","bias")


def require(condition,message):
    if not condition:
        raise ValueError(message)


def load(path):
    with Path(path).open(newline="") as stream:
        table = csv.DictReader(stream)
        require(table.fieldnames==HEADER,"Unexpected columns")
        rows = list(table)
    require(len(rows)==126,"Expected 126 rows")
    for pos,r in enumerate(rows):
        require(None not in r and None not in r.values(),"Malformed row")
        for k in HEADER:
            if k not in ("run","split"):
                r[k] = int(r[k]) if k in INTS else float(r[k])
                require(isfinite(r[k]),"Nonfinite "+k)
        run = ARMS[pos//42]
        step = (pos%42)//2
        split = ("train","valid")[pos%2]
        require((r["run"],r["step"],r["split"])==(run,step,split),"Wrong state or split")
        counts = [r[f"m{e}"] for e in range(4)]
        require(sum(counts)==256 and min(counts)>=0 and max(counts)<=128,"Bad request counts")
        require(r["peak"]==max(counts)/64,"Peak ratio")
        lower = sum(max(m-64,0) for m in counts)
        require(lower<=r["dropped"]<=128,"Impossible rejection count")
        require(0<=r["entropy"]<=log(4)+1e-12 and 0<=r["aux"]<=4 and r["lm"]>=0,
                "Diagnostic bounds")
        a = .1 if run=="aux" else 0.
        require(abs(r["total"]-r["lm"]-a*r["aux"])<1e-10,"Training objective")
        for e in range(4):
            expected = 0.
            if step and run=="bias":
                prev = rows[pos-2-pos%2]
                err = 64-prev[f"m{e}"]
                expected = prev[f"b{e}"]+.01*((err>0)-(err<0))
            require(abs(r[f"b{e}"]-expected)<1e-12,"Training feedback timing")
        if step==0:
            for k in HEADER[3:]:
                if k!="total":
                    require(abs(r[k]-rows[pos%2][k])<1e-10,"Unequal initial conditions")
    return rows


def compare(reference,candidate):
    left,right = load(reference),load(candidate)
    worst = 0.
    for a,b in zip(left,right,strict=True):
        for key in HEADER[3:]:
            err = abs(a[key]-b[key])
            limit = 0 if key in INTS else 1e-9
            require(err<=limit,f"Difference at {b['run']} {b['step']} {b['split']} {key}")
            worst = max(worst,err)
    return worst


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference",type=Path)
    p.add_argument("candidate",type=Path)
    args = p.parse_args()
    print(f"126 matching records, maximum discrepancy {compare(args.reference,args.candidate):.3e}")
