"""Validate and compare the two Chapter 8 per-target studies."""
import argparse
import csv
from math import fsum, isfinite
from pathlib import Path

FIELDS = "window position category first second gate baseline equal both shared routed neither swapped".split()


def load(path):
    result = []
    with Path(path).open(newline="") as fh:
        src = csv.reader(fh, strict=True)
        if next(src, None)!=FIELDS:
            raise ValueError("Wrong Chapter 8 column names")
        for i,row in enumerate(src):
            if len(row)!=len(FIELDS):
                raise ValueError("Incomplete or extra fields")
            w,t,c,a,b = map(int, row[:5])
            vals = list(map(float,row[5:]))
            if (w,t)!=divmod(i,16) or c not in range(3):
                raise ValueError("Incorrect row coordinates or input category")
            if not (0<=a<4 and 0<=b<4 and a//2!=b//2):
                raise ValueError("Expected one routed ID from each half")
            if not all(isfinite(v) and v>=0 for v in vals) or not .5<=vals[0]<1:
                raise ValueError("Invalid gate or loss")
            if abs(vals[1]-vals[2])>1e-10:
                raise ValueError("Equal weighting failed to recover the baseline")
            result.append(dict(zip(FIELDS,[w,t,c,a,b,*vals],strict=True)))
    if len(result)!=128:
        raise ValueError("Expected 128 predictions")
    return result


def compare(first,second):
    errors = []
    for i,(a,b) in enumerate(zip(load(first),load(second),strict=True)):
        for k in FIELDS:
            diff = abs(a[k]-b[k])
            if diff > (0 if k in FIELDS[:5] else 1e-9):
                raise ValueError(f"Target {i}, field {k} differs by {diff:.3e}")
            errors.append(diff)
    return max(errors)


def effect(rows):
    if not rows:
        raise ValueError("Empty comparison")
    return fsum(r["both"]-r["swapped"] for r in rows)/len(rows)


def influence(rows):
    return [(effect([r for r in rows if r["window"]==i]),
             effect([r for r in rows if r["window"]!=i])) for i in range(8)]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("first")
    p.add_argument("second")
    args=p.parse_args()
    print("128 matching rows, max error",format(compare(args.first,args.second),".3e"))
    data=load(args.first)
    print("Both minus swapped, nats per target")
    print("All windows",format(effect(data),"+.6e"))
    for i,(local,rest) in enumerate(influence(data)):
        print(f"{i}  alone {local:+.6e}  omitted {rest:+.6e}")
