"""Compare Chapter 10 smoke runs, including which state generated each record."""
import argparse
import csv
from math import isfinite
from pathlib import Path

HEADER = "run step lm aux total dropped m0 m1 m2 m3 b0 b1 b2 b3".split()
ARMS = ("dense","aux","bias")
EXACT = ("step","dropped","m0","m1","m2","m3")


def check(test,message):
    if not test:
        raise ValueError(message)


def load(path):
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        check(reader.fieldnames==HEADER,"Columns")
        data = list(reader)
    check(len(data)==9,"Expected nine rows")
    for i,r in enumerate(data):
        check(None not in r and None not in r.values(),"Malformed record")
        for name in HEADER[1:]:
            r[name] = int(r[name]) if name in EXACT else float(r[name])
            check(isfinite(r[name]),"Nonfinite number")
        k,t = divmod(i,3)
        check((r["run"],r["step"])==(ARMS[k],t),"Order")
        m = [r[f"m{j}"] for j in range(4)]
        check(sum(m)==(32 if k else 0) and min(m)>=0 and max(m)<=16,"Requests")
        check(sum(max(v-8,0) for v in m)<=r["dropped"]<=16*bool(k),"Admissions")
        check(r["lm"]>=0 and (0<=r["aux"]<=4 if k==1 else r["aux"]==0),"Loss")
        check(abs(r["total"]-r["lm"]-.1*r["aux"])<1e-10,"Total")
        for j in range(4):
            expected = 0.
            if k==2 and t:
                prev = data[i-1]
                x = prev[f"m{j}"]
                expected = prev[f"b{j}"]+.01*((x<8)-(x>8))
            check(abs(r[f"b{j}"]-expected)<1e-12,"Bias timing")
    for name in ("lm","dropped",*EXACT[2:]):
        check(abs(data[3][name]-data[6][name])<1e-10,"Sparse initialization")
    return data


def compare(reference,candidate):
    diff = 0.
    for a,b in zip(load(reference),load(candidate),strict=True):
        for k in HEADER[1:]:
            err = abs(a[k]-b[k])
            check(err<=(0 if k in EXACT else 1e-9),f"Mismatch {a['run']} {a['step']} {k}")
            diff = max(diff,err)
    return diff


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference",type=Path)
    parser.add_argument("candidate",type=Path)
    a = parser.parse_args()
    print(f"9 matching records  largest difference {compare(a.reference,a.candidate):.3e}")
