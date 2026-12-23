"""Reload every final state and check losses at the twelve target positions."""
from dataclasses import asdict
import gzip
import json
from math import fsum, log, exp
from pathlib import Path
import sys
from engine import Trial, initial
from step_01_plan import ARMS, SEEDS, T, plan
from step_02_data import split, shift, decode
from step_03_measure import record
from step_06_report import REF


def load(folder,s,a):
    with gzip.open(folder/"states"/f"{s}_{a.name}.json.gz","rt") as f:
        raw = json.load(f)
    if (raw["arm"],raw["seed"],raw["step"])!=(asdict(a),s,48):
        raise ValueError("Wrong state")
    w = raw["weights"]
    b = {int(k):v for k,v in raw["bias"].items()}
    return w,b


def evaluate(folder):
    results = {}
    raw = (folder/"runs.jsonl").read_text().splitlines()
    final = {(p["seed"],p["arm"]):p for p in map(json.loads,raw) if p["step"]==48}
    train,valid = split()
    x,y = shift(valid)
    for s,a in plan():
        w,b = load(folder,s,a)
        if a.name=="one":
            key = "blocks.1.ffn.router.weight"
            assert w[key]==initial(a,s)[0][key]
        p = Trial(a,w,b).run(x,y)
        by_pos = []
        for t in range(T):
            by_row = []
            for j,logits in enumerate(p.logits[t::T]):
                m = max(logits)
                by_row.append(m+log(fsum(exp(v-m) for v in logits))-logits[y[j][t]])
            by_pos.append(fsum(by_row)/len(by_row))
        observed = final[s,a.name]
        assert abs(fsum(by_pos)/T-observed["lm"])<1e-9
        if a.k:
            rec = record(s,a,48,"valid",p,len(valid)*T)
            assert all(rec[k]==observed[k] for k in ("counts","rejected","empty"))
        results[s,a.name] = by_pos
    return results


def groups(values):
    return values[8], (fsum(values)-values[8])/11, fsum(values)/T


if __name__=="__main__":
    results = evaluate(Path(sys.argv[1]) if len(sys.argv)>1 else REF)
    print("Arm     first noun     others         all")
    for a in ARMS:
        cols = zip(*(results[s,a.name] for s in SEEDS))
        values = [fsum(row)/len(SEEDS) for row in cols]
        print(f"{a.name:7}", *(f"{v:12.6e}" for v in groups(values)))
