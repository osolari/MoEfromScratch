"""Check the three logs, binary splits and final states of a Chapter 11 replay."""
from pathlib import Path
import argparse
import gzip
import json
from math import isfinite, log, fsum


def require(ok,label):
    if not ok:
        raise ValueError(label)


def read(folder,stem):
    rows = (folder/(stem+".jsonl")).read_text().splitlines()
    return [json.loads(r) for r in rows]


def close(a,b,label="value"):
    if isinstance(a,float):
        require(type(b) in (int,float) and isfinite(a) and isfinite(b) and
                abs(a-b)<1e-9,label)
        return abs(a-b)
    require(type(a)==type(b),label)
    if isinstance(a,dict):
        require(a.keys()==b.keys(),label)
        return max((close(a[k],b[k],label+"."+str(k)) for k in a),default=0.)
    if isinstance(a,list):
        require(len(a)==len(b),label)
        return max((close(x,y,label) for x,y in zip(a,b)),default=0.)
    require(a==b,label)
    return 0.


def metrics(r,k):
    n = r["targets"]
    require(n in (48,192) and r["lm"]>=0,"Target count or loss")
    close(r["lm"]+.1*r["aux"],r["total"],"Objective")
    if r["arm"]!="aux":
        require(r["aux"]==0,"Unexpected penalty")
    if not k:
        require("counts" not in r and "rejected" not in r,"Dense routing")
        return
    m = r["counts"]
    require(len(m)==4 and sum(m)==n*k and min(m)>=0 and max(m)<=n,"Demand")
    f = [v/(n*k) for v in m if v]
    close(4*max(f),r["peak"],"Peak")
    close(-fsum(p*log(p) for p in f)/log(4),r["entropy"],"Entropy")
    close(r["rejected"]/(n*k),r["drop"],"Rejection rate")
    close(r["empty"]/n,r["uncovered"],"Uncovered rate")
    require(0<=r["empty"]<=n and k*r["empty"]<=r["rejected"]<=n*(k-1)+r["empty"],
            "Token counts")
    require(r["uncovered"]-1e-10<=r["lost"]<=1+1e-10,"Lost gate mass")


def check(folder):
    m = json.loads((folder/"manifest.json").read_text())
    records = read(folder,"runs")
    probes = read(folder,"probes")
    sweep = read(folder,"capacity")
    require(len(records)==1855 and len(probes)==60 and len(sweep)==20,"Record count")
    key = [(r["seed"],r["arm"],r["step"]) for r in probes]
    require(len(set(key))==60,"Duplicate trace")
    traces = dict(zip(key,probes))
    j = 0
    for s in m["seeds"]:
        for a in m["arms"]:
            b = [0.]*4
            for t in range(49):
                for part in (["valid"] if t%12==0 else [])+(["train"] if t<48 else []):
                    r = records[j]
                    j += 1
                    require((r["seed"],r["arm"],r["step"],r["split"])==
                            (s,a["name"],t,part),"Step order")
                    require(r["targets"]==(192 if part=="valid" else 48),"Batch size")
                    k = a["k"]
                    metrics(r,k)
                    if not k:
                        continue
                    close(b,r["bias"],"Feedback timing")
                    if part=="train" and a["mode"]=="bias":
                        target = 48*k/4
                        b = [v+.01*((z<target)-(z>target)) for v,z in zip(b,r["counts"])]
                    if part=="valid" and t in (0,48):
                        trace = traces[s,a["name"],t]
                        n = [0]*4
                        empty = rejected = 0
                        lost = []
                        for i,(row,used,g) in enumerate(zip(trace["ids"],trace["served"],
                                                         trace["gates"],strict=True)):
                            if i%12==0:
                                left = [6]*4
                            require(len(set(row))==len(row)==len(g)==k and
                                    set(row)<=set(range(4)) and min(g)>0,"Choices")
                            close(1.,sum(g),"Gate normalization")
                            require([e for e in row if left[e]>0]==used,"Window admission")
                            for e,v in zip(row,g):
                                n[e]+=1
                                left[e]-=1
                                if e not in used:
                                    rejected+=1
                                    lost.append(v)
                            empty+=not used
                        require((n,rejected,empty)==(r["counts"],r["rejected"],r["empty"]),
                                "Trace counts")
                        close(fsum(lost)/192,r["lost"],"Gate weight lost")
    require(j==1855,"Coverage")
    for i,r in enumerate(sweep):
        metrics(r,2)
        require((r["seed"],r["capacity"])==(m["seeds"][i//4],(3,6,9,12)[i%4]),"Sweep order")
    return m,records,probes,sweep


def compare(ref,trial):
    left,right = check(ref),check(trial)
    for m in (left[0],right[0]):
        require(m.pop("backend") in ("scalar","torch"),"Backend")
    gap = max(close(a,b) for a,b in zip(left,right))
    for name in ("train.bin","valid.bin"):
        require((ref/name).read_bytes()==(trial/name).read_bytes(),name)
    states = sorted((ref/"states").glob("*.json.gz"))
    require(len(states)==len(list((trial/"states").glob("*.json.gz")))==35,"State count")
    for p in states:
        with gzip.open(p,"rt") as f, gzip.open(trial/"states"/p.name,"rt") as g:
            gap = max(gap,close(json.load(f),json.load(g),p.name))
    return gap


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference",type=Path)
    p.add_argument("candidate",type=Path)
    args = p.parse_args()
    print(f"35 matched runs  maximum gap {compare(args.reference,args.candidate):.3e}")
