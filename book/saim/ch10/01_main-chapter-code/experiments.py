"""Execute the Chapter 10 study with a standard-library CPU model."""
import argparse
import csv
from dataclasses import asdict, replace
import json
from math import fsum, sqrt, sumprod
from pathlib import Path
from tempfile import TemporaryDirectory
from reference_model import ABC, Design, Pass, batch, encode, initial, step

RUN = "run step lm aux total dropped m0 m1 m2 m3 b0 b1 b2 b3".split()


def table(path,header,rows):
    with path.open("x",newline="") as f:
        w = csv.DictWriter(f,header,lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def record(run,t,model):
    metrics = model.metrics.get(1,{})
    counts = metrics.get("counts",[0]*4)
    bias = model.b.get(1,[0.]*4)
    row = dict(run=run,step=t,lm=model.lm,aux=model.penalty,
               total=model.total,dropped=metrics.get("dropped",0))
    for j in range(4):
        row[f"m{j}"],row[f"b{j}"] = counts[j],bias[j]
    return row


def train(cfg):
    w,b = initial(cfg)
    x,y = batch()
    rows,steps = [],[]
    for t in range(3):
        model = Pass(cfg,w,b).run(x,y,t<2)
        rows.append(record(cfg.mode,t,model))
        if t<2:
            assert w.keys()==model.grad.keys()
            norms = {k:sqrt(fsum(sumprod(r,r) for r in g)) for k,g in model.grad.items()}
            assert min(norms.values())>0 and max(norms.values())<1e4
            steps.append(norms)
            w,b = step(model)
    return rows,steps,model


def generate(cfg,w,b):
    ids = encode("ada ")
    for _ in range(4):
        last = Pass(cfg,w,b).run([ids[-cfg.context:]]).logits[-1]
        ids.append(max(range(len(last)),key=last.__getitem__))
    return "".join(ABC[i] for i in ids)


def checkpoint(model):
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"state.json"
        state = dict(cfg=asdict(model.cfg),matrices=model.w,adjustments=model.b,step=2)
        path.write_text(json.dumps(state,allow_nan=False,separators=(",",":")))
        saved = json.loads(path.read_text())
    cfg = Design(**saved["cfg"])
    w,b = saved["matrices"],{int(i):v for i,v in saved["adjustments"].items()}
    assert saved["step"]==2 and (cfg,w,b)==(model.cfg,model.w,model.b)
    test = Pass(cfg,w,b).run(batch()[0])
    assert test.logits==model.logits and test.metrics==model.metrics
    text = generate(cfg,w,b)
    assert b==model.b and text==generate(model.cfg,model.w,model.b)
    return text


def differences(a,b):
    return [max(abs(x-y) for x,y in zip(s,t,strict=True)) for s,t in zip(a,b,strict=True)]


def causality(model):
    x,_ = batch()
    t = len(x[0])
    changed = [r[:4]+[(v+1)%len(ABC) for v in r[4:]] for r in x]
    rows = []
    for fault in (None,"lookahead","last_first"):
        def run(data):
            return Pass(model.cfg,model.w,model.b,fault).run(data).logits
        plain = run(x)
        perturbed = run(changed)
        delta = differences(plain,perturbed)
        for i in range(t):
            rows.append(dict(mode=fault or "correct",position=i,
                             maximum=max(delta[i::t])))
        if fault is None:
            assert plain==model.logits
            assert all(plain[j*t:(j+1)*t]==run([row]) for j,row in enumerate(x))
            assert max(delta[:4]+delta[t:t+4])==0 and max(delta[4:t])>0
        else:
            assert max(delta[:4]+delta[t:t+4])>1e-6
    return rows


def capacity(model):
    # With only one sparse block its incoming states and requests cannot
    # depend on the local quota. Recalculate actual predictions at each c.
    cfg = model.cfg
    x,y = batch()
    req = model.metrics[1]["ids"]
    work = []
    for c in [1,2,3,4,5,6,7,8,16,32]:
        candidate = Pass(replace(cfg,cap=c),model.w,model.b).run(x,y)
        data = candidate.metrics[1]
        assert data["ids"]==req
        active = sum(map(len,data["served"]))
        slots = len(x)*cfg.experts*c
        assert active==sum(min(c,sum(j in r for r in req[start:start+8]))
                           for start in (0,8) for j in range(cfg.experts))
        work.append(dict(capacity=c,admitted=active,dropped=32-active,
                         slots=slots,empty=slots-active,lm=candidate.lm))
    return work


def study(output=None):
    c = Design()
    runs = []
    checks = {"norms":{}}
    for cfg in (replace(c,mode="dense",prefix=2),replace(c,mode="aux"),c):
        rows,norms,model = train(cfg)
        checks["norms"][cfg.mode] = norms
        runs.extend(rows)
        print(f"{cfg.mode:5}  "+"  ".join(f"{r['lm']:.6e}" for r in rows))
    checks["sample"] = checkpoint(model)
    checks["exact_reload"] = True
    checks["training_examples"] = batch()
    checks["final_ids"] = model.metrics[1]["ids"]
    checks["final_served"] = model.metrics[1]["served"]
    print(f"Reload exact  greedy {checks['sample']!r}")
    effects = causality(model)
    checks["prefix"] = {}
    for mode in ("correct","lookahead","last_first"):
        before = max(r["maximum"] for r in effects if r["mode"]==mode and r["position"]<4)
        checks["prefix"][mode] = before
        print(f"Prefix {mode:10} {before:.4e}")
    work = capacity(model)
    assert work[3]["dropped"]==runs[-1]["dropped"]
    if output:
        output.mkdir(parents=True,exist_ok=False)
        for name,rows,header in [("runs",runs,RUN),("causality",effects,effects[0]),
                                 ("work",work,work[0])]:
            table(output/(name+".csv"),header,rows)
        (output/"checks.json").write_text(json.dumps(checks,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path)
    study(parser.parse_args().output)
