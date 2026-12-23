"""Reproduce the two Chapter 10 comparisons with Python 3.12 or later.

Hold the updated model weights fixed while replacing the selection bias.
At state two, rebuild all admission decisions by replaying the queues
independently in each window. Compare this with pooled capacity.
"""
import csv
from dataclasses import replace
from math import exp, fsum, isclose, log
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1] / "book/saim"
REF = ROOT / "reference/ch10"
sys.path.insert(0, str(ROOT / "ch10/01_main-chapter-code"))
from reference_model import Design, Pass, batch, initial, step


def describe(model):
    data = model.metrics[1]
    return dict(requests=data["counts"], rejected=data["dropped"], lm=model.lm)


def changed(a,b):
    return [i for i,(old,new) in enumerate(zip(a,b,strict=True))
            if set(old)!=set(new)]


def one_window(ids,served,logits,labels,cfg):
    demand = [0]*cfg.experts
    admissions = [0]*cfg.experts
    loss = []
    received = [0,0,0]
    for pair,kept,row,y in zip(ids,served,logits,labels,strict=True):
        expected = []
        for e in pair:
            demand[e] += 1
            if demand[e] <= cfg.cap:
                expected.append(e)
                admissions[e] += 1
        assert sorted(expected)==kept
        received[len(expected)] += 1
        top = max(row)
        loss.append(top+log(fsum(exp(q-top) for q in row))-row[y])
    drops = sum(demand)-sum(admissions)
    assert drops==2*received[0]+received[1]
    return dict(requests=demand,admitted=admissions,rejected=drops,
                tokens_zero_one_two=received,mean_loss=fsum(loss)/len(labels))


def audit():
    cfg = Design()
    x,y = batch()
    w0,b0 = initial(cfg)
    dense,_ = initial(replace(cfg,mode="dense",prefix=cfg.layers))
    assert all(w0[k]==dense[k] for k in w0 if ".attn." in k or k.startswith("blocks.0."))
    assert all(w0[k]!=dense[k] for k in ("head.weight","embed.position.weight","embed.token.weight"))
    start = Pass(cfg,w0,b0).run(x,y,True)
    w1,b1 = step(start)
    control = Pass(cfg,w1,b0).run(x,y)
    actual = Pass(cfg,w1,b1).run(x,y,True)
    w2,b2 = step(actual)
    final = Pass(cfg,w2,b2).run(x,y)
    with (REF/"runs.csv").open(newline="") as f:
        canonical = [row for row in csv.DictReader(f) if row["run"]=="bias"]
    for state,row in zip((start,actual,final),canonical,strict=True):
        s = describe(state)
        assert s["requests"]==[int(row[f"m{j}"]) for j in range(4)]
        assert s["rejected"]==int(row["dropped"])
        assert isclose(s["lm"],float(row["lm"]),rel_tol=0,abs_tol=1e-12)
    diff = changed(control.metrics[1]["ids"],actual.metrics[1]["ids"])
    assert diff==[4]
    def requests_for_one(model):
        return {i for i,ids in enumerate(model.metrics[1]["ids"]) if 1 in ids}
    before,after,adjusted = map(requests_for_one,(start,control,actual))
    assert after==before-{0,6,14,15} and adjusted==after-{4}
    assert describe(control)["requests"]==[8,10,7,7]
    assert describe(control)["rejected"]==8 and round(control.lm,6)==2.119085
    assert describe(actual)["rejected"]==7 and round(actual.lm,6)==2.120251
    data = final.metrics[1]
    ref = json.loads((REF/"checks.json").read_text())
    assert data["ids"]==ref["final_ids"] and data["served"]==ref["final_served"]
    windows = []
    for i,labels in enumerate(y):
        rows = slice(i*len(labels),(i+1)*len(labels))
        windows.append(one_window(data["ids"][rows],data["served"][rows],
                                  final.logits[rows],labels,cfg))
    pooled = sum(max(m-len(y)*cfg.cap,0) for m in data["counts"])
    assert [w["requests"] for w in windows]==[[7,6,3,0],[1,5,4,6]]
    assert [w["admitted"] for w in windows]==[[4,4,3,0],[1,4,4,4]]
    assert [w["tokens_zero_one_two"] for w in windows]==[[1,3,4],[1,1,6]]
    assert [w["rejected"] for w in windows]==[5,3] and pooled==3
    assert isclose(fsum(w["mean_loss"] for w in windows)/len(y),final.lm,rel_tol=0,abs_tol=1e-12)
    assert [round(w["mean_loss"],5) for w in windows]==[1.79122,1.52155]
    return dict(state_one=dict(old_bias=describe(control),new_bias=describe(actual),
                               changed_rows=diff,loss_change=actual.lm-control.lm),
                state_two=dict(windows=windows,pooled_rejections=pooled,actual=describe(final)))


if __name__=="__main__":
    print(json.dumps(audit(),indent=2,allow_nan=False))
