"""Finite differences on untouched routes, plus an isolated queue failure.

For each full two-block model take a direction spanning all its parameters.
For a smaller three-block model take a direction per tensor and test two
separate routed layers. The signs of the bias updates use training requests.
"""
from dataclasses import replace
from math import fsum,sqrt,sumprod
from pathlib import Path
from random import Random
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"book/saim/ch10/01_main-chapter-code"))
from reference_model import ABC,Design,Pass,batch,initial,step


def decisions(p):
    return [(k,r["ids"],r["served"]) for k,r in p.metrics.items()]


def audit():
    x,y = batch()
    rng = Random(23)
    def directional(model,names):
        delta = {name:[[rng.choice((-1,1)) for _ in row] for row in model.w[name]]
                 for name in names}
        norm = sqrt(sum(len(r) for a in delta.values() for r in a))
        slope = fsum(sumprod(a,g) for k in names if k in model.grad
                     for a,g in zip(delta[k],model.grad[k],strict=True))/norm
        eps = 1e-5
        for _ in range(8):
            def probe(sign):
                w = model.w.copy()
                for name,dm in delta.items():
                    w[name] = [[v+sign*eps*dv/norm for v,dv in zip(row,u)]
                               for row,u in zip(w[name],dm)]
                return Pass(model.cfg,w,model.b).run(x,y)
            plus,minus = probe(1),probe(-1)
            if decisions(plus)==decisions(model)==decisions(minus):
                break
            eps *= .1
        else:
            raise RuntimeError("No stable selection interval")
        estimate = (plus.total-minus.total)/(2*eps)
        error = abs(estimate-slope)
        assert error<2e-7,(names,error)
        return dict(step=eps,analytic=slope,centered=estimate,error=error)
    whole = {}
    c = Design()
    for cfg in (replace(c,mode="dense",prefix=2),replace(c,mode="aux"),c):
        w,b = initial(cfg)
        p = Pass(cfg,w,b).run(x,y,True)
        assert set(w)==set(p.grad)
        whole[cfg.mode] = directional(p,sorted(w))
    w,b = step(p)
    second = Pass(c,w,b).run(x,y,True)
    whole["bias_state_one"] = directional(second,sorted(w))
    w,b = step(second)
    a = Pass(c,w,b,"last_first").run(x)
    altered = [row[:4]+[(i+1)%len(ABC) for i in row[4:]] for row in x]
    z = Pass(c,w,b,"last_first").run(altered)
    effect = []
    for j in range(2):
        for i in range(4):
            n = 8*j+i
            left,right = a.metrics[1],z.metrics[1]
            assert left["ids"][n]==right["ids"][n]
            if left["served"][n]!=right["served"][n]:
                def later(t):
                    return [sum(e in row for row in t["ids"][n+1:8*(j+1)]) for e in range(4)]
                effect.append(dict(window=j,position=i,ids=left["ids"][n],before=left["served"][n],
                                 after=right["served"][n],later_before=later(left),later_after=later(right),
                                 logit=max(abs(u-v) for u,v in zip(a.logits[n],z.logits[n]))))
    assert effect and all(row["position"]==3 for row in effect)
    tiny = Design(mode="aux",d=8,heads=2,layers=3,context=8,hidden=20,s=10,r=5)
    w,b = initial(tiny)
    p = Pass(tiny,w,b).run(x,y,True)
    per_tensor = {name:directional(p,[name]) for name in sorted(w)}
    assert set(p.metrics)=={1,2} and abs(p.total-p.lm-.1*p.penalty)<1e-12
    return dict(full=whole,per_tensor=per_tensor,queue_effect=effect,
                directions=len(whole)+len(per_tensor),
                max_error=max(r["error"] for r in [*whole.values(),*per_tensor.values()]))


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))
