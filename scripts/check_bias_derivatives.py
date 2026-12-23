"""Check Chapter 9 derivatives while enforcing identical rankings and admissions."""
import json
from math import sqrt,sumprod
from pathlib import Path
import random
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"book/saim/ch09/01_main-chapter-code"))
from experiments import ARMS, evaluate, initial, prepare, split_panel, update, weights


def check():
    w = weights()
    train,valid = (split_panel(p,w) for p in prepare(w))
    rng = random.Random(9)
    results = {}
    for arm,(alpha,rate) in ARMS.items():
        state = (initial(), [0.]*4)
        errors = []
        steps = []
        for t in range(21):
            r,g,tr = evaluate(*state,train,w,alpha,True)
            v = [rng.gauss(0.,1.) for _ in range(128)]
            length = sqrt(sumprod(v,v))
            v = [d/length for d in v]
            expected = sumprod(v,[x for row in g for x in row])
            eps = 1e-5
            for _ in range(8):
                def perturb(h):
                    new = [[x+h*v[32*i+j] for j,x in enumerate(row)] for i,row in enumerate(state[0])]
                    metrics,_,trace = evaluate(new,state[1],train,w,alpha)
                    return metrics["total"],trace
                a,ta = perturb(eps)
                b,tb = perturb(-eps)
                if ta==tr==tb:
                    break
                eps *= .1
            else:
                raise RuntimeError("No stable neighborhood")
            errors.append(abs(expected-(a-b)/(2*eps)))
            steps.append(eps)
            if t<20:
                state = update(state,g,r,rate)
        assert max(errors)<1e-8
        record = dict(directions=len(errors),max_error=max(errors),smallest_step=min(steps))
        if arm=="bias":
            final,_,full = evaluate(*state,valid,w,0.)
            reset,_,empty = evaluate(state[0],[0.]*4,valid,w,0.)
            record.update(validation=final,reset=reset,
                          set_changes=sum(set(a[:2])!=set(b[:2]) for a,b in zip(full,empty)),
                          changed_admissions=sum({e for e,k in zip(a[:2],a[2:]) if k} !=
                                                {e for e,k in zip(b[:2],b[2:]) if k}
                                                for a,b in zip(full,empty)))
        results[arm]=record
    return results


if __name__=="__main__":
    print(json.dumps(check(),indent=2))
