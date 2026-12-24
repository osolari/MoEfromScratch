"""Trace the shift, and isolate the decision change during update 11."""
import argparse
import csv
from math import fsum, log, sumprod
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"tools"))
from audit_training import (SCALES, evaluate, initial, prediction, prepare,
                            softmax, weights, sigmoid, selected_weights)
sys.path.pop(0)


def gates(logits, ids):
    scores = [sigmoid(v) for v in logits]
    return selected_weights(logits, scores, ids, require_mass=False)


def sweep():
    for i in range(-32,33):
        d = i/8
        row = [log(v/8)+d for v in [4,2,1,1]]
        p,h = softmax(row)
        assert abs(h-d) < 1e-12
        yield [d,p[0],gates(row,[0,1])[0],2*sum(p[:2]),h*h]


def trace():
    w = weights()
    panel = prepare(w)[0]
    router = initial()
    for step in range(11):
        old,grad,paths = evaluate(router,panel,w,.1,0.)
        router = [[v-.1*d for v,d in zip(row,g)] for row,g in zip(router,grad)]
    new,_,next_paths = evaluate(router,panel,w,.1,0.)
    assert old['dropped']==33 and new['dropped']==32
    changes = []
    for n,((t,u,x,f,y),prev,after) in enumerate(zip(panel,paths,next_paths,strict=True)):
        scores = [sumprod(row,x) for row in router]
        def compute(path):
            ids,factors = path
            scale = sumprod(gates(scores,ids),factors)
            return prediction(u,f,scale,y,w,False)[0]
        # Recompute the old selected gates at the new logits.
        fixed,actual = compute(prev),compute(after)
        changes.append([n//16,t,int(prev[0]!=after[0]),
                        int({e for e,a in zip(*prev) if a} !=
                            {e for e,a in zip(*after) if a}),fixed,actual])
    fixed = fsum(r[4] for r in changes)/len(panel)
    assert abs(fsum(r[5] for r in changes)/len(panel)-new['lm'])<1e-13
    assert len(changes)==128
    return changes,old['lm'],fixed,new['lm']


def run(out=None):
    rows = list(sweep())
    changes,before,fixed,after = trace()
    if out:
        out.mkdir(parents=True,exist_ok=False)
        for name,headers,data in [
            ('shift','shift p0 gate0 aux z',rows),
            ('switch','window position ids_changed served_changed fixed actual',changes)
        ]:
            with (out/(name+'.csv')).open('x',newline='') as f:
                writer=csv.writer(f,lineterminator="\n")
                writer.writerow(headers.split())
                writer.writerows(data)
    print("Step 10 to 11, balance run, training batch")
    print("Changed ID rows",sum(r[2] for r in changes))
    print("Changed served sets",sum(r[3] for r in changes))
    print(f"Fixed decisions   {fixed-before:+.5e}")
    print(f"New decisions     {after-fixed:+.5e}")
    print(f"Total LM change   {after-before:+.5e}")


def run_c032(folder):
    """Complete the factorial separately from the three archived arms."""
    import step_06_compare as reader
    from c032_router import compare, effects

    arms = dict(reader.RUNS, zonly=(0., .01))
    report, _ = compare(7, reader, arms, folder)
    contrasts = effects(report, [('z_at_zero', 'zonly', 'task'), ('z_at_balance', 'both', 'balance'),
                                 ('balance_at_zero', 'balance', 'task'),
                                 ('balance_at_z', 'both', 'zonly')])
    contrasts['interaction'] = {k: contrasts['z_at_balance'][k]-contrasts['z_at_zero'][k]
                                for k in ('lm', 'dropped')}
    return report



if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path)
    run(parser.parse_args().output)
