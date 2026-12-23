"""Pair validation losses by requested and admitted set at a fixed final matrix.

Run from the checkpoint root with Python 3.12+.
Each contribution divides a signed group sum by all 128 positions.
"""
from collections import defaultdict
import json
from math import fsum,log
from check_feedback import evaluate,make_split,panel,probabilities,reference


def paired():
    w = reference.weights()
    panels = [reference.split_panel(p,w) for p in reference.prepare(w)]
    _,(router,bias) = reference.walk(w,panels,"bias",0.,.01)
    def forward(b):
        valid = panel(w,make_split(17)[1])
        stats,_,trace,_,outputs = evaluate(w,valid,router,b,0.)
        direct,_,other = reference.evaluate(router,b,panels[1],w,0.)
        assert trace==other
        values = []
        for (i,j,a,c),out,row in zip(trace,outputs,valid,strict=True):
            active = sorted(e for e,k in [(i,a),(j,c)] if k)
            loss = -log(probabilities(out)[row[2]])
            values.append(dict(ids=sorted((i,j)),served=active,loss=loss))
        assert abs(fsum(v['loss'] for v in values)/128-direct['lm'])<1e-13
        assert abs(direct['lm']-stats['lm'])<1e-13
        return values,stats['lm']

    saved,l0 = forward(bias)
    reset,l1 = forward([0.]*4)
    groups = defaultdict(list)
    for i,(s,r) in enumerate(zip(saved,reset,strict=True)):
        key = ('changed' if s['ids']!=r['ids'] else 'same',
               'changed' if s['served']!=r['served'] else 'same')
        groups[key].append(dict(window=i//16,position=i%16,saved=s,reset=r,
                                difference=s['loss']-r['loss']))
    assert max(abs(row['difference']) for row in groups['same','same'])<1e-13
    assert [len(groups[a,b]) for a in ('same','changed') for b in ('same','changed')]==[93,13,2,20]
    groups = {','.join(k):dict(n=len(rows),
                  contribution=fsum(row['difference'] for row in rows)/128,rows=rows)
              for k,rows in groups.items()}
    assert abs(fsum(g['contribution'] for g in groups.values())-(l0-l1))<1e-13
    return dict(key="requested set,admitted set",sign="saved minus reset",
                total_difference=l0-l1,groups=groups)


if __name__=="__main__":
    print(json.dumps(paired(),indent=2))
