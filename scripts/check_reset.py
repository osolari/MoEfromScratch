"""Locate a queue effect in Chapter 9 by zero-based window and position."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"book/saim/ch09/01_main-chapter-code"))
from experiments import weights, prepare, split_panel, walk, evaluate


def audit():
    w = weights()
    panels = [split_panel(p,w) for p in prepare(w)]
    _,(router,bias) = walk(w,panels,"bias",0.,.01)
    traces = [evaluate(router,b,panels[1],w,0.)[-1] for b in (bias,[0.]*4)]
    def describe(t,i):
        j,k,a,b = t[i]
        previous = [sum(e in row[:2] for row in t[i-i%16:i]) for e in range(4)]
        assert (previous[j]<8,previous[k]<8)==(a,b)
        return dict(ids=[j,k],admitted=sorted(e for e,ok in ((j,a),(k,b)) if ok),prior=previous)
    events = []
    counts = [[0,0],[0,0]]
    for i in range(128):
        x,y = (describe(t,i) for t in traces)
        p = sorted(x["ids"])!=sorted(y["ids"])
        q = x["admitted"]!=y["admitted"]
        counts[int(p)][int(q)] += 1
        if not p and q:
            events.append(dict(window=i//16,position=i%16,saved=x,reset=y))
    assert sum(counts[1])==22 and counts[0][1]+counts[1][1]==33
    positions = [[i for i,row in enumerate(t[:12]) if 1 in row[:2]] for t in traces]
    assert list(map(len,positions))==[6,8]
    return dict(earlier_for_one=positions,rows="selected set unchanged, changed",columns="admitted set unchanged, changed",
                contingency=counts,unchanged_pair_events=events)


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))
