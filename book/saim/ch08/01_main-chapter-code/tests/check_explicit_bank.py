"""Chapter 8, Python 3.12+. Replay the 128 saved predictions with a packed bank.

Reuse the Chapter 6 checkpoint reader and dense decoder around the final FFN.
Construct all four routed down matrices independently. Evaluate the selected
rows in expert order, scatter the vectors by request ID and compare every
recorded choice, gate and loss. No PyTorch, plotting or pytest dependencies.
"""
import csv
import json
from math import exp, fsum, log, sumprod
from pathlib import Path
import string
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"tools"))
from audit_frozen import before_last, ffn, head, weights
from window_overlap import make_split, spans
sys.path.pop(0)


def project(weights, x):
    return [sumprod(row,x) for row in weights]


def copied(w, start, width, factor):
    channels = range(start,start+width)
    a = [list(w[17][h]) for h in channels]
    b = [list(w[18][h]) for h in channels]
    c = [[factor*row[h] for h in channels] for row in w[19]]
    return a,b,c


def expert(mats, x):
    gate,up,down = mats
    hidden = [a/(1+exp(-a))*b for a,b in zip(project(gate,x),project(up,x),strict=True)]
    return project(down,hidden)


def packed(bank, pairs, features, gates):
    # Each request is identified by 2 * position + slot, within this window.
    owner = [e for pair in pairs for e in pair]
    queues = [[r for r,v in enumerate(owner) if v == e] for e in range(len(bank))]
    output = [[0.]*len(row) for row in features]
    assert sum(map(len,queues))==32 and max(map(len,queues))<=16
    for weights, queue in zip(bank,queues,strict=True):
        buffer = [features[r//2] for r in queue]
        buffer.extend([[0.]*32 for _ in range(16-len(queue))])
        answers = [expert(weights,row) for row in buffer]
        assert all(not any(row) for row in answers[len(queue):])
        for slot, r in enumerate(queue):
            t,j = divmod(r,2)
            for k,v in enumerate(answers[slot]):
                output[t][k] += gates[t][j]*v
    return output


def max_difference(x,y):
    return max(abs(a-b) for a,b in zip(x,y,strict=True))


def replay():
    alpha = " .\n"+string.ascii_lowercase
    valid = spans(make_split(17)[1],17)
    weights_dense = weights()
    shared = copied(weights_dense,0,32,1.)
    normal = [copied(weights_dense,i,16,2.) for i in (32,32,48,48)]
    swapped = [copied(weights_dense,i,16,2.) for i in (48,48,32,32)]
    router = [[sign*float(col == i//2) for col in range(32)]
              for i,sign in enumerate([1.,-1.,1.,-1.])]
    cases = ("baseline","equal","both","shared","routed","neither","swapped")
    loss_errors = dict.fromkeys(cases,0.)
    with (ROOT/"reference/ch08/decoder.csv").open(newline="") as file:
        reference = list(csv.DictReader(file))
    assert len(reference)==128
    worst,gate_error,mirror = 0.,0.,0.
    counts = [[0]*4 for _ in range(3)]
    for window in range(8):
        seq = list(map(alpha.index,valid[window*11]))
        state, features = before_last(seq,weights_dense)
        logits = [project(router,x) for x in features]
        pairs, gates = [],[]
        for row in logits:
            pair = sorted(range(4),key=row.__getitem__,reverse=True)[:2]
            assert (pair[0]<2)!=(pair[1]<2)
            pairs.append(pair)
            affinities = [1/(1+exp(-row[e])) for e in pair]
            gates.append([a/fsum(affinities) for a in affinities])
        normal_out = packed(normal,pairs,features,gates)
        swapped_out = packed(swapped,pairs,features,gates)
        equal_out = packed(normal,pairs,features,[[.5,.5]]*16)
        for t,x in enumerate(features):
            ref = reference[16*window+t]
            assert (int(ref["window"]),int(ref["position"]))==(window,t)
            token = seq[t]
            group = 0 if token == 0 else 1 if token in (3,7,11,17,23) else 2
            assert group == int(ref["category"])
            for index,name in enumerate(("first","second")):
                e = pairs[t][index]
                assert e == int(ref[name])
                counts[group][e]+=1
            gate_error = max(gate_error,abs(float(ref["gate"])-gates[t][0]))
            s = expert(shared,x)
            dense = ffn(x,*weights_dense[17:20])
            equal = [a+b for a,b in zip(s,equal_out[t])]
            both = [a+b for a,b in zip(s,normal_out[t])]
            other = [a+b for a,b in zip(s,swapped_out[t])]
            worst = max(worst,max_difference(dense,equal))
            # Swapping the two function families reflects the error about dense.
            mid = [(a+b)/2 for a,b in zip(both,other)]
            mirror = max(mirror,max_difference(mid,dense))
            outputs = [dense,equal,both,s,normal_out[t],[0.]*32,other]
            for key,f in zip(cases,outputs,strict=True):
                v = head(state[t],f,weights_dense)
                nll = log(fsum(exp(a-v[seq[t+1]]) for a in v))
                loss_errors[key] = max(loss_errors[key],abs(nll-float(ref[key])))
    assert sum(map(sum,counts))==256
    assert max(gate_error,worst,mirror,*loss_errors.values()) < 1e-10
    return dict(implementation="standard library, explicit grouped expert projections",
                targets=len(reference), requests=256, counts=counts,
                largest_gate_error=gate_error, largest_reconstruction_error=worst,
                largest_midpoint_error=mirror, largest_loss_errors=loss_errors)


if __name__=="__main__":
    print(json.dumps(replay(),indent=2))
