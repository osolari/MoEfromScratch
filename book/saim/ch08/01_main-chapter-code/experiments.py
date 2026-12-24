"""Chapter 8 controls. Python 3.12+, standard library only.

Read the saved checkpoint without importing the PyTorch implementation.
The three groups of hidden channels have disjoint gate/up rows and
down columns. Compare their output with the unsplit FFN on every row.
"""
import argparse
import csv
from math import exp, fsum, log
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"tools"))
from audit_frozen import weights, ffn, head, before_last, validation
from audit_training import sigmoid, selected_weights
sys.path.pop(0)

FIELDS = "window position category first second gate baseline equal both shared routed neither swapped".split()
ALPHABET = " .\nabcdefghijklmnopqrstuvwxyz"


def category(token):
    c = ALPHABET[token]
    return 0 if c == " " else 1 if c in "aeiou" else 2


def part(x, w, start, stop):
    return ffn(x, w[17][start:stop], w[18][start:stop],
               [row[start:stop] for row in w[19]])


def mix(s, a, b, g):
    return [v + 2*(g*i+(1-g)*j) for v,i,j in zip(s,a,b,strict=True)]


def distance(x, y):
    return max(abs(a-b) for a,b in zip(x,y,strict=True))


def loss(logits, target):
    top = max(logits)
    return top-logits[target]+log(fsum(exp(v-top) for v in logits))


def split_study():
    w = weights()
    valid = list(validation())
    assert len(valid)==643
    data, sweep, max_error = [], [], 0.
    for window in range(8):
        seq = valid[window*11]
        state, features = before_last(seq, w)
        for position, (u,x,target) in enumerate(zip(state,features,seq[1:],strict=True)):
            shared = part(x,w,0,32)
            a, b = part(x,w,32,48), part(x,w,48,64)
            dense = ffn(x,*w[17:20])
            logits = (x[0],-x[0],x[1],-x[1])
            scores = [sigmoid(v) for v in logits]
            i,j = sorted(range(4),key=lambda e:-scores[e])[:2]
            assert i//2 != j//2
            gate, _ = selected_weights(logits, scores, (i,j), require_mass=True)
            g = gate if i < 2 else 1-gate
            zero = [0.]*len(x)
            equal, both = mix(shared,a,b,.5), mix(shared,a,b,g)
            swapped = mix(shared,a,b,1-g)
            routed = mix(zero,a,b,g)
            baseline = head(u,dense,w)
            predictions = [head(u,f,w) for f in (equal,both,shared,routed,zero,swapped)]
            max_error = max(max_error,distance(dense,equal),
                            distance(baseline,predictions[0]))
            losses = [loss(v,target) for v in [baseline]+predictions]
            data.append([window,position,category(seq[position]),i,j,gate,*losses])
            sweep.append((u,shared,a,b,g,target))
    assert len(data)==128 and max_error < 1e-12
    curve = []
    for index in range(-8,9):
        t = index/8
        samples = []
        for u,s,a,b,g,y in sweep:
            logits = head(u,mix(s,a,b,.5+t*(g-.5)),w)
            samples.append(loss(logits,y))
        curve.append([t,fsum(samples)/128])
    for i,k in [(0,-1),(8,7),(16,8)]:
        assert abs(curve[i][1]-fsum(row[k] for row in data)/128) < 1e-14
    return data,curve,max_error


def usage(pairs, groups):
    counts = [[0]*4 for _ in range(3)]
    for (i,j),c in zip(pairs,groups,strict=True):
        counts[c][i] += 1
        counts[c][j] += 1
    totals = list(map(sum, zip(*counts)))
    denom = sum(totals)
    deviation = sum(abs(m*denom-sum(row)*total)
                    for row in counts for m,total in zip(row,totals))
    return counts, deviation/(2*denom*denom)


def permutations(rows, seed=23, repeats=999):
    rng = Random(seed)
    pairs = [(r[3],r[4]) for r in rows]
    groups = [r[2] for r in rows]
    counts, observed = usage(pairs,groups)
    result = [[0,observed]]
    for rep in range(1,repeats+1):
        shuffled = []
        for i in range(0,len(groups),16):
            labels = groups[i:i+16]
            rng.shuffle(labels)
            shuffled.extend(labels)
        result.append([rep,usage(pairs,shuffled)[1]])
    return counts, result


def save(path, fields, rows):
    with path.open("x", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(fields)
        out.writerows(rows)


def run(folder=None):
    rows,curve,error = split_study()
    counts,control = permutations(rows)
    if folder is not None:
        folder.mkdir(parents=True,exist_ok=False)
        save(folder/"decoder.csv", FIELDS, rows)
        save(folder/"sweep.csv", ["t","nll"], curve)
        save(folder/"shuffle.csv", ["index","tv"], control)
    print("Reconstruction max error",format(error,".2e"))
    for i,name in enumerate(FIELDS[6:],6):
        print(f"{name:9} {fsum(r[i] for r in rows)/len(rows):.7e}")
    print("Requests", counts)
    values = sorted(r[1] for r in control[1:])
    observed = control[0][1]
    print(f"TV {observed:.6e}  shuffled median {values[499]:.6e}")
    print("At least observed",sum(v>=observed for v in values),"of",len(values))


def run_c032(folder):
    """Check the published panel before expanding to all held-out windows."""
    from c032_families import study
    return study(folder, split_study, ALPHABET)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--output",type=Path)
    run(cli.parse_args().output)
