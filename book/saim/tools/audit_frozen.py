"""Independent arithmetic audit of the one frozen Chapter 2 checkpoint.

Python >=3.12, standard library only. No pickle execution, fitting, library
tensor kernels or model imports. The storage map is specific to this file.
The reader model and its autograd tests remain in PyTorch.
"""
import argparse
import csv
import hashlib
import itertools
import json
from math import exp, fsum, log, sqrt, sumprod
from pathlib import Path
import random
import string
import struct
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference" / "ch02"
SHA = "c493a26bc6ab9794d7c74759694330c6584474f8afe1e2c53069779040be10e0"


def weights():
    path = REF / "weights.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Audit requires the original Chapter 2 weights.")
    # Each block stores two normalization pairs, QKV, attention output
    # and the gate, up and down matrices, in module registration order.
    block = [1, 1, 96, 32, 1, 1, 64, 64, 32]
    rows = [29, 16] + 2 * block + [1, 1, 29]
    arrays = []
    with ZipFile(path) as archive:
        assert archive.read("weights/byteorder") == b"little"
        for i, m in enumerate(rows):
            data = archive.read(f"weights/data/{i}")
            k = 64 if i in (10, 19) else 32
            flat = struct.unpack(f"<{m*k}f", data)
            arrays.append(flat if m == 1 else list(itertools.batched(flat, k)))
    return arrays


def validation():
    names = ("ada", "ben", "cal", "dia", "eli", "flo", "gus", "han")
    corpus = [f"{a} {b} a {c} {d}.\n" for a,b,c,d in itertools.product(
        names, ("sees","finds","holds","likes"), ("red","blue","gold","gray"),
        ("fox","cat","dog","bird"))]
    random.Random(17).shuffle(corpus)
    alphabet = " .\n" + string.ascii_lowercase
    for doc in corpus[400:]:
        ids = list(map(alphabet.index, doc))
        for start in range(len(ids)-16):
            yield ids[start:start+17]


def add(x, y):
    return [a+b for a,b in zip(x,y,strict=True)]


def linear(w, x):
    return [sumprod(row, x) for row in w]


def norm(x, a, b):
    mean = fsum(x)/len(x)
    scale = sqrt(fsum((v-mean)**2 for v in x)/len(x) + 1e-5)
    return [(v-mean)*g/scale + h for v,g,h in zip(x,a,b,strict=True)]


def ffn(x, gate, up, down):
    a, b = linear(gate,x), linear(up,x)
    return linear(down, [v*w/(1+exp(-v)) for v,w in zip(a,b)])


def attention(rows, a, b, qkv, out):
    vectors = [linear(qkv, norm(x,a,b)) for x in rows]
    result = []
    for t, q in enumerate(vectors):
        past = vectors[:t+1]
        joined = []
        for i in range(0,32,8):
            scores = [sumprod(q[i:i+8], v[32+i:40+i])/sqrt(8) for v in past]
            top = max(scores)
            probs = [exp(v-top) for v in scores]
            denom = fsum(probs)
            for k in range(64+i,72+i):
                joined.append(sumprod(probs,[v[k] for v in past])/denom)
        result.append(add(rows[t],linear(out,joined)))
    return result


def before_last(row, w):
    x = [add(w[0][v],w[1][i]) for i,v in enumerate(row[:-1])]
    u = attention(x,*w[2:6])
    x = [add(v,ffn(norm(v,*w[6:8]),*w[8:11])) for v in u]
    u = attention(x,*w[11:15])
    z = [norm(v,*w[15:17]) for v in u]
    return u, z


def head(row, branch, w):
    return linear(w[22],norm(add(row,branch),*w[20:22]))


def routes(z):
    # Rank logits directly, evaluate sigmoid ratios at ordinary magnitudes.
    logits = [z[0],-z[0],z[1],-z[1]]
    i,j = sorted(range(4),key=lambda e: -logits[e])[:2]
    a,b = (1/(1+exp(-logits[e])) for e in (i,j))
    return ((i,a/(a+b)),(j,b/(a+b)))


def packed_oracle(u,z,chosen,w,c):
    # Sort request records, truncate per expert and return by original token.
    records = [(e,t,j,p) for t,pair in enumerate(chosen)
               for j,(e,p) in enumerate(pair)]
    slots = [[None]*c for _ in range(4)]
    for e, group in itertools.groupby(sorted(records),key=lambda r:r[0]):
        for rank,(_,t,j,p) in enumerate(itertools.islice(group,c)):
            slots[e][rank] = (t,p,ffn(z[t],*w[17:20]))
    branch = [[0.]*32 for _ in u]
    for expert in slots:
        for cell in expert:
            if cell is not None:
                t,p,v = cell
                branch[t] = add(branch[t],[p*a for a in v])
    return [head(x,v,w) for x,v in zip(u,branch)]


def run():
    w = weights()
    windows = list(validation())
    assert len(windows)==643
    measurements = {c:[] for c in range(17)}
    for window in windows:
        u,z = before_last(window,w)
        choices = list(map(routes,z))
        dense = [ffn(x,*w[17:20]) for x in z]
        base = [head(v,f,w) for v,f in zip(u,dense)]
        for c,rows in measurements.items():
            counts = [0]*4
            second = packed_oracle(u,z,choices,w,c) if c in (4,8,16) else None
            for t,(x,f,y) in enumerate(zip(u,dense,window[1:])):
                lost = []
                if c:
                    for e,p in choices[t]:
                        if counts[e]>=c:
                            lost.append(p)
                        counts[e]+=1
                mass = fsum(lost)
                logits = head(x,[(1-mass)*a for a in f],w) if lost else base[t]
                m = max(logits)
                nll = m-logits[y]+log(fsum(exp(v-m) for v in logits))
                error = None if second is None else max(
                    abs(v-h) for v,h in zip(logits,second[t],strict=True))
                if second is not None:
                    assert error<=1e-10
                rows.append((len(lost),mass,nll,error))
    result = []
    for c,rows in measurements.items():
        n=len(rows)
        assert n==10288
        failures,masses,losses,errors=zip(*rows)
        line = dict(case=c or "dense",targets=n,dropped=sum(failures),
                    partial=failures.count(1),empty=failures.count(2),
                    lost=fsum(masses)/n,nll=fsum(losses)/n,
                    packed_max_error=max(errors) if errors[0] is not None else "")
        result.append(line)
    expected=json.loads((REF/"metrics.json").read_text())["history"][-1]["valid_nll"]
    assert abs(result[0]["nll"]-expected)<1e-7
    assert result[16]["nll"]==result[0]["nll"]
    for low,high in zip(result[1:],result[2:]):
        assert all(low[k]>=high[k] for k in ("dropped","empty","lost"))
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv",type=Path)
    args=parser.parse_args()
    result=run()
    if args.csv:
        with args.csv.open("x",newline="") as file:
            writer=csv.DictWriter(file,result[0].keys(),lineterminator="\n")
            writer.writeheader()
            writer.writerows(result)
    print("case  dropped  partial  empty  lost_mass   nll")
    for i in (0,4,8,16):
        r=result[i]
        print(r["case"],r["dropped"],r["partial"],r["empty"],
              f'{r["lost"]:.4e}',f'{r["nll"]:.7e}')
        if i:
            print("Max logit difference", f'{r["packed_max_error"]:.2e}')
