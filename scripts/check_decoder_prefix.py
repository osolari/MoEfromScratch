"""Replay Chapter 10 one character at a time in Python 3.12+.

Independent scalar forward calculation. The caller supplies a saved parameter
state for one example, then feeds one token at a time. Earlier keys and values
are available, future token IDs are absent. Each window owns fresh queues.
All windows here fit the learned context, so there is no cache eviction.
"""
from dataclasses import replace
from math import exp, fsum, log, sqrt, sumprod
from pathlib import Path
import csv
import json
import sys

ROOT = Path(__file__).resolve().parents[1]/"book/saim"
sys.path.insert(0,str(ROOT/"ch10/01_main-chapter-code"))
from reference_model import Design, Pass, batch, initial, step


def plus(a,b):
    return [x+y for x,y in zip(a,b,strict=True)]


class Window:
    def __init__(self,c,w,b):
        self.c,self.w,self.b = c,w,b
        self.t = 0
        self.kv = [[] for _ in range(c.layers)]
        self.count = [[0]*c.experts for _ in range(c.layers)]
        self.routes = {}

    def affine(self,key,x):
        return [sumprod(a,x) for a in self.w[key+".weight"]]

    def ln(self,key,x):
        avg = fsum(x)/len(x)
        sd = sqrt(fsum((v-avg)**2 for v in x)/len(x)+1e-5)
        return [(v-avg)/sd*a+b for v,a,b in
                zip(x,self.w[key+".weight"][0],self.w[key+".bias"][0],strict=True)]

    def attention(self,j,key,x):
        d = len(x)
        size = d//self.c.heads
        parts = self.affine(key+"qkv",x)
        query = parts[:d]
        self.kv[j].append((parts[d:2*d],parts[2*d:]))
        out = []
        for start in range(0,d,size):
            head = slice(start,start+size)
            a = [sumprod(query[head],k[head])/sqrt(size) for k,_ in self.kv[j]]
            weight = [exp(s-max(a)) for s in a]
            z = fsum(weight)
            for i in range(start,start+size):
                out.append(fsum(p*v[i] for p,(_,v) in zip(weight,self.kv[j]))/z)
        return self.affine(key+"out",out)

    def ffn(self,key,x):
        gate = self.affine(key+"gate",x)
        up = self.affine(key+"up",x)
        y = [u*g/(1+exp(-g)) for g,u in zip(gate,up,strict=True)]
        return self.affine(key+"down",y)

    def branch(self,j,key,x):
        if j<self.c.prefix:
            return self.ffn(key,x)
        q = self.affine(key+"router",x)
        scores = [1/(1+exp(-v)) for v in q]
        ids = sorted(range(len(q)),key=lambda i:(-scores[i]-self.b[j][i],i))[:2]
        den = fsum(scores[i] for i in ids)
        y = [0.]*len(x)
        for m in range(self.c.shared):
            y = plus(y,self.ffn(key+f"shared.experts.{m}.",x))
        served = []
        for e in ids:
            self.count[j][e] += 1
            if self.count[j][e]<=self.c.cap:
                served.append(e)
                row = self.ffn(key+f"bank.{e}.",x)
                y = plus(y,[v*scores[e]/den for v in row])
        self.routes[j] = (ids,sorted(served))
        return y

    def read(self,token):
        assert self.t < self.c.context
        x = plus(self.w["embed.token.weight"][token],self.w["embed.position.weight"][self.t])
        self.t += 1
        for j in range(self.c.layers):
            key = f"blocks.{j}."
            u = plus(x,self.attention(j,key+"attn.",self.ln(key+"norm1",x)))
            x = plus(u,self.branch(j,key+"ffn.",self.ln(key+"norm2",u)))
        return self.affine("head",self.ln("norm",x))


def verify(record):
    x,y = batch()
    losses,errors,served = [],[],[]
    for window,labels in zip(x,y,strict=True):
        local = Window(record.cfg,record.w,record.b)
        for token,label in zip(window,labels,strict=True):
            n = len(losses)
            result = local.read(token)
            for k,(ids,used) in local.routes.items():
                assert (ids,used)==(record.metrics[k]["ids"][n],record.metrics[k]["served"][n])
                served.append(len(used))
            anchor = max(result)
            losses.append(anchor+log(fsum(exp(u-anchor) for u in result))-result[label])
            errors.extend(abs(u-v) for u,v in zip(result,record.logits[n],strict=True))
    lm = fsum(losses)/len(losses)
    assert max(errors)<1e-11 and abs(lm-record.lm)<1e-11
    return dict(logits=len(errors),max_error=max(errors),lm=lm,
                paths=[served.count(s) for s in range(3)])


def audit():
    cfg = Design()
    x,y = batch()
    runs = {}
    for c in (replace(cfg,mode="dense",prefix=2),replace(cfg,mode="aux"),cfg):
        w,b = initial(c)
        for i in range(3):
            record = Pass(c,w,b).run(x,y,i<2)
            runs[f"{c.mode}_{i}"] = verify(record)
            if i<2:
                w,b = step(record)
    assert runs["bias_2"]["paths"]==[2,4,10]
    assert record.metrics[1]["ids"][5:7]==[[0,1],[0,2]]
    assert record.metrics[1]["served"][5:7]==[[],[2]]
    with (ROOT/"reference/ch10/work.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    anchor = None
    for row in rows:
        cap = int(row["capacity"])
        model = Pass(replace(cfg,cap=cap),w,b).run(x,y)
        item = verify(model)
        assert abs(item["lm"]-float(row["lm"]))<1e-11
        if cap>=7:
            if anchor is None:
                anchor = model.logits
            assert anchor==model.logits
        runs[f"quota_{cap}"] = item
    return dict(comparisons=sum(v["logits"] for v in runs.values()),
                largest=max(v["max_error"] for v in runs.values()),records=runs)


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))
