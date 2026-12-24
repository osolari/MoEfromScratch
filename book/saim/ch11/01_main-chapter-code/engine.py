"""Scalar control. Reuse Chapter 10 and vary the number of routed and shared paths."""
from dataclasses import dataclass
from math import fsum, isfinite, sqrt, sumprod
from pathlib import Path
from random import Random
import sys
from step_01_plan import D, E, H, T, C, ALPHA, GAMMA, LR

BASE = Path(__file__).resolve().parents[2]/"ch10/01_main-chapter-code"
sys.path.insert(0,str(BASE))
try:
    from reference_model import Design, Pass, sig, softmax, shapes, step, selected_weights
finally:
    del sys.path[0]


@dataclass(frozen=True)
class Rates:
    """One pair of settings shared by both engines and the study manifest."""
    alpha: float = ALPHA
    gamma: float = GAMMA

    def __post_init__(self):
        for rate in (self.alpha, self.gamma):
            if type(rate) not in (float, int) or not isfinite(rate) or rate < 0:
                raise ValueError("Expected finite nonnegative study rates")

    def effective(self, arm):
        return Rates(self.alpha if arm.mode in ("aux", "both") else 0.,
                     self.gamma if arm.mode in ("bias", "both") else 0.)


def config(a,cap=C,rates=Rates()):
    active = rates.effective(a)
    return Design(mode=a.mode if a.k else "dense",d=D,heads=2,context=T,layers=2,
                  prefix=1 if a.k else 2,hidden=H,experts=E,shared=int(a.s>0),
                  s=a.s,r=a.r,cap=cap,alpha=active.alpha,gamma=active.gamma)


def initial(a,seed):
    weights = {}
    for name,shape in shapes(config(a)).items():
        if len(shape)==1:
            weights[name] = [[float(name.endswith("weight"))]*shape[0]]
        else:
            n,d = shape
            rng = Random(f"{seed}/{name}/{n}/{d}")
            weights[name] = [[(2*rng.random()-1)/sqrt(d) for _ in range(d)]
                             for _ in range(n)]
    return weights,{1:[0.]*E} if a.k else {}


class Trial(Pass):
    def __init__(self,a,w,b,cap=C,rates=Rates()):
        super().__init__(config(a,cap,rates),w,b)
        self.k = a.k

    def mixture(self,l,name,x,t):
        n,k = len(x),self.k
        q,proj = self.linear(name+".router",x)
        probs = [softmax(row) for row in q]
        scores = [[sig(v) for v in row] for row in q]
        ids,gates,served = [],[],[]
        counts = [0]*E
        for i,s in enumerate(scores):
            if i%t==0:
                used = [0]*E
            row = sorted(range(E),key=lambda j:-(s[j]+self.b[l][j]))[:k]
            ids.append(row)
            gates.append(selected_weights(q[i],s,row))
            served.append([])
            for e in row:
                counts[e] += 1
                if used[e]<self.cfg.cap:
                    served[-1].append(e)
                    used[e] += 1
        f = [c/(n*k) for c in counts]
        self.aux.append(E*fsum(sumprod(f,p) for p in probs)/n)
        self.metrics[l] = dict(ids=ids,gates=gates,served=served,counts=counts)
        if self.cfg.shared:
            y,shared_back = self.expert(name+".shared.experts.0",x)
        else:
            y = [[0.]*D for _ in x]
        bank = []
        for e in range(E):
            active = [i for i,r in enumerate(served) if e in r]
            if not active:
                continue
            z,pull = self.expert(f"{name}.bank.{e}",[x[i] for i in active])
            bank.append((e,active,z,pull))
            for i,zrow in zip(active,z):
                y[i] = [u+gates[i][e]*v for u,v in zip(y[i],zrow)]

        def backward(g):
            dx = shared_back(g) if self.cfg.shared else [[0.]*D for _ in x]
            dg = [[0.]*E for _ in x]
            for e,active,z,pull in bank:
                parts = pull([[gates[i][e]*u for u in g[i]] for i in active])
                for i,v,r in zip(active,z,parts):
                    dg[i][e] = sumprod(v,g[i])
                    dx[i] = [a+b for a,b in zip(dx[i],r)]
            dq = []
            for i,p in enumerate(probs):
                u = sumprod(f,p)
                row = [self.scale*E*v*(f[e]-u)/n for e,v in enumerate(p)]
                avg = fsum(gates[i][e]*dg[i][e] for e in ids[i])
                for e in ids[i]:
                    row[e] += gates[i][e]*(dg[i][e]-avg)*(1-scores[i][e])
                dq.append(row)
            return [[a+b for a,b in zip(r,s)] for r,s in zip(dx,proj(dq))]
        return y,backward


class Scalar:
    def __init__(self,arm,seed,rates=Rates()):
        self.a = arm
        self.rates = rates
        self.pending = None
        self.w,self.b = initial(arm,seed)

    def forward(self,x,y,train=False,cap=C):
        self.pending = None
        p = Trial(self.a,self.w,self.b,cap,self.rates).run(x,y,train)
        if train:
            self.pending = p
        return p

    def update(self,p):
        if p is None or p is not self.pending:
            raise RuntimeError("Expected the latest unused training result")
        self.pending = None
        self.w,self.b = step(p,lr=LR)

    def state(self):
        return self.w,self.b
