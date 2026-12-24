"""A separate CPU calculation for Chapter 10. Python 3.12+, standard library.

All trainable tensors use rows of Python floats. A one-dimensional parameter
has one row. Each forward operation returns its value and a function mapping
the derivative of that output to the derivative of its input. No PyTorch
objects or saved model weights are used. The two fault switches are negative
controls for the prefix test only.
"""
from dataclasses import dataclass
from math import exp, fsum, isfinite, log, log1p, sqrt, sumprod
from sys import float_info
from random import Random
import string

ABC = " .\n" + string.ascii_lowercase
TEXT = ("ada sees ", "ben sees ")


@dataclass(frozen=True)
class Design:
    mode: str = "bias"
    d: int = 128
    heads: int = 4
    context: int = 64
    layers: int = 2
    prefix: int = 1
    hidden: int = 512
    experts: int = 4
    shared: int = 1
    s: int = 256
    r: int = 128
    cap: int = 4
    alpha: float = .1
    gamma: float = .01

    def __post_init__(self):
        for value in (self.alpha, self.gamma):
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError("Expected finite nonnegative gains")
        if (self.mode not in ("dense","aux","bias","none","both") or
            self.heads<=0 or self.d%self.heads or self.d<=0 or
            self.experts<2 or self.cap<1 or not 0<=self.prefix<=self.layers or
            (self.mode=="dense")!=(self.layers==self.prefix)):
            raise ValueError("Invalid reference design")


def encode(text):
    return [ABC.index(s) for s in text]


def batch():
    return ([encode(t[:-1]) for t in TEXT],[encode(t[1:]) for t in TEXT])


def shapes(cfg):
    d = cfg.d
    sizes = {"embed.token.weight":(len(ABC),d),
             "embed.position.weight":(cfg.context,d),
             "head.weight":(len(ABC),d)}
    def norm(name):
        for suffix in (".weight",".bias"):
            sizes[name+suffix] = (d,)
    def expert(name,h):
        sizes[name+".gate.weight"] = sizes[name+".up.weight"] = (h,d)
        sizes[name+".down.weight"] = (d,h)
    norm("norm")
    for l in range(cfg.layers):
        base = f"blocks.{l}."
        for k in ("norm1","norm2"):
            norm(base+k)
        sizes[base+"attn.qkv.weight"] = (3*d,d)
        sizes[base+"attn.out.weight"] = (d,d)
        if l<cfg.prefix:
            expert(base+"ffn",cfg.hidden)
        else:
            for j in range(cfg.shared):
                expert(base+f"ffn.shared.experts.{j}",cfg.s)
            for e in range(cfg.experts):
                expert(base+f"ffn.bank.{e}",cfg.r)
            sizes[base+"ffn.router.weight"] = (cfg.experts,d)
    return sizes


def initial(cfg,seed=17):
    rng = Random(seed)
    w = {}
    for name,shape in sorted(shapes(cfg).items()):
        if len(shape)==1:
            w[name] = [[float(name.endswith("weight"))]*shape[0]]
        else:
            rows,cols = shape
            factor = sqrt(cols)
            w[name] = [[(2*rng.random()-1)/factor for _ in range(cols)]
                       for _ in range(rows)]
    b = {i:[0.]*cfg.experts for i in range(cfg.prefix,cfg.layers)}
    return w,b


def add(*terms):
    return [[sum(col) for col in zip(*rows,strict=True)]
            for rows in zip(*terms,strict=True)]


def softmax(values):
    a = max(values)
    v = [exp(x-a) for x in values]
    s = fsum(v)
    return [x/s for x in v]


def sig(v):
    # Match the double-precision sigmoid used for ranking, even
    # when exp(-v) would overflow. The original logit is kept.
    if v < -log(float_info.max):
        return 0.
    return 1/(1+exp(-v))


def selected_weights(logits, scores, ids):
    """Normalize unbiased affinities after the discrete choice."""
    mass = fsum(scores[e] for e in ids)
    if not isfinite(mass) or mass <= 0:
        raise ValueError("Need positive finite selected mass")
    if any(scores[e] < sqrt(float_info.min) for e in ids):
        # log(sigmoid(z)) = min(z,0) - log(1 + exp(-abs(z))).
        values = [min(logits[e], 0.) - log1p(exp(-abs(logits[e]))) for e in ids]
        return dict(zip(ids, softmax(values), strict=True))
    return {e: scores[e]/mass for e in ids}


class Pass:
    def __init__(self,cfg,w,b,fault=None):
        self.cfg,self.w,self.b,self.fault = cfg,w,b,fault
        self.grad,self.metrics,self.aux = {},{},[]
        self.use_aux = cfg.mode in ("aux", "both")
        self.scale = cfg.alpha/(cfg.layers-cfg.prefix) if self.use_aux else 0.

    def linear(self,name,x):
        key = name+".weight"
        mat = self.w[key]
        y = [[sumprod(u,v) for v in mat] for u in x]
        def pull(g):
            cols = list(zip(*x))
            self.grad[key] = [[sumprod(a,c) for c in cols] for a in zip(*g)]
            transposed = list(zip(*mat))
            return [[sumprod(a,c) for c in transposed] for a in g]
        return y,pull

    def norm(self,name,x):
        weight,bias = self.w[name+".weight"][0],self.w[name+".bias"][0]
        d = self.cfg.d
        unit,inv = [],[]
        for row in x:
            mu = fsum(row)/d
            center = [v-mu for v in row]
            k = 1/sqrt(sumprod(center,center)/d+1e-5)
            unit.append([v*k for v in center])
            inv.append(k)
        y = [[a*v+b for a,v,b in zip(weight,u,bias)] for u in unit]
        def pull(g):
            self.grad[name+".bias"] = [[fsum(col) for col in zip(*g)]]
            self.grad[name+".weight"] = [[sumprod(c,v) for c,v in zip(zip(*g),zip(*unit))]]
            out = []
            for row,u,k in zip(g,unit,inv):
                v = [a*r for a,r in zip(weight,row)]
                p,q = fsum(v)/d,sumprod(v,u)/d
                out.append([k*(t-p-z*q) for t,z in zip(v,u)])
            return out
        return y,pull

    def expert(self,name,x):
        a,ga = self.linear(name+".gate",x)
        v,gv = self.linear(name+".up",x)
        s = [[sig(t) for t in row] for row in a]
        h = [[t*p for t,p in zip(u,r)] for u,r in zip(a,s)]
        prod = [[t*r for t,r in zip(u,z)] for u,z in zip(h,v)]
        out,gd = self.linear(name+".down",prod)
        def pull(g):
            dp = gd(g)
            dv = [[t*r for t,r in zip(u,z)] for u,z in zip(dp,h)]
            da = [[t*b*(p+c*(1-p)) for t,b,p,c in zip(u,r,j,k)]
                  for u,r,j,k in zip(dp,v,s,h)]
            return add(ga(da),gv(dv))
        return out,pull

    def attention(self,name,x,t):
        d = self.cfg.d
        m = d//self.cfg.heads
        qkv,project = self.linear(name+".qkv",x)
        y = [[] for _ in x]
        records = []
        for i,row in enumerate(qkv):
            first = i-i%t
            idx = range(first,first+t if self.fault=="lookahead" else i+1)
            for start in range(0,d,m):
                q = row[start:start+m]
                keys = [qkv[j][d+start:d+start+m] for j in idx]
                vals = [qkv[j][2*d+start:2*d+start+m] for j in idx]
                a = softmax([sumprod(q,k)/sqrt(m) for k in keys])
                y[i].extend(sumprod(a,c) for c in zip(*vals))
                records.append((i,start,idx,q,keys,vals,a))
        out,join = self.linear(name+".out",y)
        def pull(g):
            dy = join(g)
            dqkv = [[0.]*(3*d) for _ in x]
            for i,start,idx,q,keys,vals,a in records:
                u = dy[i][start:start+m]
                da = [sumprod(u,v) for v in vals]
                avg = sumprod(a,da)
                for j,k,p,r in zip(idx,keys,a,da):
                    dot = p*(r-avg)/sqrt(m)
                    for v in range(m):
                        col = start+v
                        dqkv[i][col] += dot*k[v]
                        dqkv[j][d+col] += dot*q[v]
                        dqkv[j][2*d+col] += p*u[v]
            return project(dqkv)
        return out,pull

    def mixture(self,l,name,x,t):
        cfg = self.cfg
        n,e = len(x),cfg.experts
        logits,project = self.linear(name+".router",x)
        p = [softmax(row) for row in logits]
        s = [[sig(z) for z in row] for row in logits]
        b = self.b[l]
        pairs = [sorted(range(e),key=lambda j:-(row[j]+b[j]))[:2] for row in s]
        requests = [[i for i,row in enumerate(pairs) if j in row] for j in range(e)]
        m = list(map(len,requests))
        f = [v/(2*n) for v in m]
        self.aux.append(e*fsum(sumprod(f,v) for v in p)/n)
        gates = [selected_weights(z, r, ids) for z,r,ids in zip(logits,s,pairs,strict=True)]
        shared = [self.expert(name+f".shared.experts.{j}",x) for j in range(cfg.shared)]
        y = add(*(v for v,_ in shared))
        served = [[] for _ in x]
        bank = {}
        for j,req in enumerate(requests):
            active = []
            for start in range(0,n,t):
                local = [i for i in req if start<=i<start+t]
                if self.fault=="last_first":
                    local.reverse()
                active.extend(local[:cfg.cap])
            if not active:
                continue
            z,back = self.expert(name+f".bank.{j}",[x[i] for i in active])
            bank[j] = active,z,back
            for i,r in zip(active,z):
                served[i].append(j)
                y[i] = [v+gates[i][j]*a for v,a in zip(y[i],r)]
        self.metrics[l] = dict(counts=m,ids=pairs,served=served,gates=gates,
                               dropped=2*n-sum(map(len,served)))
        def pull(g):
            dx = add(*(back(g) for _,back in shared))
            dg = [[0.]*e for _ in x]
            for j,(active,z,back) in bank.items():
                dz = [[gates[i][j]*a for a in g[i]] for i in active]
                for i,r,dzrow in zip(active,z,back(dz)):
                    dx[i] = [a+b for a,b in zip(dx[i],dzrow)]
                    dg[i][j] = sumprod(g[i],r)
            dl = []
            for i,(u,v) in enumerate(pairs):
                avg = sumprod(f,p[i])
                row = [self.scale*e*val*(f[j]-avg)/n for j,val in enumerate(p[i])]
                q = gates[i][u]*gates[i][v]*(dg[i][u]-dg[i][v])
                row[u] += q*(1-s[i][u])
                row[v] -= q*(1-s[i][v])
                dl.append(row)
            return add(dx,project(dl))
        return y,pull

    def block(self,l,x,t):
        name = f"blocks.{l}."
        a,pre = self.norm(name+"norm1",x)
        h,attn = self.attention(name+"attn",a,t)
        u = add(x,h)
        z,post = self.norm(name+"norm2",u)
        if l<self.cfg.prefix:
            f,ffn = self.expert(name+"ffn",z)
        else:
            f,ffn = self.mixture(l,name+"ffn",z,t)
        def pull(g):
            du = add(g,post(ffn(g)))
            return add(du,pre(attn(du)))
        return add(u,f),pull

    def run(self,ids,targets=None,backward=False):
        t = len(ids[0])
        assert 0<t<=self.cfg.context and all(len(r)==t for r in ids)
        tokens = [v for row in ids for v in row]
        tk,pos = "embed.token.weight","embed.position.weight"
        x = add([self.w[tk][v] for v in tokens],[self.w[pos][i%t] for i in range(len(tokens))])
        blocks = []
        for l in range(self.cfg.layers):
            x,back = self.block(l,x,t)
            blocks.append(back)
        z,norm = self.norm("norm",x)
        logits,head = self.linear("head",z)
        self.logits = logits
        if targets is None:
            assert not backward
            return self
        labels = [v for row in targets for v in row]
        prob = [softmax(v) for v in logits]
        n = len(labels)
        self.lm = -fsum(log(p[y]) for p,y in zip(prob,labels,strict=True))/n
        self.penalty = fsum(self.aux)/len(self.aux) if self.use_aux else 0.
        self.total = self.lm+self.scale*fsum(self.aux)
        if backward:
            for row,y in zip(prob,labels):
                row[y] -= 1
            g = norm(head([[v/n for v in row] for row in prob]))
            for back in reversed(blocks):
                g = back(g)
            for name,indices in [(tk,tokens),(pos,[i%t for i in range(n)])]:
                grad = [[0.]*self.cfg.d for _ in self.w[name]]
                for i,row in zip(indices,g):
                    grad[i] = [a+b for a,b in zip(grad[i],row)]
                self.grad[name] = grad
        return self


def step(record,lr=.02):
    # A branch with no admitted assignments has zero path derivative.
    weights = dict(record.w)
    for key,grad in record.grad.items():
        weights[key] = [[x-lr*v for x,v in zip(row,g,strict=True)]
                        for row,g in zip(record.w[key],grad,strict=True)]
    bias = {}
    for l,row in record.b.items():
        m = record.metrics[l]["counts"]
        gamma = record.cfg.gamma if record.cfg.mode in ("bias", "both") else 0.
        bias[l] = [x+gamma*((sum(m)>len(m)*v)-(sum(m)<len(m)*v))
                   for x,v in zip(row,m,strict=True)]
    return weights,bias
