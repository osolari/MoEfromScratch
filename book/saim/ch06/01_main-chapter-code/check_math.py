"""Independent Chapter 6 calculations. Python standard library only."""
import argparse
from math import exp, fsum, isclose
from moefs_display import sci

IDS = [(1,3),(0,2),(1,2),(1,3),(1,0),(3,2)]
W = [.80,.20,.60,.40,.51,.49,.70,.30,.90,.10,.60,.40]
X = [[i+1,1,0,-1] for i in range(6)]
G = [4*(n//3)+e for n,pair in enumerate(IDS) for e in pair]
ORDER = sorted(range(12),key=G.__getitem__)
LONG = [(0,1)]*5+[(0,2)]*3+[(0,3)]*2+[(1,2),(2,3)]


def admitted(c):
    # Count earlier requests in the original order.
    return [G[:r].count(g)<c for r,g in enumerate(G)]


def slots(c):
    bins=[[] for _ in range(8)]
    for r,g in enumerate(G):
        if len(bins[g])<c:
            bins[g].append(r)
    return [(i*c+j,r) for i,rows in enumerate(bins)
            for j,r in enumerate(rows)]


def sigmoid(x):
    return 1/(1+exp(-x))


def phi(x):
    return x*x*sigmoid(x)


def output(c,x=X,w=W,down=(1,2,3,4)):
    y=[[0.]*4 for _ in range(6)]
    for s,r in slots(c):
        e=(s//c)%4
        n=r//2
        for d,v in enumerate(x[n]):
            y[n][d]+=w[r]*down[e]*phi(v)
    return y


def loss(c,x=X,w=W,down=(1,2,3,4)):
    return fsum((4*n+d+1)/24*v for n,row in
                enumerate(output(c,x,w,down)) for d,v in enumerate(row))


def gradients(c):
    # Differentiate the token formula, without constructing any slots.
    dx,dw,ds=[],[0.]*12,[0.]*4
    keep=admitted(c)
    for n,row in enumerate(X):
        dx.append([])
        for d,x in enumerate(row):
            p=sigmoid(x)
            slope=2*x*p+x*x*p*(1-p)
            v=(4*n+d+1)/24
            dx[-1].append(0.)
            for j,e in enumerate(IDS[n]):
                r=2*n+j
                if keep[r]:
                    dx[n][d]+=v*W[r]*(e+1)*slope
                    dw[r]+=v*(e+1)*phi(x)
                    ds[e]+=v*W[r]*phi(x)
    return dx,dw,ds


def derivatives(c):
    x=[row.copy() for row in X]
    w,scales=W.copy(),[1.,2.,3.,4.]
    dx,dw,ds=gradients(c)
    errors=[]
    for vector,analytic in [*zip(x,dx), (w,dw), (scales,ds)]:
        for i,value in enumerate(vector):
            h=1e-4
            vector[i]=value+h
            right=loss(c,x,w,scales)
            vector[i]=value-h
            left=loss(c,x,w,scales)
            vector[i]=value
            numerical=(right-left)/(2*h)
            errors.append(abs(numerical-analytic[i]))
    assert len(errors)==40 and max(errors)<1e-8
    return errors


def checks(i):
    if i==1:
        assert G==[1,3,0,2,1,2,5,7,5,4,7,6]
        for r,g in enumerate(G):
            n,j=divmod(r,2)
            b,t=divmod(n,3)
            assert 2*(3*b+t)+j==r and g==4*b+IDS[n][j]
        print("Groups",G)
        print("Row",9//2,"slot",9%2,"gate",sci(W[9],2))
    if i==2:
        counts=[G.count(g) for g in range(8)]
        ranks=[p-sum(counts[:G[r]]) for p,r in enumerate(ORDER)]
        inv=[ORDER.index(r) for r in range(12)]
        assert [ORDER[i] for i in inv]==list(range(12))
        assert ranks==[G[:r].count(G[r]) for r in ORDER]
        print("Order",ORDER)
        print("Counts",counts)
        print("Ranks",ranks)
        print("Inverse",inv)
    if i==3:
        a,r=zip(*slots(1))
        assert list(r)==[2,0,3,1,9,6,11,7]
        print("Requests",list(r))
        print("Slots",list(a))
        print("Paths",[sum(r0//2==n for r0 in r) for n in range(6)])
        print("Packed shape",(2,4,1,4))
        loads=[sum(e in pair for pair in LONG) for e in range(4)]
        assert loads==[10,6,5,3]
        for c in (6,8):
            k=sum(min(c,q) for q in loads)
            print("c",c,"dropped",24-k,"unused",4*c-k)
    if i==4:
        for c in (1,2):
            y=output(c)
            keep=admitted(c)
            for n,row in enumerate(y):
                scale=sum((e+1)*W[2*n+j] for j,e in enumerate(IDS[n])
                          if keep[2*n+j])
                for x,f in zip(X[n],row):
                    assert isclose(f,scale*phi(x),abs_tol=1e-12,rel_tol=0)
            print("c",c,"feature 1")
            for b in range(2):
                print("window",b,sci([v[1] for v in y[b*3:b*3+3]],5))
            print("Row 4",keep[8:10],sci(y[4][1],5))
    if i==5:
        for c in (1,2):
            err=derivatives(c)
            print("c",c,"coordinates",len(err),"max error",sci(max(err),2))
        print("dL/dw[4,1]",sci(gradients(1)[1][9],5))
    if i==6:
        n=643*16
        assert n==10288
        print("Windows",643,"targets",n,"logits",n*29)
        for c in (16,8,4):
            print("c",c,"slots",643*4*c,"expert MACs",643*4*c*6144)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("section",type=int,nargs="?",choices=range(1,7))
    section=p.parse_args().section
    for k in ([section] if section else range(1,7)):
        checks(k)
