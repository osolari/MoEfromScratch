"""Small checks for the six sections. Run with a section number or no arguments."""
from fractions import Fraction
from math import log
import argparse

SEQUENCE = [(1,0),(1,2),(3,1),(0,3)]


def admit(rows,c,experts=4,reverse=False):
    m = [0]*experts
    used = [[] for _ in rows]
    for t in (reversed(range(len(rows))) if reverse else range(len(rows))):
        for j in rows[t]:
            if m[j]<c:
                used[t].append(j)
            m[j]+=1
    return m,used


def signs(counts):
    return [(v*len(counts)<sum(counts))-(v*len(counts)>sum(counts))
            for v in counts]


def size(d,context,layers,prefix,h,m,s,e,k,r,v=29):
    base = d*(2*v+context+2)+layers*(4*d*d+4*d)+prefix*3*d*h
    def count(n):
        return base+(layers-prefix)*(d*e+3*d*(m*s+n*r))
    return count(e),count(k),count(k)-(v+context-2)*d


def check(i):
    if i==1:
        for name,d,heads,m,s,e,k,r in [("Smoke",128,4,1,256,4,2,128),
                                       ("16x2",512,8,2,1024,16,2,512)]:
            print(f"{name:5}  head {d//heads}  hidden widths  "
                  f"stored {m*s+e*r}  selected {m*s+k*r}")
    if i==2:
        m,used = admit(SEQUENCE,2)
        print("Demand",m," admitted",used)
        u,shared = (2,3),(1,-1)
        vec = [(9,0),(0,9)]
        for kept in [(1,),(0,1)]:
            r = [sum(Fraction(4+j,9)*vec[j][k] for j in kept) for k in range(2)]
            print("Block output",[int(u[j]+shared[j]+r[j]) for j in range(2)])
    if i==3:
        a = (1.2+1.1)/2
        print("Targets",2*8," requests",2*8*2," logits",2*8*29)
        print(f"Uniform loss {log(29):.5e}  mean A {a:.3e}  total {2+.1*a:.3e}")
    if i==4:
        b = [0]*4
        for t,m in enumerate([[10,14,3,5],[8,9,8,7]],1):
            b = [a+x for a,x in zip(b,signs(m))]
            print("State",t," bias"," ".join(f"{x*.01:+.1e}" for x in b))
    if i==5:
        for future in [[(0,1),(0,1),(0,2),(1,2)],[(0,1)]*4]:
            rows = [(0,1)]+future
            _,good = admit(rows,4)
            m,bad = admit(rows,4,reverse=True)
            later = [v-int(j in rows[0]) for j,v in enumerate(m)]
            print("Later",later," first",good[0]," reversed",bad[0])
    if i==6:
        print("Preset       stored     budget    touched")
        for name,args in [("Dense",(128,64,2,2,512,1,256,4,2,128)),
                          ("Smoke",(128,64,2,1,512,1,256,4,2,128)),
                          ("16x2",(512,256,6,1,3072,2,1024,16,2,512))]:
            print(f"{name:6}  "+" ".join(f"{n:10,d}" for n in size(*args)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("section",nargs="?",type=int,choices=range(1,7))
    section = p.parse_args().section
    for i in ([section] if section else range(1,7)):
        check(i)
