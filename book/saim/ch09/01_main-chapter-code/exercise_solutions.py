"""Fifteen regression checks for Chapter 9 using exact arithmetic and saved records."""
if __name__ == "__main__" and not __debug__:
    raise SystemExit("Run without -O so the arithmetic checks are active.")

from fractions import Fraction as Q
from check_math import records, route, sign


def solve():
    assert Q(2,100)/Q(3,8)==Q(4,75)                           # 1
    assert [40+15,41+12]==[55,53] and 40<41                  # 2
    b = [0,0]
    alias,copy = b,b[:]
    b[:] = [1,-1]
    assert alias==[1,-1] and copy==[0,0]                     # 3
    assert 4*(512*16+16)==32832                              # 4
    def top(d):
        x = [10-d,8,6+d,2]
        i,j = sorted(range(4),key=lambda k:-x[k])[:2]
        return [i,j],Q([10,8,6,2][i],[10,8,6,2][i]+8)
    assert top(2)==([0,1],Q(5,9)) and top(3)==([2,1],Q(3,7)) # 5
    ids,g,wrong = route(Q(12,100))
    assert g==Q(5,9) and Q(70,142)==Q(35,71)>wrong           # 6
    assert (2+1,3-1+9*g)==(3,7) and 3-1+9==11               # 7
    assert [10-4*n for n in (3,3,2,2)]==[-2,-2,2,2]         # 8
    assert [a+b for a,b in zip(sign([5,1]),sign([2,4]))]==[0,0]
    assert sign([7,5])==[-1,1]                               # 9
    assert next(t for t in range(6) if 2-t<0)==3              # 10
    rows = records()
    def step(split):
        r = rows["bias",1,split]
        counts = [int(r[f"m{e}"]) for e in range(4)]
        return [round(float(r[f"b{e}"])*100)+v
                for e,v in enumerate(sign(counts))]
    assert step("train")==[2,-2,-1,1] and step("valid")==[2,-2,-2,2] # 11
    a,b = (rows[k,20,"valid"] for k in ("task","bias"))
    bound = sum(max(int(b[f"m{i}"])-64,0) for i in range(4))
    assert bound==14 and int(b["dropped"])-bound==8           # 12
    gap = float(b["lm"])-float(a["lm"])
    assert round(gap,8)==.00255837
    assert (int(a["dropped"])-int(b["dropped"]))/256==.0625  # 13
    assert 2*11+2*11-2==len([k for k in rows if k[0]=="bias"])==42 # 14
    assert int(rows["bias",10,"train"]["dropped"])==21
    assert max(max(n-16,0) for n in range(17))==0             # 15
    print(f"Turn at alpha {4/75:.5e}")
    print("Pooled floor",bound,"local excess",int(b["dropped"])-bound)
    print(f"Loss change {gap:+.6e}  rate change {-16/256:+.4e}")
    print("15 solutions checked")


if __name__=="__main__":
    solve()
