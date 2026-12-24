"""Run the fifteen worked examples in the order of the appendix."""
if __name__ == "__main__" and not __debug__:
    raise SystemExit("Run without -O so the arithmetic checks are active.")

from math import log, isclose
from check_math import SEQUENCE, admit, signs, size


def solve():
    d,r = 128,128
    one = 3*d*r
    assert (256+3*r,one)==(640,49152)                            # 1
    m,u = admit([(0,1)]*256,32,16)
    assert sum(m)==16*32 and sum(map(len,u))==64                 # 2
    sparse = list(range(2,6))
    assert sparse==[2,3,4,5] and len(sparse)*16==64             # 3
    f = [1+4,-1+0]
    y = [a+b for a,b in zip(f,[2,3])]
    assert f==[5,-1] and y==[7,2] and [y[0]+2,y[1]+3]==[9,5]    # 4
    m,u = admit(SEQUENCE,2)
    assert m==[2,3,1,2] and u==[[1,0],[1,2],[3],[0,3]]          # 5
    right,wrong = [2+.1*(1.20+1.10)/n for n in [2,3]]
    assert isclose(right,2.115) and round(wrong,5)==2.07667      # 6
    a,b = m,[2,1,3,2]
    assert signs(a)==[0,-1,1,0] and signs(b)==[0,1,-1,0]
    assert signs([x+y for x,y in zip(a,b)])==[0]*4              # 7
    n = 2*8
    assert (n*29,n,n*2,round(log(29),5))==(464,16,32,3.36730)    # 8
    first = signs([10,14,3,5])
    second = [x+y for x,y in zip(first,signs([8,9,8,7]))]
    assert first==[-1,-1,1,1] and second==[-1,-2,1,2]           # 9
    text = "ada s"
    assert (text[-4:],(text+"e")[-4:])==("da s","a se")         # 10
    for reverse,expected in [(True,[[],[0]]),(False,[[0],[0]])]:
        assert [admit([(0,),(1,),(j,)],1,2,reverse)[1][0]
                for j in (0,1)]==expected                       # 11
    w = [(0,)]*2
    assert admit(w,1)[1]==[[0],[]] and admit(w*2,1)[1][2:]==[[],[]] # 12
    def smoke(e):
        return size(128,64,2,1,512,1,256,e,2,128)
    stored,budget,touched = smoke(4)
    assert budget-touched==11648 and touched-d==529920 and 29*d==3712 # 13
    slots = 2*4*4
    empty = slots-(32-8)
    assert slots==32 and empty==8 and empty*one==393216          # 14
    larger = smoke(8)
    assert (larger[0]-stored,larger[1]-budget,2*8*4)==(197120,512,64) # 15
    print(f"Totals  routed mean {right:.5e}  all blocks {wrong:.5e}")
    print("Empty slots",empty," projection MACs",f"{empty*one:,}")
    print("15 solutions checked")


if __name__=="__main__":
    solve()
