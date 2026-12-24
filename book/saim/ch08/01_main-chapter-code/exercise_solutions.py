"""Numerical checks for the fifteen worked solutions in the appendix."""
if __name__ == "__main__" and not __debug__:
    raise SystemExit("Run without -O so the arithmetic checks are active.")

from math import exp, isclose, fsum
from experiments import split_study, usage

def run():
    u = 1/(1+exp(-1))
    assert round(2+u,5)==2.73106 and round(-1+u,5)==-.26894
    assert 0**2/(1+exp(0))==0
    assert 3*4*3 + 3*4*4 == 84
    a,b=[2,8],[-3,6]
    assert [1.5*x+.5*y-x-y for x,y in zip(a,b)]==[2.5,1.]
    assert (3*32*(32+8*8),3*32*(32+2*8),32*8)==(9216,4608,256)
    def pick(values,bias):
        ids=sorted(range(4),key=lambda i:-values[i]-bias*(i==2))[:2]
        total=fsum(values[i] for i in ids)
        return ids,[values[i]/total for i in ids]
    for bias in (.15,.25):
        ids,g=pick([.6,.3,.2,.1],bias)
        assert ids==[0,2] and isclose(g[0],.75)
    assert pick([.5,.25,.25,.125],0)==([0,1],[2/3,1/3])
    assert pick([.5,.25,5/16,.125],0)==([0,2],[8/13,5/13])
    assert (16*(32+2*16),16*32+4*16*16)==(1024,1536)
    def result(skip,left,r):
        return [skip*x+left*y+z for x,y,z in zip([2,3],[1,-1],r)]
    assert result(2,1,[3,2])==[8,7] and result(2,0,[0,0])==[4,6]
    assert result(1,1,[0,2])==[3,4] and result(1,1,[0,8])==[3,10]
    rows,_,_=split_study()
    cases=[row[3:5] for row in rows if row[2]==0]
    assert len(cases)==27 and sum(1 in pair for pair in cases)==26
    pairs=[(0,1),(2,3),(0,2),(1,3)]
    assert usage(pairs,[0,0,1,1])[1]==0 and len(set(pairs))==4
    assert rows[2][3:5]==[2,1] and round(2*(1-rows[2][5]),5)==.91490
    midpoint=fsum(r[8]+r[12] for r in rows)/256
    assert round(midpoint,7)==.2814494 and round(fsum(r[6] for r in rows)/128,7)==.2812544
    remaining=fsum(r[8]-r[12] for r in rows if r[0]!=6)/112
    assert isclose(remaining,-.00060405049891397,abs_tol=1e-13)
    print("Shared gradient on the zero row 0.00e+00")
    print("Active channels 1024  with padding 1536")
    print(f"Mean of the two losses {midpoint:.7e}")
    print(f"Without window 6 {remaining:+.6e}")
    print("15 solutions checked")

if __name__=="__main__":
    run()
