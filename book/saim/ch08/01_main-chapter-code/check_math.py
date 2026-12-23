"""Reproduce Chapter 8's short checks with Python 3.12+ and no tensor library."""
import argparse
from math import comb, exp, fsum, isclose, sqrt
from moefs_display import sci


def shared():
    u = 1/(1+exp(-1))
    eps = 1e-5
    for row in ([1, 0], [0, 1], [1, 1]):
        hidden = [v*v/(1+exp(-v)) for v in row]
        out = hidden.copy()  # identity down matrix
        assert out == [u*x for x in row]

        def objective(i, j, delta):
            return fsum(value + (delta*hidden[j] if index == i else 0.)
                        for index, value in enumerate(out))
        entries = [(objective(i,j,eps)-objective(i,j,-eps))/(2*eps)
                   for i in range(2) for j in range(2)]
        norm = sqrt(fsum(g*g for g in entries))
        assert isclose(norm, u*sqrt(2*sum(row)), abs_tol=1e-10)
        print("Input", row, "shared", sci(out,4), "gradient norm", sci(norm,5))


def bank():
    for k in (1,2,4):
        e, h = 2*k, 32//k
        widths = [32] + [h]*e
        params = [3*32*w for w in widths]
        stored, active = sum(params), sum(params[:k+1])
        assert (stored,active) == (9216,6144)
        print("E", e, "K", k, "stored", stored, "active", active,
              "router", 32*e, "sets", comb(e,k))


def gates(bias):
    s = [.6,.3,.2,.1]
    rank = [a+b for a,b in zip(s,bias,strict=True)]
    ids = sorted(range(4),key=lambda e:-rank[e])[:2]
    def normalize(v):
        total = fsum(v[i] for i in ids)
        return [v[i]/total for i in ids]
    return ids, normalize(s), normalize(rank)


def layer():
    for d,e,m,h,s in ((128,4,1,128,256),(512,16,2,512,1024)):
        stored = 3*d*(m*s+e*h) + d*e
        print("Shape", (2,3,d), "parameters", stored)
    for adjustment, expected in ((0,[0,1]),(.2,[0,2])):
        ids,w,wrong = gates([0,0,adjustment,0])
        assert ids == expected and isclose(sum(w),1.)
        print("IDs", ids, "gates", sci(w,5))
    assert isclose(w[0],.75) and isclose(wrong[0],.6)
    print("Using adjusted values", sci(wrong,5))


def combine():
    _, w, _ = gates([0,0,.2,0])
    u,s = [2.,3.], [1.,-1.]
    r = [4*w[0],8*w[1]]
    for name,left,right,expected in (
        ("Both",1,1,[6,4]), ("Routed only",0,1,[5,5]),
        ("Shared only",1,0,[3,2]), ("Neither",0,0,[2,3]),
        ("Second rejected",1,1,[6,2])):
        if name=="Second rejected":
            r[1] = 0.
        y = [a+left*b+right*c for a,b,c in zip(u,s,r)]
        assert all(isclose(a,b) for a,b in zip(y,expected))
        print(name, sci(y,2))


def usage():
    a,b = (0,1),(2,3)
    for pairs,expected in (([a,a,b,b],.5),([a,b,a,b],0.)):
        loads = [sum(e in row for row in pairs) for e in range(4)]
        assert loads == [2]*4
        tv = 0.
        for start in (0,2):
            share = [sum(e in row for row in pairs[start:start+2])/4
                     for e in range(4)]
            tv += .5 * sum(abs(p-m/8) for p,m in zip(share,loads))/2
            if not start:
                print("Loads",loads,"first group",sci(share,2))
        assert tv == expected
        print("Weighted TV",sci(tv,2))


def decoder():
    from experiments import split_study
    rows,_,_ = split_study()
    assert len(rows) == 128
    for r in (rows[0], next(row for row in rows if row[3]>=2)):
        g = r[5] if r[3]<2 else 1-r[5]
        print("Window", r[0], "position", r[1], "IDs", r[3:5],
              "first gate", sci(r[5],6), "A gate", sci(g,6))
    assert all(abs(r[6]-r[7])<1e-12 for r in rows)
    delta = fsum(r[8]-r[6] for r in rows)/len(rows)
    print("Both minus baseline",sci(delta,6),"nats per target")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("section", nargs="?", type=int, choices=range(1,7))
    choice = parser.parse_args().section
    for i, test in enumerate((shared, bank, layer, combine, usage, decoder),1):
        if choice in (None,i):
            test()
