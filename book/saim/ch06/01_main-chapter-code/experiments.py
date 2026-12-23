"""Count admissions, unused padded rows and interference between windows."""
import argparse
from collections import Counter
import csv
from itertools import combinations, product
from pathlib import Path
from check_math import LONG


def sweep():
    loads=[sum(e in row for row in LONG) for e in range(4)]
    assert loads==[10,6,5,3]
    for c in range(1,13):
        busy=sum(min(c,a) for a in loads)
        assert 24-busy == sum(max(0,a-c) for a in loads)
        yield c,busy,24-busy,4*c-busy,48*busy,48*4*c


def mask(window,c,counts):
    bits=0
    for j,e in enumerate(window):
        if counts[e]<c:
            bits|=1<<j
        counts[e]+=1
    return bits


def compare():
    # The order inside a pair cannot affect admission to distinct experts.
    windows=[sum(w,()) for w in product(combinations(range(4),2),repeat=3)]
    local=[mask(w,1,[0]*4) for w in windows]
    cases=Counter()
    for i,x in enumerate(windows):
        counts=[0]*4
        a=mask(x,2,counts)
        for j,y in enumerate(windows):
            b=mask(y,2,counts.copy())
            gain=a.bit_count()+b.bit_count()-local[i].bit_count()-local[j].bit_count()
            lost=(local[j] & ~b).bit_count()
            assert gain>=0
            cases[gain,lost]+=1
    assert sum(cases.values())==6**6
    return [(g,l,n) for (g,l),n in sorted(cases.items())]


def run(folder=None):
    rows=list(sweep())
    pairs=compare()
    if folder:
        folder.mkdir(parents=True,exist_ok=False)
        for name,fields,data in [
                ("slots","c admitted rejected unused useful_macs padded_macs",rows),
                ("windows","gain displaced cases",pairs)]:
            with (folder/(name+".csv")).open("x",newline="") as f:
                w=csv.writer(f,lineterminator="\n")
                w.writerow(fields.split())
                w.writerows(data)
    print("c admitted rejected unused useful_MACs padded_MACs")
    for c in (6,8,10,12):
        print(*rows[c-1])
    print("Paired windows",sum(n for _,_,n in pairs))
    print("Same total",sum(n for g,_,n in pairs if not g))
    print("Same total, changed mask",sum(n for g,l,n in pairs if not g and l))
    print("Second window loses a path",sum(n for _,l,n in pairs if l))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path)
    run(p.parse_args().output)
