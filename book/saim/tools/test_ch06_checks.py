"""Recompute Chapter 6 invariants from counts and analytic identities."""
import csv
from itertools import combinations, product
from math import isclose
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/"ch06"/"01_main-chapter-code"
sys.path.insert(0, str(SRC))
try:
    # Load the scalar chapter files in their own module namespace.
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location("six_arithmetic", SRC/"check_math.py")
    m = module_from_spec(spec)
    spec.loader.exec_module(m)
finally:
    sys.path.pop(0)


def read(name):
    with (ROOT/"reference/ch06"/(name+".csv")).open() as handle:
        return list(csv.DictReader(handle))


class DispatchTests(unittest.TestCase):
    def test_window_addresses(self):
        for c in (1,2,3):
            locations=dict(m.slots(c))
            self.assertEqual(len(locations),sum(m.admitted(c)))
            for position,r in locations.items():
                g,rank=divmod(position,c)
                b,e=divmod(g,4)
                n,j=divmod(r,2)
                self.assertEqual((b,e),(n//3,m.IDS[n][j]))
                self.assertEqual(rank,sum(e in pair for pair in m.IDS[b*3:n]))
    def test_full_gradient_probe(self):
        for c in (1,2):
            dx,dw,ds=m.gradients(c)
            loss=m.loss(c)
            self.assertAlmostEqual(sum(a*b for a,b in zip(m.W,dw)),loss)
            self.assertAlmostEqual(sum((i+1)*v for i,v in enumerate(ds)),loss)
            self.assertLess(max(m.derivatives(c)),1.e-8)
        self.assertTrue(isclose(m.gradients(1)[1][9],
            (17*25*m.sigmoid(5)+18*m.sigmoid(1)+20*m.sigmoid(-1))/24))
    def test_marginal_capacity(self):
        rows=read("slots")
        self.assertEqual(len(rows),12)
        previous=0
        for c,r in enumerate(rows,1):
            a=int(r["admitted"])
            self.assertEqual(a-previous,sum(count>=c for count in (10,6,5,3)))
            self.assertEqual(int(r["padded_macs"])-int(r["useful_macs"]),
                             48*int(r["unused"]))
            previous=a
    def test_pooled_admissions_by_count_vectors(self):
        from collections import Counter
        windows=Counter(tuple(sum(e in pair for pair in w) for e in range(4))
                        for w in product(combinations(range(4),2),repeat=3))
        frequencies=Counter()
        for a,na in windows.items():
            for b,nb in windows.items():
                gained=sum(min(x+y,2)-(x>0)-(y>0) for x,y in zip(a,b))
                displaced=sum(x>=2 and y>0 for x,y in zip(a,b))
                frequencies[gained,displaced]+=na*nb
        seen={(int(r["gain"]),int(r["displaced"])):int(r["cases"])
              for r in read("windows")}
        self.assertEqual(dict(frequencies),seen)
        self.assertEqual(sum(seen.values()),6**6)
    def test_decoder_increments(self):
        rows=read("decoder")[1:]
        accepted=[0]+[20576-int(row["dropped"]) for row in rows]
        increments=[b-a for a,b in zip(accepted,accepted[1:])]
        self.assertEqual(increments,sorted(increments,reverse=True))
        self.assertEqual(accepted[-1],20576)
        for row in rows:
            empty,partial,dropped=[int(row[key]) for key in ("empty","partial","dropped")]
            self.assertEqual(2*empty+partial,dropped)
            self.assertTrue(empty<=float(row["lost"])*10288<=partial+empty)
    def test_same_loss_is_not_an_admission_test(self):
        rows=read("decoder")
        self.assertEqual(rows[0]["nll"],rows[16]["nll"])
        self.assertLess(float(rows[14]["nll"]),float(rows[15]["nll"]))
        self.assertGreater(int(rows[14]["dropped"]),int(rows[15]["dropped"]))
        for c in (4,8,16):
            self.assertLessEqual(float(rows[c]["packed_max_error"]),1e-10)


if __name__=="__main__":
    unittest.main()
