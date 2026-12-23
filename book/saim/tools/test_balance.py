"""Pure Python tests for the Chapter 9 arithmetic and comparison tool."""
import csv
from fractions import Fraction
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from compare_balance import HEADER, compare, load

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT/"reference/ch09/runs.csv"
spec = spec_from_file_location("math9", ROOT/"ch09/01_main-chapter-code/check_math.py")
calc = module_from_spec(spec)
spec.loader.exec_module(calc)


class Arithmetic(unittest.TestCase):
    def test_boundary(self):
        for i in range(21):
            pair, gate, bad = calc.route(Fraction(i,100))
            self.assertEqual(pair,[0,1] if i<=10 else [2,1])
            self.assertEqual(gate,Fraction(5,11 if i<=10 else 9))
            self.assertEqual(gate==bad,i==0)

    def test_sign(self):
        self.assertEqual(calc.sign([3,3,2,2]),[-1,-1,1,1])
        self.assertEqual(calc.sign([6,6]),[0,0])
        self.assertEqual(calc.sign([8,2,1,1]),[-1,1,1,1])
        self.assertEqual(calc.sign([2,2,1,1]),[-1,-1,1,1])

    def test_sweep(self):
        data = load(REF)
        with (REF.parent/"rates.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),252)
        for i,rate in enumerate((0,.001,.005,.01,.02,.05)):
            block = rows[i*42:i*42+42]
            bias = [0.]*4
            for j,r in enumerate(block):
                self.assertEqual(float(r["rate"]),rate)
                self.assertEqual(r["split"],("train","valid")[j%2])
                self.assertEqual(int(r["step"]),j//2)
                self.assertEqual(bias,[float(r[f"b{e}"]) for e in range(4)])
                if rate in (0,.01):
                    target = data[(84 if rate else 0)+j]
                    for key in HEADER[3:]:
                        self.assertAlmostEqual(float(r[key]),target[key],places=13)
                if j%2:
                    counts = [int(block[j-1][f"m{e}"]) for e in range(4)]
                    bias = [a+rate*s for a,s in zip(bias,calc.sign(counts))]

    def test_quota(self):
        task,aux,bias = load(REF)[41::42]
        for r,lower,actual in zip((task,aux,bias),(36,36,14),(38,38,22)):
            self.assertEqual(sum(max(r[f"m{e}"]-64,0) for e in range(4)),lower)
            self.assertEqual(r["dropped"],actual)
        self.assertAlmostEqual(bias["lm"]-task["lm"],.00255837425726615,places=13)


class Records(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dst = Path(tmp.name)/"runs.csv"
        with REF.open(newline="") as f:
            self.rows = list(csv.reader(f))

    def write(self):
        with self.dst.open("w",newline="") as f:
            csv.writer(f).writerows(self.rows)

    def test_identity(self):
        self.write()
        self.assertEqual(compare(REF,self.dst),0.)

    def test_missing_row(self):
        self.rows.pop()
        self.write()
        with self.assertRaisesRegex(ValueError,"126 rows"):
            load(self.dst)

    def test_corruption(self):
        for pos,field,new in [(1,"run","bias"),(6,"split","train"),(1,"lm","nan"),
            (12,"step","6"),(8,"peak","1"),(4,"m0","0"),(46,"total","9"),
            (6,"dropped","0"),(64,"entropy","2"),(86,"b0",".01"),(90,"b2","-.02"),
            (44,"entropy","1.03"),(1,"m1","90.0")]:
            with self.subTest(row=pos,key=field):
                k = HEADER.index(field)
                old = self.rows[pos][k]
                self.rows[pos][k] = new
                self.write()
                with self.assertRaises(ValueError):
                    load(self.dst)
                self.rows[pos][k] = old

    def test_plausible_wrong_count(self):
        self.rows[-1][HEADER.index("dropped")] = "23"
        self.write()
        load(self.dst)
        with self.assertRaisesRegex(ValueError,"bias 20 valid dropped"):
            compare(REF,self.dst)


if __name__=="__main__":
    unittest.main()
