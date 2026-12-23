"""Chapter 10 CPU checks for formulas, prefix invariance and run records."""
import csv
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from compare_model import compare, load, HEADER

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT/"reference/ch10/runs.csv"
spec = spec_from_file_location("math10", ROOT/"ch10/01_main-chapter-code/check_math.py")
calc = module_from_spec(spec)
spec.loader.exec_module(calc)


class Checks(unittest.TestCase):
    def test_sequence(self):
        self.assertEqual(calc.admit(calc.SEQUENCE,2),([2,3,1,2],[[1,0],[1,2],[3],[0,3]]))

    def test_prefix(self):
        for c in range(1,5):
            rows = calc.SEQUENCE
            _,full = calc.admit(rows,c)
            for i in range(1,5):
                self.assertEqual(calc.admit(rows[:i],c)[1],full[:i])

    def test_reversed(self):
        rows = calc.SEQUENCE
        self.assertNotEqual(calc.admit(rows,2,reverse=True)[1][:2],
                            calc.admit(rows[:2],2,reverse=True)[1])

    def test_positions(self):
        self.assertEqual(calc.signs([8,9,8,7]),[0,-1,0,1])

    def test_parameters(self):
        self.assertEqual(calc.size(128,64,2,1,512,1,256,4,2,128),(640000,541696,530048))
        self.assertEqual(calc.size(512,256,6,1,3072,2,1024,16,2,512),
                         (89868288,34818048,34673152))

    def test_control(self):
        self.assertEqual(compare(REF,REF),0.)

    def test_corrupt(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"bad.csv"
            for i,key,val in [(1,"lm","nan"),(4,"aux",0),(0,"m0",1),(2,"run","aux"),
                              (6,"dropped",1),(7,"b1",.01),(8,"b3",.01),(5,"step",3),
                              (7,"dropped",8),(8,"total",2.)]:
                with self.subTest(i=i,key=key):
                    rows = load(REF)
                    rows[i][key] = val
                    with p.open("w",newline="") as f:
                        w = csv.DictWriter(f,HEADER)
                        w.writeheader()
                        w.writerows(rows)
                    with self.assertRaises(ValueError):
                        compare(REF,p)


if __name__=="__main__":
    unittest.main()
