"""Arithmetic and histogram tests for Chapter 4. No PyTorch or plotting needed."""
from collections import Counter
import csv
from itertools import product
from math import exp, fsum
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "ch04/01_main-chapter-code"
SCRIPT = CODE / "check_math.py"
LOGS = ROOT / "latex_book_skeleton/shared/outputs/ch04"
REFERENCE = ROOT / "reference/ch04/loads.csv"
MATH = runpy.run_path(str(SCRIPT))
read_cases = runpy.run_path(str(ROOT / "tools/plot_ch04.py"))["read_cases"]


class Top1Checks(unittest.TestCase):
    def test_six_scalar_examples_match_transcripts(self):
        for i in range(1, 7):
            with self.subTest(section=i):
                output = subprocess.check_output([sys.executable, str(SCRIPT), str(i)],
                                                 text=True)
                self.assertEqual(output, (LOGS / f"check_{i}.log").read_text())

    def test_disabling_assertions_fails(self):
        proc = subprocess.run([sys.executable, "-O", str(SCRIPT)], text=True,
                              capture_output=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Run without -O", proc.stderr)
        self.assertEqual(proc.stdout, "")

    def test_maximum_shift_and_ties(self):
        choose = MATH["choose"]
        i, probs = choose([2, -1, 1, -2])
        self.assertEqual(i, 0)
        for shift in (1000, -1000):
            self.assertEqual(choose([shift+v for v in [2, -1, 1, -2]]), (i, probs))
        self.assertEqual(choose([0]*4), (0, [.25]*4))
        self.assertEqual(choose([1, 5, 5, 1])[0], 1)

    def test_all_six_row_assignments(self):
        # Count ordered requests, without assuming that a learned router is uniform.
        hist = Counter()
        for ids in product(range(4), repeat=6):
            attempted, accepted, lost = MATH["admit"](ids, 2)
            counts = [ids.count(i) for i in range(4)]
            self.assertEqual(attempted, counts)
            self.assertEqual(accepted, [min(2, v) for v in counts])
            self.assertEqual(lost, [n for n, i in enumerate(ids) if ids[:n].count(i) >= 2])
            self.assertEqual(sum(accepted) + len(lost), 6)
            hist[len(lost)] += 1
        self.assertEqual(hist, {0: 1440, 1: 1920, 2: 660, 3: 72, 4: 4})

    def test_occupancy_cli_and_every_capacity(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "occupancy.csv"
            output = subprocess.check_output([sys.executable, str(CODE / "occupancy.py"),
                                              "--csv", str(path)], text=True)
            self.assertEqual(output, (LOGS / "occupancy.log").read_text())
            self.assertEqual(path.read_bytes(), REFERENCE.with_name("occupancy.csv").read_bytes())
            with path.open(newline="") as source:
                rows = list(csv.DictReader(source))
        self.assertEqual(len(rows), 36)
        # Check by first-come admission, independently of the marginal-count formula.
        for c in range(1, 7):
            hist = Counter(len(MATH["admit"](ids, c)[2])
                           for ids in product(range(4), repeat=6))
            actual = [(int(r["drops"]), int(r["sequences"]))
                      for r in rows if int(r["capacity"]) == c]
            self.assertEqual(actual, [(d, hist[d]) for d in range(6)])

    def test_saved_histograms_against_closed_form(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "new.csv"
            subprocess.run([sys.executable, str(SCRIPT), "5", "--csv", str(path)],
                           check=True, capture_output=True)
            data = read_cases(path)
        reference = read_cases(REFERENCE)
        expected = {"balanced": [2, 2, 1, 1], "worked": [2, 3, 1, 0],
                    "skewed": [4, 1, 1, 0], "collapsed": [6, 0, 0, 0]}
        for records in (data, reference):
            self.assertEqual(list(records), list(expected))
            for case, counts in expected.items():
                for e, a in enumerate(counts):
                    v, b, d, p = records[case][e]
                    self.assertEqual((v, b, d), (a, min(a, 2), max(a-2, 0)))
                    self.assertAlmostEqual(p, (6+a*(exp(2)-1))/(6*(exp(2)+3)), places=14)
                self.assertAlmostEqual(fsum(row[3] for row in records[case].values()), 1)

    def test_bad_histogram_is_rejected(self):
        with REFERENCE.open(newline="") as stream:
            rows = list(csv.reader(stream))
        for changed in (rows[1:], rows[:-1], rows+[rows[1]],
                        rows[:1]+[rows[1][:3]+["0"]+rows[1][4:]]+rows[2:],
                        rows[:1]+[rows[1][:-1]+["nan"]]+rows[2:]):
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "bad.csv"
                with path.open("w", newline="") as stream:
                    csv.writer(stream).writerows(changed)
                with self.assertRaises((KeyError, ValueError)):
                    read_cases(path)


if __name__ == "__main__":
    unittest.main()
