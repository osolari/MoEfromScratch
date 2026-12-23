"""Independent checks of the Chapter 5 arithmetic, order experiment and shift sweep."""
from ast import literal_eval
from collections import Counter
import csv
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from itertools import permutations
import json
from math import exp, log
from pathlib import Path
import random
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "ch05/01_main-chapter-code"
LOGS = ROOT / "latex_book_skeleton/shared/outputs/ch05"
REF = ROOT / "reference/ch05"
MATH = runpy.run_path(str(CODE / "check_math.py"))
# Each tuple is (expert ID, weight in hundredths), listed by original token.
EXPECTED = (((1, 80), (3, 20)), ((0, 60), (2, 40)),
            ((1, 51), (2, 49)), ((1, 70), (3, 30)))


def script(name, *args):
    return subprocess.check_output([sys.executable, str(CODE / name), *map(str, args)],
                                   text=True)


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class Top2Checks(unittest.TestCase):
    def test_all_six_transcripts_and_exercises(self):
        for number in range(1, 7):
            with self.subTest(section=number):
                self.assertEqual(script("check_math.py", number),
                                 (LOGS / f"check_{number}.log").read_text())
        output = script("exercise_solutions.py")
        self.assertEqual(output, (LOGS / "exercise_solutions.log").read_text())
        self.assertEqual([line.split(":")[0] for line in output.splitlines()],
                         [f"5.{i}" for i in range(1, 16)])
        self.assertEqual(output.count(" PASS"), 15)

    def test_selected_denominator_and_ties(self):
        choose = MATH["requests"]
        for scores, pair in zip(MATH["A"], EXPECTED, strict=True):
            self.assertEqual(choose(scores, 2), [(e, Q(n, 100)) for e, n in pair])
            self.assertEqual(choose(scores, 1), [(pair[0][0], Q(1))])
        # A tie at the cutoff must use the smaller ID. Neither the omitted
        # values nor a common score multiplier belongs in the normalized pair.
        for row in ([2, 8, 2, 1], [20, 80, 20, 10], [2, 8, 1, 0]):
            self.assertEqual(choose(row, 2), [(1, Q(4, 5)), (0, Q(1, 5))])
        self.assertEqual(choose([0, 0, 7, 0], 2), [(2, Q(1)), (0, Q(0))])

    def test_score_derivative_and_scale_invariance(self):
        # A larger gate on the smaller expert moves the output down.
        lines = script("check_math.py", 2).splitlines()
        grad = literal_eval(lines[-1].split(": ")[1])
        u = 1/(1+exp(-1))
        self.assertAlmostEqual(float(lines[-2].split(": ")[1]), 2.4*u, delta=5e-6)
        for g, target in zip(grad, (0, -.4*u, 0, 1.6*u), strict=True):
            self.assertAlmostEqual(g, target, delta=5e-6)
        self.assertLess(grad[1], 0)
        self.assertGreater(grad[3], 0)
        self.assertAlmostEqual(.8*grad[1] + .2*grad[3], 0., delta=2e-6)

    def test_capacity_does_not_renormalize_survivors(self):
        for c, counts, mass in [(1, [2, 2, 0, 0], 0), (2, [2, 2, 2, 1], Q(3, 10)),
                                (3, [2]*4, 1), (None, [2]*4, 1)]:
            with self.subTest(c=c):
                paths, record = MATH["trial"](MATH["A"], 2, c)
                self.assertEqual([sum(ok for _, _, ok in row) for row in paths], counts)
                self.assertEqual(sum(w for _, w, ok in paths[-1] if ok), mass)
                self.assertEqual(record["loads"], [1, 3, 2, 2])
                self.assertEqual(record["dropped"], 8-sum(counts))
                self.assertEqual(record["empty"], counts.count(0))
                self.assertEqual(record["partial"], counts.count(1))
                if c == 2:
                    self.assertEqual(paths[-1], [(1, Q(7, 10), False), (3, Q(3, 10), True)])
                    self.assertEqual(record["lost"], .175)

    def test_saved_comparison_uses_the_correct_denominators(self):
        saved = json.loads((REF / "comparison.json").read_text())
        with TemporaryDirectory() as folder:
            report = Path(folder) / "comparison.json"
            script("check_math.py", 4, "--json", report)
            generated = json.loads(report.read_text())
        rng = random.Random(17)
        sample = [[rng.randint(1, 99) for _ in range(4)] for _ in range(16)]
        self.assertEqual(set(generated), {"worked", "sampled"})
        self.assertEqual(set(saved), set(generated))
        for key, scores in (("worked", MATH["A"]), ("sampled", sample)):
            n = len(scores)
            expected = [(k, c) for k in (1, 2) for c in (n//4, n//2)]
            self.assertEqual([(r["k"], r["c"]) for r in saved[key]], expected)
            for actual, record in zip(generated[key], saved[key], strict=True):
                k, c = record["k"], record["c"]
                self.assertEqual(set(actual), set(record))
                for field, value in record.items():
                    if isinstance(value, float):
                        self.assertAlmostEqual(actual[field], value, delta=1e-14)
                    else:
                        self.assertEqual(actual[field], value)
                # Build queues by expert, independently of the online counters.
                winners = [sorted(range(4), key=row.__getitem__, reverse=True)[:k]
                           for row in scores]
                queues = [[i for i in range(n) if e in winners[i]] for e in range(4)]
                loads = list(map(len, queues))
                omitted = [(i, e) for e, queue in enumerate(queues) for i in queue[c:]]
                failures = Counter(i for i, _ in omitted)
                denom = [sum(row[e] for e in ids) for row, ids in zip(scores, winners)]
                lost = sum(Q(scores[i][e], denom[i]) for i, e in omitted)/n
                peak = sum(Q(max(row), d) for row, d in zip(scores, denom))/n
                entropy = log(n*k) - sum(m*log(m) for m in loads if m)/(n*k)
                self.assertEqual(record["loads"], loads)
                self.assertEqual(record["dropped"], len(omitted))
                self.assertEqual(record["partial"], sum(f < k for f in failures.values()))
                self.assertEqual(record["empty"], sum(f == k for f in failures.values()))
                for field, value in [("lost", lost), ("peak", peak), ("entropy", entropy)]:
                    self.assertAlmostEqual(record[field], float(value), delta=1e-14)

    def test_stable_pair_and_logit_gradient(self):
        lines = script("check_math.py", 5).splitlines()
        pair, high, floor, rescaled, grad = [literal_eval(s.split(": ")[1]) for s in lines]
        p = 1/(1+exp(-1))
        self.assertAlmostEqual(pair[0], p, delta=5e-7)
        self.assertAlmostEqual(pair[1], 1-p, delta=5e-7)
        self.assertEqual(high, [.5, .5])
        self.assertEqual(floor, 1e-4)
        self.assertEqual(rescaled, [.8, .2])
        # Divide both affinities by sigmoid(a) and differentiate the ratio.
        a, b = .3, -.6
        denominator = (2 + exp(-a) + exp(-b))**2
        expected = [(1+exp(-b))*exp(-a)/denominator,
                    -(1+exp(-a))*exp(-b)/denominator, 0.]
        for actual, target in zip(grad, expected, strict=True):
            self.assertAlmostEqual(actual, target, delta=5e-6)
        self.assertGreater(grad[0], 0)
        self.assertLess(grad[1], 0)

    def test_experiment_files_and_transcript(self):
        with TemporaryDirectory() as folder:
            out = Path(folder) / "study"
            output = script("experiments.py", "--output", out)
            self.assertEqual(output, (LOGS / "experiments.log").read_text())
            self.assertEqual((out / "orders.csv").read_bytes(), (REF / "orders.csv").read_bytes())
            new, ref = table(out / "shift.csv"), table(REF / "shift.csv")
            for row, original in zip(new, ref, strict=True):
                self.assertEqual(row.keys(), original.keys())
                for field in row:
                    self.assertAlmostEqual(float(row[field]), float(original[field]), delta=1e-14)

    def test_every_order_at_each_capacity(self):
        records = table(REF / "orders.csv")
        self.assertEqual(len(records), 48)
        for c, mean_lost, empty_counts in [(1, Q(407, 800), {1: 14, 2: 10}),
                                           (2, Q(67, 400), {0: 24})]:
            rows = [r for r in records if int(r["c"]) == c]
            labels = ["".join(p) for p in permutations("0123")]
            self.assertCountEqual([r["order"] for r in rows], labels)
            self.assertEqual(Counter(int(r["empty"]) for r in rows), empty_counts)
            self.assertEqual(sum(Q(r["lost"]) for r in rows)/24, mean_lost)
            for row in rows:
                # Allocate each expert's c places to the earliest token IDs in
                # this permutation. Read lost scores in original token order.
                priority = row["order"].index
                refused, mass = [0]*4, 0
                for e in range(4):
                    queue = [str(i) for i, pair in enumerate(EXPECTED) if e in dict(pair)]
                    for label in sorted(queue, key=priority)[c:]:
                        token = int(label)
                        refused[token] += 1
                        mass += dict(EXPECTED[token])[e]
                self.assertEqual(int(row["dropped"]), sum(refused))
                self.assertEqual(int(row["partial"]), refused.count(1))
                self.assertEqual(int(row["empty"]), refused.count(2))
                self.assertEqual(Q(row["lost"]), Q(mass, 400))

    def test_shift_curve_against_closed_form(self):
        rows = table(REF / "shift.csv")
        self.assertEqual([float(r["t"]) for r in rows], [i/4 for i in range(-48, 49)])
        with localcontext() as ctx:
            ctx.prec = 50
            e = Decimal(1).exp()
            previous = 1.
            for row in rows:
                # Write x = exp(t). The two logits are t and t-1.
                x = Decimal(row["t"]).exp()
                denominator = 2*x + 1 + e
                gate = (x+e) / denominator
                slope = x*(1-e) / denominator**2
                actual = float(row["sigmoid_gate"])
                self.assertTrue(.5 < actual < previous)
                self.assertLess(float(row["slope"]), 0)
                self.assertAlmostEqual(actual, float(gate), delta=1e-14)
                self.assertAlmostEqual(float(row["slope"]), float(slope), delta=1e-14)
                self.assertAlmostEqual(float(row["softmax_gate"]), float(e/(e+1)), delta=1e-14)
                previous = actual

    def test_protected_output_paths(self):
        with TemporaryDirectory() as folder:
            dest = Path(folder) / "comparison.json"
            dest.write_text('{"keep": true}\n')
            for name, args in [("check_math.py", [4, "--json", dest]),
                               ("experiments.py", ["--output", folder])]:
                with self.subTest(name=name):
                    with self.assertRaises(subprocess.CalledProcessError):
                        subprocess.run([sys.executable, str(CODE / name), *map(str, args)],
                                       capture_output=True, check=True)
                    self.assertEqual(dest.read_text(), '{"keep": true}\n')
                    self.assertEqual(list(Path(folder).iterdir()), [dest])


if __name__ == "__main__":
    unittest.main()
