"""Check independent router arithmetic and measured records with the standard library."""
from collections import Counter
import csv
from importlib.util import module_from_spec, spec_from_file_location
from math import exp, fsum, log
from pathlib import Path
import sys
import unittest

import audit_training as audit
from compare_training import load

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "ch07" / "01_main-chapter-code"
REF = ROOT / "reference" / "ch07"
sys.path.insert(0, str(SRC))
try:
    spec = spec_from_file_location("seven_math", SRC/"check_math.py")
    chapter = module_from_spec(spec)
    spec.loader.exec_module(chapter)
finally:
    sys.path.pop(0)


def rows(name):
    with (REF/name).open(newline="") as stream:
        return list(csv.DictReader(stream))


class ScalarGateTests(unittest.TestCase):
    def test_tiny_and_zero_selected_mass(self):
        # Large negative values occur in both selected and unselected slots.
        for v in (-709., -740., -1000.):
            logits = [v, v-1, -1200.]
            scores = [audit.sigmoid(x) for x in logits]
            self.assertEqual(scores[1:], [0., 0.])
            gate = audit.selected_weights(logits, scores, [0, 1], require_mass=False)
            self.assertAlmostEqual(gate[0], 1 / (1 + exp(-1)))
            self.assertEqual(fsum(gate), 1.)
            if v < -709.:
                with self.assertRaisesRegex(ValueError, 'sum'):
                    audit.selected_weights(logits, scores, [0, 1], require_mass=True)
            else:
                selected = audit.selected_weights(logits, scores, [1, 0], require_mass=True)
                self.assertEqual(selected, gate[::-1])


class ArithmeticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = audit.weights()
        cls.train, cls.valid = audit.prepare(cls.w)
        cls.history = load(REF/"training.csv")

    def test_equal_values_can_hide_different_assignments(self):
        counts, _, balanced = chapter.fields(chapter.ROTATE)
        tied_counts, _, tied = chapter.fields([[0.]*4]*4)
        self.assertEqual(counts, [2]*4)
        self.assertEqual(tied_counts, [4, 4, 0, 0])
        self.assertAlmostEqual(balanced, tied)
        self.assertAlmostEqual(chapter.fields(chapter.REPEAT)[2], 1.5)

    def test_stable_softmax_under_extreme_shifts(self):
        x = [log(k) for k in (4, 2, 1, 1)]
        for shift in (-1000., 0., 1000.):
            p, h = audit.softmax([t+shift for t in x])
            self.assertAlmostEqual(h, log(8)+shift, places=12)
            for v, target in zip(p, [.5, .25, .125, .125], strict=True):
                self.assertAlmostEqual(v, target, places=12)

    def test_entire_shift_sweep_against_closed_form(self):
        values = rows("shift.csv")
        self.assertEqual(len(values), 65)
        for i, r in enumerate(values):
            shift = (i-32)/8
            self.assertEqual(float(r["shift"]), shift)
            self.assertAlmostEqual(float(r["p0"]), .5)
            self.assertAlmostEqual(float(r["aux"]), 1.5)
            self.assertAlmostEqual(float(r["z"]), shift*shift)
            self.assertAlmostEqual(float(r["gate0"]),
                                   (4+exp(shift))/(6+2*exp(shift)))

    def test_switch_record_isolates_two_positions(self):
        trial = rows("switch.csv")
        keys = [(int(r["window"]), int(r["position"])) for r in trial]
        self.assertEqual(keys, [(w,t) for w in range(8) for t in range(16)])
        changed_ids = [k for k,r in zip(keys, trial) if int(r["ids_changed"])]
        served = [k for k,r in zip(keys, trial) if int(r["served_changed"])]
        self.assertEqual(changed_ids, [(1,4)])
        self.assertEqual(served, [(1,4), (1,12)])
        old = self.history["balance", 10, "train"]
        new = self.history["balance", 11, "train"]
        self.assertEqual(old["dropped"]-new["dropped"], 1)
        fixed = fsum(float(r["fixed"]) for r in trial)/128
        after = fsum(float(r["actual"]) for r in trial)/128
        self.assertAlmostEqual(after, new["lm"], places=13)
        self.assertLess(fixed, old["lm"])
        self.assertGreater(after, old["lm"])

    def test_independent_window_counters(self):
        for panel in (self.train, self.valid):
            self.assertEqual([r[0] for r in panel], list(range(16))*8)
            record, _, decisions = audit.evaluate(audit.initial(), panel, self.w, .1, .01)
            total = Counter()
            dropped = 0
            for n, (ids, factors) in enumerate(decisions):
                if n%16 == 0:
                    local = Counter()
                for e, scale in zip(ids, factors, strict=True):
                    expected = (e+1)/2 if local[e] < 8 else 0.
                    self.assertEqual(scale, expected)
                    dropped += int(scale == 0.)
                    local[e] += 1
                    total[e] += 1
            self.assertEqual(dropped, record["dropped"])
            self.assertEqual([total[i] for i in range(4)],
                             [record[f"m{i}"] for i in range(4)])

    def test_final_normalization_directional_derivative(self):
        _, u, _, f, y = self.train[17]
        h = 1e-5
        for scale in (0., .5, 1., 2.):
            _, g = audit.prediction(u, f, scale, y, self.w, True)
            left, right = [audit.prediction(u, f, scale+s*h, y, self.w, False)[0]
                           for s in (-1, 1)]
            self.assertLess(abs((right-left)/(2*h)-g), 1e-8)

    def test_separate_objectives_pass_centered_differences(self):
        h = 1e-6
        for alpha, beta in [(0., 0.), (.1, 0.), (0., .01), (.1, .01)]:
            w = audit.initial()
            _, grad, before = audit.evaluate(w, self.train, self.w, alpha, beta)
            for e, j in ((0, 0), (1, 31), (2, 12), (3, 1)):
                original = w[e][j]
                values = []
                for sign in (-1, 1):
                    w[e][j] = original + sign*h
                    r, _, choices = audit.evaluate(w, self.train, self.w, alpha, beta, False)
                    self.assertEqual(before, choices)
                    values.append(r["total"])
                w[e][j] = original
                self.assertLess(abs((values[1]-values[0])/(2*h)-grad[e][j]), 1e-8)

    def test_first_update_uses_only_the_training_batch(self):
        initial = audit.initial()
        for run,(alpha,beta) in audit.ARMS.items():
            _, gradient, _ = audit.evaluate(initial, self.train, self.w, alpha, beta)
            updated = [[v-.1*g for v,g in zip(line,row)]
                       for line,row in zip(initial,gradient)]
            for split,panel in [("train", self.train), ("valid", self.valid)]:
                actual, _, _ = audit.evaluate(updated, panel, self.w, alpha, beta, False)
                ref = self.history[run, 1, split]
                for name,v in actual.items():
                    self.assertAlmostEqual(v, ref[name], places=12)

    def test_paired_endpoints(self):
        base = self.history["task", 20, "valid"]
        both = self.history["both", 20, "valid"]
        self.assertEqual(base["dropped"]-both["dropped"], 2)
        self.assertAlmostEqual(both["lm"]-base["lm"], 7.09574421351e-4, places=12)


if __name__ == "__main__":
    unittest.main()
