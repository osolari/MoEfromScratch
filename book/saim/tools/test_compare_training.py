"""Validate histories offline, including malformed and internally inconsistent rows."""
import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import compare_training as check

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reference" / "ch07" / "training.csv"


class HistoryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.new = Path(temp.name) / "trial.csv"
        with REFERENCE.open(newline="") as stream:
            self.rows = list(csv.DictReader(stream))

    def save(self, rows=None, header=check.FIELDS):
        with self.new.open("w", newline="") as stream:
            out = csv.DictWriter(stream, fieldnames=header)
            out.writeheader()
            out.writerows(self.rows if rows is None else rows)

    def test_order_is_not_identity(self):
        self.save(reversed(self.rows))
        errors = check.compare(REFERENCE, self.new)
        self.assertEqual(errors, dict.fromkeys(check.REAL, 0.))

    def test_missing_and_duplicate_states(self):
        for trial in (self.rows[1:], self.rows+[self.rows[0]]):
            self.save(trial)
            with self.assertRaises(ValueError):
                check.compare(REFERENCE, self.new)

    def test_bad_schema_and_ragged_rows(self):
        self.save(header=check.FIELDS+["lm"])
        with self.assertRaisesRegex(ValueError, "header"):
            check.load(self.new)
        for error in ("1,2,3", ",".join(["1"]*17)):
            self.save()
            with self.new.open("a") as stream:
                stream.write(error+"\n")
            with self.assertRaisesRegex(ValueError, "incomplete or extra fields"):
                check.load(self.new)

    def test_wrong_state_keys(self):
        for key, bad in (("step", "21"), ("run", "other"), ("split", "test")):
            with self.subTest(key=key):
                self.save([dict(self.rows[0], **{key: bad})] + self.rows[1:])
                with self.assertRaisesRegex(ValueError, "unexpected state"):
                    check.load(self.new)

    def test_nonfinite_and_nonintegral_values(self):
        for key, bad in (("max_abs", "nan"), ("lm", "inf"), ("aux", "-inf"),
                         ("dropped", "34.0"), ("empty", "-1"), ("step", "2.5")):
            with self.subTest(key=key):
                self.save([dict(self.rows[0], **{key: bad})]+self.rows[1:])
                with self.assertRaises(ValueError):
                    check.load(self.new)

    def test_quota_bounds(self):
        for count in (26, 200):
            self.rows[0]["dropped"] = str(count)
            self.save()
            with self.assertRaisesRegex(ValueError, "impossible drops"):
                check.load(self.new)

    def test_metrics_must_match_raw_counts_and_objective(self):
        for key, bad in (("peak", "1.4"), ("empty", "1"), ("m1", "89"),
                         ("z", "100"), ("total", "0.5"), ("entropy", "1.4"),
                         ("aux", "1.8")):
            with self.subTest(key=key):
                self.save([dict(self.rows[0], **{key: bad})] + self.rows[1:])
                with self.assertRaises(ValueError):
                    check.load(self.new)

    def test_initial_state_is_shared(self):
        self.rows[0]["entropy"] = "1.1"
        self.save()
        with self.assertRaisesRegex(ValueError, "initialization"):
            check.load(self.new)

    def test_even_plausible_count_changes_fail(self):
        self.rows[2]["dropped"] = "33"
        self.save()
        with self.assertRaisesRegex(ValueError, "dropped count differs"):
            check.compare(REFERENCE, self.new)

    def test_absolute_error_rule(self):
        start = float(self.rows[-1]["entropy"])
        self.rows[-1]["entropy"] = str(start+5e-10)
        self.save()
        actual = check.compare(REFERENCE, self.new)
        self.assertLess(abs(actual["entropy"] - 5e-10), 1e-15)
        self.rows[-1]["entropy"] = str(start+2e-9)
        self.save()
        with self.assertRaisesRegex(ValueError, "absolute error"):
            check.compare(REFERENCE, self.new)

    def test_command_line_exit_status_and_scientific_display(self):
        cmd = [sys.executable, str(ROOT/"tools/compare_training.py"),
               str(REFERENCE), str(self.new)]
        self.save()
        good = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertIn("126 records", good.stdout)
        self.assertIn("0.000e+00", good.stdout)
        self.save(self.rows[:-1])
        bad = subprocess.run(cmd, capture_output=True, text=True)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("incomplete history", bad.stderr)


if __name__ == "__main__":
    unittest.main()
