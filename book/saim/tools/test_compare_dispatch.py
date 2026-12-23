"""Offline checks for the Chapter 6 report comparison with simulated model records."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from compare_dispatch import compare


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        self.csv = folder / "audit.csv"
        self.report = folder / "simulation.json"
        ref = Path(__file__).resolve().parents[1] / "reference/ch06/decoder.csv"
        self.csv.write_bytes(ref.read_bytes())
        self.sample = {}
        with ref.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["case"] in {"4", "8", "16"}:
                    key = "full" if row["case"] == "16" else row["case"]
                    record = {k: int(row[k]) for k in ("targets", "dropped", "partial", "empty")}
                    record.update(lost=float(row["lost"]), nll=float(row["nll"]), max_abs_error=0.)
                    self.sample[key] = record

    def verify(self):
        self.report.write_text(json.dumps(self.sample))
        return compare(self.csv, self.report)

    def test_all_three_capacities_and_roundoff(self):
        self.sample["full"]["nll"] += 1e-12
        self.sample["4"]["max_abs_error"] = 1e-10
        errors = self.verify()
        self.assertEqual(set(errors), {"4", "8", "full"})
        self.assertAlmostEqual(errors["full"]["nll"], 1e-12, places=14)

    def test_counts_must_match_exactly(self):
        for key in ("full", "8", "4"):
            for field in ("targets", "dropped", "partial", "empty"):
                with self.subTest(case=key, field=field):
                    self.sample[key][field] += 1
                    with self.assertRaises(ValueError):
                        self.verify()
                    self.sample[key][field] -= 1

    def test_floating_errors_and_invalid_values(self):
        for field in ("lost", "nll", "max_abs_error"):
            previous = self.sample["4"][field]
            for value in (previous+1e-8, float("nan"), float("inf"), False):
                with self.subTest(field=field, value=value):
                    self.sample["4"][field] = value
                    with self.assertRaises(ValueError):
                        self.verify()
            self.sample["4"][field] = previous

    def test_all_model_cases_required(self):
        del self.sample["full"]
        with self.assertRaises(ValueError):
            self.verify()

    def test_missing_and_duplicate_csv_cases(self):
        original = self.csv.read_text().splitlines(keepends=True)
        for lines in (original[:-1], original + [original[-1]]):
            self.csv.write_text("".join(lines))
            with self.assertRaises(ValueError):
                self.verify()

    def test_independent_logit_error_bound(self):
        rows = self.csv.read_text().splitlines()
        rows[-1] = rows[-1].rsplit(",", 1)[0] + ",2e-10"
        self.csv.write_text("\n".join(rows))
        with self.assertRaises(ValueError):
            self.verify()
