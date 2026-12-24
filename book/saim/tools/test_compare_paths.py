"""Negative controls for the files produced by the Chapter 5 runner."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from compare_paths import ROOT, compare


class Chapter5Reports(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.oracle = ROOT / "reference/ch06/decoder.csv"
        with self.oracle.open(newline="") as src:
            self.decoder = {}
            for row in csv.DictReader(src):
                if row["case"] in ("16", "8", "4"):
                    key = "full" if row["case"] == "16" else row["case"]
                    self.decoder[key] = {k: int(row[k]) for k in ("targets", "dropped", "empty")}
                    self.decoder[key].update(nll=float(row["nll"]), lost=float(row["lost"]))
        saved = (ROOT / "reference/ch05/comparison.json").read_text()
        self.tensor = json.loads(saved)
        (self.folder / "scalar.json").write_text(saved)

    def verify(self):
        (self.folder / "comparison.json").write_text(json.dumps(self.tensor))
        (self.folder / "decoder.json").write_text(json.dumps(self.decoder))
        return compare(self.folder, self.oracle)

    def test_roundoff(self):
        self.tensor["worked"][0]["entropy"] += 1e-14
        self.decoder["8"]["nll"] += 1e-10
        errors = self.verify()
        self.assertGreater(errors["routing_max_abs_error"], 0.)
        self.assertGreater(errors["decoder"]["8"]["nll"], 0.)

    def test_corrupted_routing_fields(self):
        row = self.tensor["sampled"][0]
        for key, bad in [("dropped", row["dropped"]+1), ("k", True),
                         ("loads", [4, 4, 4]), ("lost", row["lost"]+1e-12),
                         ("peak", float("nan")), ("entropy", False)]:
            with self.subTest(field=key):
                old, row[key] = row[key], bad
                with self.assertRaises(ValueError):
                    self.verify()
                row[key] = old
        del row["lost"]
        with self.assertRaises(ValueError):
            self.verify()

    def test_incomplete_or_duplicate_records(self):
        rows = self.tensor["worked"]
        last = rows.pop()
        with self.assertRaises(ValueError):
            self.verify()
        rows.append(rows[0])
        with self.assertRaises(ValueError):
            self.verify()
        rows[-1] = last
        (self.folder / "scalar.json").write_text('{"worked": [], "worked": []}')
        with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
            self.verify()

    def test_corrupted_decoder(self):
        row = self.decoder["4"]
        for key, bad in [("nll", row["nll"]+1e-8), ("lost", float("inf")),
                         ("empty", row["empty"]+1), ("targets", 10288.)]:
            with self.subTest(field=key):
                old, row[key] = row[key], bad
                with self.assertRaises(ValueError):
                    self.verify()
                row[key] = old
        row["loss"] = row.pop("nll")
        with self.assertRaises(ValueError):
            self.verify()
