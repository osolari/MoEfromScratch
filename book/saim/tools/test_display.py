"""Dependency-free tests for scientific display, separate from model tests."""
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
CH1, CH2, CH3 = (ROOT / ch / "01_main-chapter-code" for ch in ("ch01", "ch02", "ch03"))
sys.path.insert(0, str(CH1))
from moefs_display import sci, show_row
sys.path.pop(0)


class DisplayTests(unittest.TestCase):
    def test_same_in_each_chapter(self):
        self.assertEqual((CH1 / "moefs_display.py").read_bytes(),
                         (CH2 / "moefs_display.py").read_bytes())

    def test_dtype_and_precision(self):
        data = [[0, 2], [9 / 17, 8 / 17], True, 0.0, -1.3e-20]
        original = json.dumps(data)
        self.assertEqual(sci(data, 2),
                         "[[0, 2], [5.29e-01, 4.71e-01], True, 0.00e+00, -1.30e-20]")
        self.assertEqual(sci(4.440892098500626e-16, 2), "4.44e-16")
        self.assertEqual(sci(1.0, 1), "1.0e+00")
        self.assertEqual(json.dumps(data), original)

    def test_third_chapter(self):
        self.assertEqual((CH1 / "moefs_display.py").read_bytes(),
                         (CH3 / "moefs_display.py").read_bytes())

    def test_short_last_slice(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            show_row("x", [1., -2., 3., 0., 5.], 1)
        self.assertEqual(out.getvalue(), "x [0:4]  [1.0e+00, -2.0e+00, 3.0e+00, 0.0e+00]\n"
                                         "x [4:5]  [5.0e+00]\n")

    def test_reference_loss(self):
        history = json.loads((ROOT / "reference/ch02/metrics.json").read_text())["history"]
        self.assertEqual(sci(history[-1]["valid_nll"], 5), "3.01959e-01")
        self.assertNotEqual(sci(history[1]["train_nll"], 4), sci(history[1]["valid_nll"], 4))


if __name__ == "__main__":
    unittest.main()
