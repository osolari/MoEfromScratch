"""Offline tests of arithmetic, chapter routing and runner failure handling."""
import contextlib
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import run_chapter_02

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "ch03/01_main-chapter-code"


class OfflineChecks(unittest.TestCase):
    def test_hand_calculations(self):
        for i in range(1, 7):
            run = subprocess.run([sys.executable, str(CODE / "check_math.py"), str(i)],
                                 capture_output=True, text=True, check=True)
            expected = (ROOT / "latex_book_skeleton/shared/outputs/ch03" /
                        f"check_{i}.log").read_text()
            if i == 5:
                # The centered difference can vary slightly with libm rounding.
                self.assertLess(float(run.stdout.splitlines()[1].split()[-1]), 1e-9)
                actual, saved = run.stdout.splitlines(), expected.splitlines()
                self.assertLess(float(saved[1].split()[-1]), 1e-9)
                self.assertEqual(actual[:1] + actual[2:], saved[:1] + saved[2:])
            else:
                self.assertEqual(run.stdout, expected)

    def test_assertions_required(self):
        run = subprocess.run([sys.executable, "-O", str(CODE / "check_math.py")],
                             capture_output=True, text=True)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("Run without -O", run.stderr)
        self.assertEqual(run.stdout, "")

    def test_step_sweep(self):
        # The central difference converges on row 0. At a cutoff tie, 2h times
        # the difference instead converges to the jump in the first feature.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "slope.csv"
            subprocess.run([sys.executable, str(CODE / "check_math.py"), "5",
                            "--csv", str(path)], capture_output=True, check=True)
            with path.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 14)
        for power, row in enumerate(rows, 1):
            h = 10.**(-power)
            self.assertEqual(float(row["h"]), h)
            self.assertAlmostEqual(float(row["analytic"]), -0.0431961282920157)
            self.assertEqual(float(row["error"]),
                             abs(float(row["analytic"]) - float(row["central"])))
            self.assertAlmostEqual(2*h*float(row["across_tie"]), 0.3315722739797021,
                                   delta=0.05*h + 1e-14)
        self.assertLess(float(rows[4]["error"]), 1e-9)

    def test_exercises(self):
        run = subprocess.run([sys.executable, str(CODE / "exercise_solutions.py")],
                             capture_output=True, text=True, check=True)
        expected = ROOT / "latex_book_skeleton/shared/outputs/ch03/exercise_solutions.log"
        self.assertEqual(run.stdout, expected.read_text())
        self.assertEqual(run.stdout.count(" PASS"), 15)

    def test_chapter_paths_and_environment_failure(self):
        # Only exercise failure handling. No fake model results are generated.
        for chapter in [2, 3]:
            with tempfile.TemporaryDirectory() as tmp:
                with patch.object(run_chapter_02, "ROOT", Path(tmp)), \
                        patch.object(subprocess, "run") as proc, \
                        contextlib.redirect_stdout(io.StringIO()):
                    proc.return_value = subprocess.CompletedProcess([], 1, stdout="missing")
                    self.assertEqual(run_chapter_02.run(chapter=chapter), 1)
                    self.assertEqual(proc.call_count, 1)
                    folder = f"ch{chapter:02}"
                    self.assertEqual(proc.call_args.kwargs["cwd"],
                                     Path(tmp) / folder / "01_main-chapter-code")
                reports = list((Path(tmp)/"runs"/folder).glob("*/summary.json"))
                self.assertEqual(len(reports), 1)
                summary = json.loads(reports[0].read_text())
                self.assertEqual(summary["chapter"], chapter)
                self.assertEqual(summary["status"], "FAIL")
                self.assertEqual(summary["completed_steps"], 1)
                with self.assertRaises(SystemExit):
                    run_chapter_02.run(output_dir=reports[0].parent, chapter=chapter)


if __name__ == "__main__":
    unittest.main()
