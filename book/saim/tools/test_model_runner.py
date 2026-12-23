"""Chapter 10 orchestration tests. Subprocess results are simulated."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_chapter_02 as runner


ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "ch10/01_main-chapter-code"
REFERENCE = ROOT / "reference/ch10/runs.csv"


class Runner(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name).resolve() / "study with spaces"

    def simulate(self, stop=None):
        calls = []

        def execute(args, **options):
            self.assertEqual(options["cwd"], CODE)
            self.assertEqual(options["env"]["PYTHONPATH"], str(CODE))
            self.assertEqual(options["env"]["OMP_NUM_THREADS"], "1")
            if args[1] != "-m":
                self.assertTrue((CODE/args[1]).is_file(), args)
            calls.append(args[1:])
            rc = 5 if len(calls) == stop else 0
            return subprocess.CompletedProcess(args, rc, stdout="simulated\n")

        with patch.object(runner.subprocess, "run", execute), redirect_stdout(StringIO()):
            rc = runner.run(self.out, chapter=10)
        summary = json.loads((self.out/"summary.json").read_text())
        self.assertEqual(summary["chapter"], 10)
        self.assertEqual(summary["completed_steps"], len(calls))
        self.assertEqual(summary["total_steps"], 17)
        self.assertEqual(summary["status"], "PASS" if stop is None else "FAIL")
        self.assertEqual(rc, int(stop is not None))
        for record in summary["steps"]:
            self.assertEqual((self.out/record["log"]).read_text(), "simulated\n")
        return dict(zip((r["step"] for r in summary["steps"]), calls, strict=True))

    def test_outer_cli(self):
        self.assertIn("tools/run_chapter.py 10", (ROOT/"setup_env.sh").read_text())
        output = subprocess.check_output(
            [sys.executable, str(ROOT/"tools/run_chapter.py"), "--help"], text=True)
        self.assertIn("9,10,11,12}", output)

    def test_all_steps_and_independent_runs(self):
        calls = self.simulate()
        self.assertEqual(list(calls)[:4], ["environment", "listing_sync",
                                          "arithmetic", "experiments"])
        self.assertEqual([k for k in calls if k.startswith("step_")],
                         [f.stem for f in sorted(CODE.glob("step_*.py"))])
        self.assertEqual(list(calls)[-3:], ["exercise_solutions", "pytest", "compare_model"])
        oracle = str(self.out/"experiments"/"runs.csv")
        actual = str(self.out/"runs.csv")
        self.assertEqual(calls["compare_reference"][-2:], [str(REFERENCE), oracle])
        self.assertEqual(calls["step_06_compare"][-2:], ["--output", actual])
        self.assertEqual(calls["compare_model"][-2:], [oracle, actual])
        self.assertEqual(calls["plot_ch10"][-2:],
                         [str(self.out/"experiments"), str(self.out/"plots")])

    def test_checkpoint_is_loaded_by_another_process(self):
        calls = self.simulate()
        checkpoint = str(self.out/"smoke.pt")
        self.assertEqual(calls["train"], ["train.py", "--output", checkpoint])
        self.assertEqual(calls["sample"], ["sample.py", checkpoint])

    def test_dependency_failure(self):
        self.assertEqual(list(self.simulate(stop=1)), ["environment"])

    def test_bad_reference_stops_before_model(self):
        self.assertEqual(list(self.simulate(stop=5))[-1], "compare_reference")

    def test_bad_checkpoint_stops_before_pytest(self):
        self.assertEqual(list(self.simulate(stop=12))[-1], "sample")

    def test_failed_tests_stop_before_comparison(self):
        self.assertEqual(list(self.simulate(stop=16))[-1], "pytest")

    def test_mismatch_fails_the_run(self):
        self.assertEqual(list(self.simulate(stop=17))[-1], "compare_model")

    def test_existing_output_is_protected(self):
        self.out.mkdir()
        previous = self.out/"runs.csv"
        previous.write_text("earlier")
        with self.assertRaises(SystemExit):
            runner.run(self.out, chapter=10)
        self.assertEqual(previous.read_text(), "earlier")


if __name__ == "__main__":
    unittest.main()
