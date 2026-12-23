"""Exercise the Chapter 7 runner without pretending to execute PyTorch."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_chapter_02 as runner


class RunnerTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name).resolve()/"run with spaces"

    def simulate(self, stop=None):
        calls = []

        def command(args, **options):
            self.assertEqual(Path(options["cwd"]), runner.ROOT/"ch07"/"01_main-chapter-code")
            self.assertEqual(options["env"]["OMP_NUM_THREADS"], "1")
            if args[1] != "-m":
                self.assertTrue((Path(options["cwd"])/args[1]).is_file(), args)
            calls.append(args[1:])
            code = 17 if len(calls) == stop else 0
            return CompletedProcess(args=args, returncode=code, stdout="simulated stage\n")

        with redirect_stdout(StringIO()), patch.object(runner.subprocess, "run", command):
            result = runner.run(self.out, chapter=7)
        summary = json.loads((self.out/"summary.json").read_text())
        self.assertEqual(summary["chapter"], 7)
        self.assertEqual(summary["completed_steps"], len(calls))
        for step in summary["steps"]:
            self.assertEqual((self.out/step["log"]).read_text(), "simulated stage\n")
        return result, summary, dict(zip([s["step"] for s in summary["steps"]], calls))

    def test_training_and_independent_records_are_separate(self):
        status, report, calls = self.simulate()
        self.assertEqual(status, 0)
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(len(calls), report["total_steps"])
        self.assertEqual(list(calls)[:2], ["environment", "listing_sync"])
        self.assertIn("--check", calls["audit_training"])
        self.assertEqual(sum(k.startswith("step_") for k in calls), 6)
        self.assertIn("exercise_solutions", calls)
        self.assertIn("pytest", calls["pytest"])
        arithmetic = str(self.out/"experiments"/"training.csv")
        live = str(self.out/"training.csv")
        self.assertEqual(calls["audit_training"][-1], arithmetic)
        self.assertEqual(calls["step_06_compare"][-1], live)
        self.assertEqual(calls["compare_reference"][-1], arithmetic)
        self.assertEqual(calls["compare_training"][-2:], [arithmetic, live])
        self.assertEqual(calls["plot_pytorch"][-2:], ["--training", live])
        self.assertNotEqual(calls["plot_ch07"][-1], calls["plot_pytorch"][-3])

    def test_failed_environment_stops_before_writing_claims(self):
        status, report, calls = self.simulate(stop=1)
        self.assertEqual(status, 1)
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(list(calls), ["environment"])
        self.assertFalse((self.out/"training.csv").exists())

    def test_failed_checkpoint_match_stops_before_live_training(self):
        status, report, calls = self.simulate(stop=6)
        self.assertEqual(status, 1)
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["steps"][-1]["step"], "compare_reference")
        self.assertNotIn("step_06_compare", calls)

    def test_refuse_to_replace_a_previous_run(self):
        self.out.mkdir()
        existing = self.out/"training.csv"
        existing.write_text("keep me")
        with self.assertRaises(SystemExit):
            runner.run(self.out, chapter=7)
        self.assertEqual(existing.read_text(), "keep me")


if __name__ == "__main__":
    unittest.main()
