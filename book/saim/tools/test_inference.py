"""Chapter 12 CLI and record checks. Only the runner's stage calls are simulated."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_chapter_02 as runner
from compare_inference import compare

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "ch12/01_main-chapter-code"
REF = ROOT / "reference/ch12"
TOOLS = ROOT / "tools"


def command(*args):
    return subprocess.run([sys.executable, "-S", *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True)


class InferenceRecords(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.copy = Path(tmp.name) / "candidate run"
        shutil.copytree(REF, self.copy)

    def edit(self, name, key, value):
        path = self.copy / (name+".json")
        data = json.loads(path.read_text())
        row = data
        for k in key[:-1]:
            row = row[k]
        row[key[-1]] = value
        path.write_text(json.dumps(data))

    def test_deterministic_only(self):
        (self.copy/"timings.json").unlink()
        q = command(TOOLS/"compare_inference.py", REF, self.copy)
        self.assertEqual(q.returncode, 0, q.stderr)
        self.assertIn("No candidate timing records", q.stdout)

    def test_changed_route_rejected(self):
        self.edit("study", ("events", 0, "routes", 0, "ids"), [3, 3])
        q = command(TOOLS/"compare_inference.py", REF, self.copy)
        self.assertNotEqual(q.returncode, 0)
        self.assertIn("Routes", q.stderr)
        self.assertNotIn("results matched", q.stdout)

    def test_changed_bias_rejected(self):
        self.edit("study", ("bias", "1", 0), 0.0)
        with self.assertRaises(ValueError):
            compare(REF, self.copy)

    def test_replay_missing_one_seed(self):
        self.edit("replay", ("crosscheck", 4, "seed"), 17)
        with self.assertRaisesRegex(ValueError, "Seeds"):
            compare(REF, self.copy)

    def test_training_replay_failed(self):
        self.edit("replay", ("train", "weights_match"), False)
        with self.assertRaisesRegex(ValueError, "Training replay"):
            compare(REF, self.copy)

    def test_negative_clock_rejected(self):
        self.edit("timings", ("cases", 1, "pairs", 0, "cache"), -1)
        with self.assertRaisesRegex(ValueError, "Clock records"):
            compare(REF, self.copy)

    def test_wrong_timing_summary_rejected(self):
        self.edit("timings", ("cases", 3, "summary", 2), 0.0)
        with self.assertRaisesRegex(ValueError, "Summary"):
            compare(REF, self.copy)


class InferenceCommands(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name).resolve() / "output with spaces"

    def test_endpoint_roundoff_only(self):
        # Isolate the reader's chapter-specific imports in a fresh process.
        q = command("-c", """
import sys
sys.path.insert(0, "ch12/01_main-chapter-code")
from experiments import verify_endpoint

def state(x, *, key="w", bias=0.1):
    return {key: [[x]]}, {1: [bias]}

saved = state(1.)
assert verify_endpoint(state(1. + 1e-15), saved) > 0
for bad in (state(1. + 1e-10), state(float("nan")), state(1., key="v"),
            state(1., bias=.100000000000001), ({"w": [[1., 1.]]}, saved[1])):
    try:
        verify_endpoint(bad, saved)
    except ValueError:
        continue
    raise AssertionError(bad)
""")
        self.assertEqual(q.returncode, 0, q.stderr)

    def test_help_and_bad_chapter(self):
        q = command(TOOLS/"run_chapter.py", "--help")
        self.assertEqual(q.returncode, 0)
        self.assertIn("11,12}", q.stdout)
        self.assertEqual(command(TOOLS/"run_chapter.py", "13").returncode, 2)

    def test_invalid_section(self):
        q = command(CODE/"check_math.py", "7")
        self.assertEqual(q.returncode, 2)
        self.assertIn("invalid choice", q.stderr)

    def test_no_overwrite(self):
        self.out.mkdir()
        keep = self.out/"existing.txt"
        keep.write_text("keep")
        for args in ((TOOLS/"run_chapter.py", "12", "--output-dir"),
                     (CODE/"experiments.py", "--output")):
            q = command(*args, self.out)
            self.assertNotEqual(q.returncode, 0)
            self.assertEqual(list(self.out.iterdir()), [keep])
            self.assertEqual(keep.read_text(), "keep")

    def simulate(self, stop=None):
        calls = []

        def execute(args, **opts):
            self.assertEqual(opts["cwd"], CODE)
            self.assertEqual(opts["env"]["PYTHONPATH"], str(CODE))
            if args[1] != "-m":
                self.assertTrue((CODE/args[1]).is_file(), args)
            calls.append(args[1:])
            return subprocess.CompletedProcess(args, int(stop == len(calls)), stdout="simulated\n")

        with patch.object(runner.subprocess, "run", execute), redirect_stdout(StringIO()):
            rc = runner.run(self.out, chapter=12)
        data = json.loads((self.out/"summary.json").read_text())
        self.assertEqual(rc, int(stop is not None))
        self.assertEqual(data["chapter"], 12)
        self.assertEqual(data["total_steps"], 9)
        self.assertEqual(data["completed_steps"], len(calls))
        self.assertEqual(data["status"], "PASS" if stop is None else "FAIL")
        return dict(zip((row["step"] for row in data["steps"]), calls, strict=True))

    def test_all_stages(self):
        calls = self.simulate()
        self.assertEqual(list(calls), ["environment", "listing_sync", "arithmetic",
                                       "experiments", "compare_reference", "plots",
                                       "pytorch", "exercise_solutions", "pytest"])
        trial = str(self.out/"inference")
        self.assertEqual(calls["experiments"], ["experiments.py", "--output", trial])
        self.assertEqual(calls["compare_reference"][-2:], [str(REF), trial])
        self.assertEqual(calls["plots"][-2:], [trial, str(self.out/"plots")])
        self.assertEqual(calls["pytorch"], ["torch_check.py", "--json", str(self.out/"pytorch.json")])

    def test_reference_failure_stops_before_plots(self):
        self.assertEqual(list(self.simulate(5))[-1], "compare_reference")

    def test_tensor_failure_is_reported(self):
        self.assertEqual(list(self.simulate(7))[-1], "pytorch")


if __name__ == "__main__":
    unittest.main()
