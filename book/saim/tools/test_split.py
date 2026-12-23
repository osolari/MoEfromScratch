"""Chapter 8 replay, arithmetic, malformed records and runner control flow."""
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from math import fsum
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from compare_split import FIELDS, compare, effect, influence, load
import run_chapter_02 as runner

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT/"ch08"/"01_main-chapter-code"
REF = ROOT/"reference"/"ch08"
PATH = REF/"decoder.csv"


def matrix(path):
    with path.open(newline="") as stream:
        return list(csv.reader(stream))


class Arithmetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load(PATH)

    def test_new_arithmetic_matches_all_recorded_tables(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)/"fresh run"
            subprocess.run([sys.executable, "-S", "experiments.py", "--output", str(out)],
                           cwd=CODE, stdout=subprocess.PIPE, check=True)
            self.assertLessEqual(compare(PATH, out/"decoder.csv"), 1e-9)
            for file, count in [("shuffle.csv",1000),("sweep.csv",17)]:
                saved, fresh = matrix(REF/file), matrix(out/file)
                self.assertEqual(saved[0],fresh[0])
                self.assertEqual(len(fresh),count+1)
                for a,b in zip(saved[1:],fresh[1:],strict=True):
                    self.assertEqual(float(a[0]),float(b[0]))
                    self.assertAlmostEqual(float(a[1]),float(b[1]),places=12)

    def test_explicit_bank_replay_checks_reflection_and_all_seven_losses(self):
        result = json.loads(subprocess.check_output(
            [sys.executable, "-S", "tests/check_explicit_bank.py"], cwd=CODE))
        self.assertEqual((result["targets"], result["requests"]), (128,256))
        self.assertEqual(set(result["largest_loss_errors"]), set(FIELDS[6:]))
        self.assertLess(max(result["largest_loss_errors"].values()), 1e-10)
        self.assertLess(result["largest_midpoint_error"], 1e-10)
        self.assertLess(result["largest_reconstruction_error"], 1e-10)
        self.assertLess(result["largest_gate_error"], 1e-10)

    def test_reader_transcripts(self):
        out = ROOT/"latex_book_skeleton"/"shared"/"outputs"/"ch08"
        actual = subprocess.check_output([sys.executable,"-S","check_math.py"],
                                         cwd=CODE, text=True)
        expected = "".join((out/f"check_{i}.log").read_text() for i in range(1,7))
        self.assertEqual(actual,expected)

    def test_whole_panel_conditional_distributions(self):
        groups = [[0]*4 for _ in range(3)]
        for r in self.rows:
            for k in ("first","second"):
                groups[r["category"]][r[k]] += 1
        self.assertEqual(groups,[[1,26,2,25],[17,22,34,5],[23,39,41,21]])
        marginal = [sum(col)/256 for col in zip(*groups)]
        weighted = fsum(sum(g)/256 * .5 * fsum(abs(x/sum(g)-m)
                         for x,m in zip(g,marginal)) for g in groups)
        data = matrix(REF/"shuffle.csv")[1:]
        self.assertEqual([int(i) for i,_ in data],list(range(1000)))
        self.assertAlmostEqual(float(data[0][1]),weighted,places=13)
        self.assertEqual(sum(float(x)>=weighted for _,x in data[1:]),0)

    def test_gate_sweep_hits_three_actual_predictions(self):
        rows = matrix(REF/"sweep.csv")[1:]
        self.assertEqual([float(t) for t,_ in rows],[k/8 for k in range(-8,9)])
        for i,key in [(0,"swapped"),(8,"equal"),(16,"both")]:
            self.assertAlmostEqual(float(rows[i][1]),fsum(r[key] for r in self.rows)/128,
                                   places=13)
        self.assertLess(max(abs(r["baseline"]-r["equal"]) for r in self.rows),1e-10)

    def test_leave_one_window_out_identity_and_sign_change(self):
        total = effect(self.rows)
        self.assertGreater(total,0)
        parts = influence(self.rows)
        self.assertEqual(len(parts),8)
        for window,(local,omitted) in enumerate(parts):
            chunk = self.rows[16*window:16*(window+1)]
            self.assertAlmostEqual(local,effect(chunk),places=14)
            self.assertAlmostEqual((local+7*omitted)/8,total,places=14)
        self.assertEqual([i for i,(_,v) in enumerate(parts) if v<0],[6])

    def test_empty_effect_is_undefined(self):
        with self.assertRaises(ValueError):
            effect([])


class RecordErrors(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"candidate.csv"
        self.rows = matrix(PATH)

    def write(self,rows):
        with self.path.open("w",newline="") as stream:
            csv.writer(stream).writerows(rows)
        return self.path

    def change(self,name,value):
        rows = [r.copy() for r in self.rows]
        rows[1][FIELDS.index(name)] = str(value)
        return self.write(rows)

    def test_wrong_schema(self):
        for heading in [FIELDS[:-1], FIELDS+["extra"], list(reversed(FIELDS))]:
            with self.subTest(heading=heading), self.assertRaises(ValueError):
                load(self.write([heading,*self.rows[1:]]))

    def test_bad_field_count(self):
        for row in [self.rows[1][:-1], self.rows[1]+["0"]]:
            with self.assertRaises(ValueError):
                load(self.write([FIELDS,row,*self.rows[2:]]))

    def test_truncation_duplicate_and_reordered_records(self):
        for records in [self.rows[:-1],self.rows+[self.rows[-1]],
                        [FIELDS,self.rows[2],self.rows[1],*self.rows[3:]]]:
            with self.assertRaises(ValueError):
                load(self.write(records))

    def test_invalid_coordinates_or_category(self):
        for key,bad in [("window",1),("position",16),("category",-1),("category",3)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                load(self.change(key,bad))

    def test_ids_out_of_range_or_in_same_half(self):
        for key,bad in [("first",-1),("second",4),("second",0),("second",1)]:
            with self.subTest(key=key,bad=bad), self.assertRaises(ValueError):
                load(self.change(key,bad))

    def test_invalid_losses_and_gates(self):
        for key in FIELDS[5:]:
            for bad in ["inf","-inf","nan","-0.5"]:
                with self.subTest(key=key,bad=bad), self.assertRaises(ValueError):
                    load(self.change(key,bad))
        for value in [.49,1.]:
            with self.assertRaises(ValueError):
                load(self.change("gate",value))

    def test_lost_dense_control(self):
        with self.assertRaisesRegex(ValueError,"recover"):
            load(self.change("equal",1.))

    def test_plausible_but_incorrect_records_fail_comparison(self):
        for key,value in [("category",2),("first",0),("second",3),
                          ("gate",.7),("both",.5),("swapped",.5),
                          ("routed",.5),("shared",.5),("neither",.5)]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError,key):
                compare(PATH,self.change(key,value))

    def test_absolute_tolerance_and_integer_keys(self):
        original = float(self.rows[1][FIELDS.index("gate")])
        self.assertLess(compare(PATH,self.change("gate",original+5e-10)),1e-9)
        with self.assertRaises(ValueError):
            compare(PATH,self.change("gate",original+2e-9))
        with self.assertRaises(ValueError):
            load(self.change("first",1.0))


class Runner(unittest.TestCase):
    """Simulate stage exit codes, never the tensor calculation."""
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name).resolve()/"run with spaces"

    def simulate(self, stop=None):
        calls = []
        def invoke(args,**options):
            self.assertEqual(options["cwd"],CODE)
            self.assertEqual(options["env"]["PYTHONPATH"],str(CODE))
            self.assertEqual(options["env"]["OMP_NUM_THREADS"],"1")
            if args[1]!="-m":
                self.assertTrue((CODE/args[1]).is_file(), args)
            calls.append(args[1:])
            return subprocess.CompletedProcess(args,13 if len(calls)==stop else 0,
                                               stdout="mocked subprocess\n")
        with patch.object(runner.subprocess,"run",invoke), redirect_stdout(StringIO()):
            status = runner.run(self.out,chapter=8)
        summary = json.loads((self.out/"summary.json").read_text())
        self.assertEqual(summary["completed_steps"],len(calls))
        self.assertEqual(summary["chapter"],8)
        for step in summary["steps"]:
            self.assertEqual((self.out/step["log"]).read_text(),"mocked subprocess\n")
        return status,summary,dict(zip([s["step"] for s in summary["steps"]],calls))

    def test_separate_inputs_and_plots(self):
        status,report,calls = self.simulate()
        self.assertEqual(status,0)
        self.assertEqual(report["status"],"PASS")
        self.assertEqual(len(calls),report["total_steps"])
        self.assertEqual(list(calls)[:4],["environment","listing_sync","arithmetic","explicit_bank"])
        self.assertEqual(sum(k.startswith("step_") for k in calls),6)
        self.assertIn("pytest",calls["pytest"])
        self.assertEqual(list(calls)[-2:],["compare_split","plot_pytorch"])
        oracle = str(self.out/"experiments"/"decoder.csv")
        tensor = str(self.out/"decoder.csv")
        self.assertEqual(calls["compare_reference"][-2:],[str(PATH),oracle])
        self.assertEqual(calls["step_06_split_decoder"][-1],tensor)
        self.assertEqual(calls["compare_split"][-2:],[oracle,tensor])
        self.assertEqual(calls["plot_pytorch"][-2:],["--decoder",tensor])
        self.assertNotEqual(calls["plot_ch08"][-1],calls["plot_pytorch"][-3])

    def test_environment_failure_stops_all_other_steps(self):
        status,report,calls = self.simulate(stop=1)
        self.assertEqual((status,report["status"]),(1,"FAIL"))
        self.assertEqual(list(calls),["environment"])

    def test_mismatched_arithmetic_stops_before_model(self):
        status,report,calls = self.simulate(stop=6)
        self.assertEqual((status,report["status"]),(1,"FAIL"))
        self.assertEqual(list(calls)[-1],"compare_reference")
        self.assertNotIn("step_01_shared",calls)

    def test_mismatched_model_cannot_generate_second_plot_set(self):
        status,report,calls = self.simulate(stop=16)
        self.assertEqual((status,report["status"]),(1,"FAIL"))
        self.assertEqual(list(calls)[-1],"compare_split")
        self.assertNotIn("plot_pytorch",calls)

    def test_existing_records_are_not_overwritten(self):
        self.out.mkdir()
        old = self.out/"decoder.csv"
        old.write_text("keep")
        with self.assertRaises(SystemExit):
            runner.run(self.out,chapter=8)
        self.assertEqual(old.read_text(),"keep")

    def test_chapter_available_from_setup_and_cli(self):
        self.assertIn("tools/run_chapter.py 8",(ROOT/"setup_env.sh").read_text())
        help_text = subprocess.check_output(
            [sys.executable,str(ROOT/"tools/run_chapter.py"),"--help"],text=True)
        self.assertIn("7,8,",help_text)


if __name__ == "__main__":
    unittest.main()
