"""Offline checks of the Chapter 11 reader data and the runner's commands."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import subprocess
import shutil
import run_chapter_02 as runner
from compare_study import check, check_manifest, close, metrics, sources


ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "ch11/01_main-chapter-code"
DATA = ROOT / "reference/ch11"


class Records(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest, cls.rows, cls.traces, cls.sweep = check(DATA)

    def test_data(self):
        self.assertEqual([len(self.rows), len(self.traces), len(self.sweep)], [1855,60,20])
        self.assertEqual(sum(r["targets"] for r in self.rows if r["split"]=="train"),35*2304)
        self.assertEqual(sum(r["targets"] for r in self.rows if r["split"]=="valid"),35*960)
        self.assertEqual(len(list((DATA/"states").glob("*.json.gz"))),35)

    def test_arm_pair(self):
        pairs = {}
        for r in self.rows:
            if r["split"]=="valid" and r["step"]==48:
                pairs[r["arm"],r["seed"]] = r
        for key,n in [("lm",2),("drop",5)]:
            self.assertEqual(sum(pairs["bias",s][key]<pairs["shared",s][key]
                                 for s in self.manifest["seeds"]),n)

    def test_demand_fixed(self):
        for s in self.manifest["seeds"]:
            rows = [r for r in self.sweep if r["seed"]==s]
            self.assertEqual(len(set(tuple(r["counts"]) for r in rows)),1)
            self.assertEqual(rows[-1]["rejected"],0)
            self.assertEqual(rows[-2]["empty"],0)

    def test_bad_mass(self):
        x = next(r for r in self.rows if r["arm"]=="bias")
        with self.assertRaisesRegex(ValueError,"Lost gate mass"):
            metrics(dict(x,lost=-1.),2)

    def test_nonfinite(self):
        for x in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                close([1.], [x])

    def test_manifest_checks_rate_and_input_digests(self):
        active = {a["name"]: dict(alpha=.2 if a["mode"]=="aux" else 0., gamma=0.)
                  for a in self.manifest["arms"]}
        m = dict(self.manifest,alpha=.2,gamma=0.,sources=sources(DATA),effective_rates=active)
        check_manifest(m,DATA)
        for edit in (dict(alpha=.1),dict(gamma=.01),dict(seeds=[17]*5),dict(quota=9)):
            with self.assertRaises(ValueError):
                check_manifest(dict(m,**edit),DATA)
        for key in ("source_sha256","input_sha256"):
            with self.assertRaisesRegex(ValueError,key):
                check_manifest(dict(m,sources=dict(m["sources"],**{key:{}})),DATA)

    def test_changed_auxiliary_weight(self):
        x = next(r for r in self.rows if r["arm"]=="aux")
        metrics(x,2,self.manifest["alpha"])
        with self.assertRaisesRegex(ValueError,"Objective"):
            metrics(x,2,.2)

    def test_invalid_and_reordered_quota_rows(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            for name in ("runs.jsonl","manifest.json","probes.jsonl"):
                shutil.copyfile(DATA/name,path/name)
            def apply(rows):
                (path/"capacity.jsonl").write_text("\n".join(map(json.dumps,rows)))
                return check(path)[-1]
            self.assertEqual(apply(reversed(self.sweep)), self.sweep)
            for changes in (dict(seed=83), dict(arm="shared"), dict(targets=48),
                            dict(step=36), dict(split="train"), dict(lm=0.,total=0.)):
                rows = list(self.sweep)
                rows[1] = dict(rows[1],**changes)
                with self.assertRaises(ValueError):
                    apply(rows)

    def test_duplicate_trace(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            for name in ("runs.jsonl","manifest.json","capacity.jsonl"):
                shutil.copyfile(DATA/name,path/name)
            vals = self.traces[1:]+self.traces[1:2]
            (path/"probes.jsonl").write_text("\n".join(map(json.dumps,vals)))
            with self.assertRaisesRegex(ValueError,"Duplicate trace"):
                check(path)


class Runner(unittest.TestCase):
    def simulate(self,stop=0):
        calls = []
        with TemporaryDirectory() as tmp:
            out = Path(tmp).resolve() / "model run"
            def execute(args, **opts):
                self.assertEqual(opts["cwd"],CODE)
                if args[1]!="-m":
                    self.assertTrue((CODE/args[1]).is_file())
                calls.append(args[1:])
                return subprocess.CompletedProcess(args,int(len(calls)==stop),stdout="simulated\n")
            with patch.object(runner.subprocess,"run",execute),redirect_stdout(StringIO()):
                rc = runner.run(out,chapter=11)
            self.assertEqual(rc,int(stop>0))
            saved = json.loads((out/"summary.json").read_text())
            self.assertEqual(saved["total_steps"],11)
            self.assertEqual(saved["completed_steps"],len(calls))
            return calls,out

    def test_full(self):
        calls,out = self.simulate()
        self.assertEqual(calls[3],["experiments.py","--output",str(out/"study")])
        self.assertEqual(calls[7],["experiments.py","--backend","torch","--output",str(out/"pytorch")])
        self.assertEqual(calls[8][-2:],[str(out/"study"),str(out/"pytorch")])
        self.assertEqual(calls[-1][:2],["-m","pytest"])

    def test_stop_on_bad_reference(self):
        calls,_ = self.simulate(5)
        self.assertEqual(len(calls),5)
        self.assertEqual(calls[-1][-2],str(DATA))
