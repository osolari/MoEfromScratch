"""Offline tests of the Bash installer. Conda and its package downloads are simulated."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]

FAKE_CONDA = r"""#!/usr/bin/env bash
set -eu
[[ "$PWD" == "$PROJECT" ]]
printf '%s\n' "$*" >> "$LOG"
case "$*" in
    'info --base') echo "$BASE" ;;
    'info --json') echo "$INFO" ;;
    'create --yes --name moefs '*)
        mkdir -p "$BASE/envs/moefs/conda-meta"
        touch "$BASE/envs/moefs/conda-meta/history" ;;
    'run --no-capture-output --name moefs python -I '*)
        [[ -f "$BASE/envs/moefs/conda-meta/history" ]]
        if [[ "$*" == *find_spec* && ! -f "$BASE/linked" ]]; then exit 1; fi
        if [[ "$*" == *--editable* ]]; then touch "$BASE/linked"; fi
        if [[ -n ${FAIL_AT:-} && "$*" == *"$FAIL_AT"* ]]; then exit 17; fi ;;
    *) exit 99 ;;
esac
"""


class InstallerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cwd = Path(temp.name).resolve()
        self.project = self.cwd / "book files"
        for filename in ("setup_env.sh", "pyproject.toml", "book/saim/setup_env.sh",
                         "book/saim/requirements.txt", "book/saim/requirements-review.txt",
                         "book/saim/ch01/01_main-chapter-code/requirements.txt",
                         "book/saim/tools/check_environment.py"):
            target = self.project / filename
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy2(ROOT / filename, target)
        base = self.cwd / "conda base"
        bindir = base / "bin"
        bindir.mkdir(parents=True)
        (bindir / "python").symlink_to(sys.executable)
        self.prefix = base / "envs/moefs"
        self.log = self.cwd / "commands.log"
        conda = bindir / "conda"
        conda.write_text(FAKE_CONDA)
        uname = bindir / "uname"
        uname.write_text('#!/bin/sh\necho "$TEST_OS"\n')
        for tool in (conda, uname):
            tool.chmod(0o755)
        self.env = dict(os.environ, CONDA_EXE=str(conda), BASE=str(base),
                        INFO=json.dumps({"envs_dirs": [str(base / "envs")]}),
                        PROJECT=str(self.project), LOG=str(self.log),
                        TEST_OS="Linux", FAIL_AT="",
                        PATH=f"{bindir}{os.pathsep}{os.environ['PATH']}")

    def invoke(self, script="setup_env.sh", **changes):
        return subprocess.run(["bash", str(self.project / script)],
                              env={**self.env, **changes}, cwd=self.cwd,
                              capture_output=True, text=True, timeout=20)

    def test_fresh_install_and_reuse_from_another_directory(self):
        first = self.invoke()
        self.assertEqual(first.returncode, 0, first.stderr)
        second = self.invoke(script="book/saim/setup_env.sh")
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertIn("Reusing", second.stdout)
        self.assertIn("conda activate moefs", second.stdout)
        commands = [line.strip() for line in second.stdout.splitlines()]
        for chapter in range(1, 13):
            self.assertIn(f"python book/saim/tools/run_chapter.py {chapter}", commands)
        log = self.log.read_text()
        self.assertEqual(log.count("create --yes --name moefs "), 1)
        self.assertIn("python=3.12 pip", log)
        self.assertEqual(log.count("torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu"), 2)
        self.assertLess(log.index("torch=="), log.index("-r book/saim/requirements.txt"))
        self.assertEqual(log.count("-r book/saim/requirements.txt -r book/saim/requirements-review.txt"), 2)
        self.assertEqual(log.count("--editable ."), 1)
        self.assertEqual(log.count("-m pip check"), 2)
        self.assertEqual(log.count("tools/check_environment.py"), 2)

    def test_macos_uses_default_wheel(self):
        result = self.invoke(TEST_OS="Darwin")
        self.assertEqual(result.returncode, 0, result.stderr)
        log = self.log.read_text()
        self.assertNotIn("--index-url", log)
        self.assertIn("-r book/saim/requirements.txt", log)

    def test_missing_conda(self):
        result = self.invoke(CONDA_EXE=str(self.cwd / "missing"))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Install Conda", result.stderr)

    def test_unrelated_directory_is_preserved(self):
        self.prefix.mkdir(parents=True)
        result = self.invoke()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Refusing to overwrite", result.stderr)
        self.assertNotIn("create", self.log.read_text())

    def test_failed_environment_discovery_cannot_trigger_creation(self):
        result = self.invoke(INFO="{}")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("create", self.log.read_text())

    def test_failures_stop_the_script(self):
        for step in ("-I -c ", "-m pip install", "-m pip check", "tools/check_environment.py"):
            with self.subTest(step=step):
                result = self.invoke(FAIL_AT=step)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(step, self.log.read_text().splitlines()[-1])
                self.assertNotIn("Ready.", result.stdout)


if __name__ == "__main__":
    unittest.main()
