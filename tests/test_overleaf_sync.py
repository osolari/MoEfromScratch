"""Exercise both sync directions using a disposable local Git server."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "latex_book_skeleton"
PROJECT = "0123456789abcdef01234567"


class OverleafSyncTest(unittest.TestCase):
    def test_round_trip(self):
        for tool in ("bash", "git", "rsync", "awk", "tar", "mktemp"):
            if not shutil.which(tool):
                self.skipTest(f"Missing {tool}")
        if not (shutil.which("timeout") or shutil.which("gtimeout")):
            self.skipTest("Missing timeout")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        # Never contact Overleaf or inherit the developer's Git configuration.
        env = {
            "PATH": os.environ["PATH"],
            "HOME": str(root),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_ALLOW_PROTOCOL": "file",
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": f"url.{root.as_uri()}/.insteadOf",
            "GIT_CONFIG_VALUE_0": "https://git@git.overleaf.com/",
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.invalid",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.invalid",
        }

        def run(cwd, *args, fails=False):
            result = subprocess.run(
                args,
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=30,
            )
            self.assertEqual(
                result.returncode != 0, fails, f"{args}: {result.stdout}{result.stderr}"
            )
            return result.stdout

        repo, remote, editor = root / "repo", root / PROJECT, root / "editor"
        run(root, "git", "init", "--bare", "-b", "main", remote)
        run(root, "git", "clone", remote, editor)
        (editor / "main.tex").write_text("original")
        run(editor, "git", "add", ".")
        run(editor, "git", "commit", "-m", "Seed project")
        run(editor, "git", "push", "origin", "main")

        run(root, "git", "init", repo)
        (repo / ".gitignore").write_text(".overleaf/\n")
        script = repo / "scripts/overleaf_sync.sh"
        script.parent.mkdir()
        shutil.copy(ROOT / "scripts/overleaf_sync.sh", script)
        book = repo / "book" / NAME
        (book / "figures/assets").mkdir(parents=True)
        shutil.copy(ROOT / "book" / NAME / ".overleafignore", book)
        (book.parent / "overleaf-projects.tsv").write_text(f"{NAME}\t{PROJECT}\t.\n")
        main = book / "main.tex"
        main.write_text("revised")
        figure = "figures/assets/example plot.pdf"
        (book / figure).write_bytes(b"plot")
        for local in ("chapter.md", "main.pdf", "phase7_audit_preview.pdf", "main.aux"):
            (book / local).write_text("local")
        run(repo, "git", "add", ".")
        run(repo, "git", "commit", "-m", "Book")

        def sync(command, *args, fails=False):
            return run(repo, script, command, NAME, *args, fails=fails)

        sync("init")
        self.assertIn(figure, sync("compare"))
        sync("push", "--dry-run")
        self.assertEqual(run(remote, "git", "show", "HEAD:main.tex"), "original")
        sync("push")
        self.assertEqual(run(remote, "git", "show", "HEAD:main.tex"), "revised")
        files = run(remote, "git", "ls-tree", "-r", "--name-only", "HEAD")
        self.assertCountEqual(files.splitlines(), ["main.tex", figure])
        head = run(remote, "git", "rev-parse", "HEAD")
        os.utime(main, (1000000000, 1000000000))
        self.assertNotIn("main.tex", sync("status"))
        sync("push")
        self.assertEqual(run(remote, "git", "rev-parse", "HEAD"), head)

        # A remote-only file must be reported in full and protected at the prompt.
        (book / figure).unlink()
        self.assertIn(figure, sync("compare"))
        self.assertIn(figure, sync("push", "--dry-run"))
        sync("push", fails=True)
        self.assertEqual(run(remote, "git", "rev-parse", "HEAD"), head)
        (book / figure).write_bytes(b"plot")

        run(editor, "git", "pull", "--ff-only", "origin", "main")
        (editor / "main.tex").write_text("reviewed")
        run(editor, "git", "rm", figure)
        run(editor, "git", "commit", "-am", "Review")
        run(editor, "git", "push", "origin", "main")
        sync("status")
        self.assertIn(figure, sync("compare"))
        sync("pull", "--dry-run")
        self.assertEqual(main.read_text(), "revised")
        sync("push", fails=True)  # A preview must leave upstream edits protected.
        main.write_text("draft")
        run(repo, "git", "add", main)
        sync("pull", fails=True)
        self.assertEqual(main.read_text(), "draft")
        run(repo, "git", "restore", "--source=HEAD", "--staged", "--worktree", main)
        sync("pull")
        self.assertEqual(main.read_text(), "reviewed")
        self.assertEqual((book / figure).read_bytes(), b"plot")
