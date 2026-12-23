"""Exercise the real SAIM safeguards and transport with local test files only."""

from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_book as release
import publication


def test_candidate():
    candidate = release.preflight()
    assert sum(name.endswith(".log") for name in candidate) == 96
    assert sum(name.endswith(".py") for name in candidate) == 72
    assert {"main.tex", "schematics.tex", "saim-book.sty", "latexmkrc"} <= candidate.keys()
    assert "authoring/BOOK_PARAMETERS.json" not in candidate


def test_reject_old_root(monkeypatch):
    monkeypatch.setattr(release, "SOURCE", ROOT / "book/latex_book_skeleton")
    with pytest.raises(ValueError, match="Noncanonical"):
        release.registered()


def test_reject_changed_project(tmp_path, monkeypatch):
    (tmp_path / "book").mkdir()
    (tmp_path / "book/overleaf-projects.tsv").write_text("saim 1234 latex_book_skeleton\n")
    monkeypatch.setattr(release, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="mapping"):
        release.registered()


def test_reject_override(monkeypatch):
    monkeypatch.setenv("OVERLEAF_DOCS_DIR", "historical")
    with pytest.raises(ValueError, match="override"):
        release.registered()


@pytest.mark.parametrize(
    "name",
    [
        "old/main.tex",
        "full-draft.tex",
        "build/main.pdf",
        ".git/config",
        "reference/ch02/weights.pt",
        "experiments/result.json",
        "shared/outputs/extra.log",
        "shared/outputs/ch01/../../secrets.log",
        "shared/code/ch01/experiments.py",
        "figures/assets/placeholder-plot.pdf",
        "archive.zip",
    ],
)
def test_no_extras(name):
    assert not release.eligible(name)


@pytest.fixture(scope="module")
def copy(tmp_path_factory):
    directory = tmp_path_factory.mktemp("manuscript").resolve()
    release.snapshot(release.SOURCE, directory, release.inputs(release.SOURCE))
    return directory


@pytest.mark.parametrize(
    "name,edit",
    [
        ("main.tex", lambda t: t.replace(r"\input{chapters/ch12/chapter}", "")),
        ("main.tex", lambda t: t.replace(r"\mainmatter", r"\mainmatter\iffalse")),
        ("project.tex", lambda t: t.replace("C029", "C025")),
        ("saim-book.sty", lambda t: t + "% changed\n"),
        ("chapters/ch11/chapter.tex", lambda t: t.replace(r"\input", "% disabled")),
        (
            "chapters/ch12/sections/01-autoregressive-inference-with-sparse-ffns.tex",
            lambda t: r"\section{Future work}",
        ),
        ("listings/ch01/lst-step-01-build-ffn.tex", lambda t: "% Placeholder\n" + t),
        ("shared/code/ch01/step_01_dense.py", lambda t: "# ...\n" + t),
    ],
)
def test_reject_incomplete_book(copy, name, edit):
    file = copy / name
    original = file.read_text()
    try:
        file.write_text(edit(original))
        with pytest.raises(ValueError):
            release.check_spine(copy)
    finally:
        file.write_text(original)


def test_exact_transfer(tmp_path):
    stage, clone = tmp_path / "stage", tmp_path / "mirror"
    stage.mkdir()
    (clone / ".git").mkdir(parents=True)
    (clone / ".git/HEAD").write_text("untouched")
    (clone / "old.zip").write_text("obsolete")
    (clone / "main.tex").write_text("old")
    (stage / "main.tex").write_text("new")
    transcript = "shared/outputs/ch06/frozen.log"
    (stage / transcript).parent.mkdir(parents=True)
    shutil.copyfile(release.SOURCE / transcript, stage / transcript)
    expected = {p: publication.blob(stage / p) for p in ("main.tex", transcript)}
    before = {p: publication.blob(clone / p) for p in ("main.tex", "old.zip")}
    assert list(publication.changes(before, expected)) == [
        ("M", "main.tex"),
        ("D", "old.zip"),
        ("A", transcript),
    ]
    publication.transfer(stage, clone, expected)
    assert not (clone / "old.zip").exists()
    assert (clone / ".git/HEAD").read_text() == "untouched"
    assert (clone / transcript).read_bytes() == (stage / transcript).read_bytes()


def test_reject_unpublished_changes():
    with (
        patch.object(publication, "check_mirror", return_value="a"),
        patch.object(publication, "git", return_value="b"),
    ):
        with pytest.raises(ValueError, match="upstream"):
            publication.preview()


def test_reject_untested_source():
    with (
        patch.object(publication, "check_mirror", return_value="a"),
        patch.object(publication, "git", side_effect=["a", " M book/file"]),
    ):
        with pytest.raises(ValueError, match="clean"):
            publication.preview("should never publish")


def test_unregistered_target():
    result = subprocess.run(
        ["bash", ROOT / "scripts/overleaf_sync.sh", "push", "latex_book_skeleton", "--dry-run"],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0 and "canonical" in result.stderr


def test_incoming_only_with_no_conflict(tmp_path):
    name = "shared/outputs/ch01/step_01_dense.log"
    file = tmp_path / name
    file.parent.mkdir(parents=True)
    file.write_bytes(b"old")
    old = {name: publication.blob(file)}
    new = {name: "incoming"}
    assert publication.inbound(old, new, tmp_path) == [name]
    file.write_bytes(b"local")
    with pytest.raises(ValueError, match="local edits"):
        publication.inbound(old, new, tmp_path)
    with pytest.raises(ValueError, match="manually"):
        publication.inbound(old, {}, tmp_path)
    with pytest.raises(ValueError, match="manually"):
        publication.inbound({}, {"checkpoint.pt": "data"}, tmp_path)
