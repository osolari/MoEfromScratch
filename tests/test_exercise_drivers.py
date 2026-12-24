"""An optimized interpreter must never silently report successful arithmetic checks."""

from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("chapter", range(1, 13))
def test_refuse_disabled_assertions(chapter):
    directory = Path(__file__).parents[1] / "book/saim" / f"ch{chapter:02}" / "01_main-chapter-code"
    result = subprocess.run(
        [sys.executable, "-O", "exercise_solutions.py"],
        cwd=directory, text=True, capture_output=True, timeout=60,
    )
    assert result.returncode != 0 and "PASS" not in result.stdout
    assert "without -O" in result.stderr or "enable assertions" in result.stderr
