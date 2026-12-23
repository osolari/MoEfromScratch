"""Check the real saved decoder and the console/report precision boundary."""
import json
from pathlib import Path
import subprocess
import sys

import pytest


def test_saved_reference(tmp_path):
    root = Path(__file__).resolve().parents[3]
    report = tmp_path / "scores.json"
    run = subprocess.run(
        [sys.executable, str(root / "tools" / "verify_dense_reference.py"),
         "--json", str(report)], cwd=tmp_path, text=True, capture_output=True)
    assert run.returncode == 0, run.stderr
    result = json.loads(report.read_text(encoding="utf-8"))
    valid, group = result["valid"], result["overlap"]
    assert valid["targets"] == 10288
    assert (group["shared_occurrences"], group["absent_occurrences"]) == (411, 232)
    assert group["shared_nll"] == pytest.approx(0.262456667515, abs=1e-10)
    assert group["absent_nll"] == pytest.approx(0.371940267935, abs=1e-10)
    pooled = (411 * group["shared_nll"] + 232 * group["absent_nll"]) / 643
    assert valid["nll"] == pytest.approx(pooled, abs=1e-12)
    assert valid["absolute_error"] < 1e-6
    assert result["max_prefix_logit_error"] < 1e-6
    assert "NLL 3.01959e-01" in run.stdout
    assert f"abs. error {valid['absolute_error']:.2e}" in run.stdout
    assert str(valid["nll"]) not in run.stdout
    assert "PASS  PyTorch CPU float64" in run.stdout
