"""Compare the independent scalar audits with the actual CPU reader models."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1] / "book/saim"


def audit(tool):
    return json.loads(
        subprocess.check_output(
            [sys.executable, ROOT / "tools" / (tool + ".py"), "--json"], text=True
        )
    )


def tensor(chapter, script):
    # Each chapter has its own step imports. Use a fresh interpreter for each.
    command = "import torch, json\ntorch.set_num_threads(1)\n" + script
    output = subprocess.check_output(
        [sys.executable, "-c", command], cwd=ROOT / chapter / "01_main-chapter-code", text=True
    )
    return json.loads(output.splitlines()[-1])


def test_frozen_top1_controls():
    scalar = audit("top1_audit")
    table = (
        ROOT / "latex_book_skeleton/tables/ch04/tab-chapter-summary-and-handoff.tex"
    ).read_text()
    for name, value in scalar["mean_nll"].items():
        assert f"{value:.6f}" in table
    for field in ("mean_capacity_cost", "per_rejection"):
        assert f"{scalar[field]:.6f}" in section(4, 6)
    reports = tensor("ch04", "from step_06_decoder import compare\nprint(json.dumps(compare()))")
    assert scalar["windows"] == 643
    assert scalar["targets"] == 10288
    for name, row in reports.items():
        assert row["targets"] == scalar["targets"]
        assert row["nll"] == pytest.approx(scalar["mean_nll"][name], abs=1e-12)
        if name != "dense":
            assert row["attempted"] == scalar["attempts"]
    assert reports["capped"]["accepted"] == scalar["admitted"]
    assert reports["capped"]["dropped"] == scalar["rejected"] == 2011
    assert (scalar["higher"], scalar["lower"], scalar["unchanged"]) == (1890, 121, 8277)


def test_quota_change():
    scalar = audit("quota_change")
    measured = tensor(
        "ch06",
        """
from step_06_vectorized import run_pair, load_dense, documents, windows
data = windows(documents(seed=17)[1], 16)
dense = load_dense()
loss, masks = [], []
with torch.no_grad():
    for c in (14, 15):
        out, _, keep, _ = run_pair(dense, data[:, :-1], c)
        loss.append(torch.nn.functional.cross_entropy(
            out.flatten(0, 1), data[:, 1:].reshape(-1), reduction="none"))
        masks.append(keep)
delta = loss[1] - loss[0]
assert not (masks[0] & ~masks[1]).any()
assert (masks[1] & ~masks[0]).sum().item() == 5
idx = delta.nonzero().flatten().tolist()
print(json.dumps([[i//16, i%16, delta[i].item()] for i in idx]))
""",
    )
    assert len(measured) == len(scalar["restored"]) == 5
    for (window, t, delta), row in zip(measured, scalar["restored"], strict=True):
        assert (window, t, 1) == (row["window"], row["position"], row["expert"])
        assert delta == pytest.approx(row["delta"], abs=1e-12)
        assert f"{abs(delta):.6f}" in section(6, 6)
    assert f"{-scalar['decreases']:.5f}" in section(6, 6)
    [rise] = [r for r in scalar["restored"] if r["delta"] > 0]
    assert (rise["window"], rise["position"], rise["target"]) == (489, 14, "b")
    assert scalar["mean_change"] == pytest.approx(1.40997747784156e-5, abs=1e-14)


def test_opening_row_and_inference():
    result = audit("check_examples")
    assert result["both"] == ["66/17", "26/17"]
    assert result["retained"] == ["48/17", "8/17"]
    assert result["step_barriers"] - result["aggregate"] == 4
    assert result["prefix_rows"] - result["cached_rows"] == 30


def section(chapter, number):
    directory = ROOT / f"latex_book_skeleton/chapters/ch{chapter:02}/sections"
    [file] = directory.glob(f"{number:02}-*.tex")
    return file.read_text()


def test_displayed_examples():
    result = audit("check_examples")
    for field in ("individual_increases", "joint_increase"):
        assert f"{result[field]:.5f}" in section(8, 4)
    assert f"{result['entropy_pairs'][0][0]:.5f}" in section(11, 3)
    assert "=60" in section(12, 4) and "56" in section(12, 4)
    assert result["counters"] == [[5, 6, 4, 3], [6, 6, 4, 4], [6, 6, 5, 4], [6, 6, 5, 5]]
