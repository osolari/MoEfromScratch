"""Small negative controls for the paired Chapter 11 study."""
from copy import deepcopy
import json

import pytest

from engine import Rates, Scalar
from experiments import summarize
from step_01_plan import ARMS
from step_02_data import batches, shift, split
from step_06_report import quotas, read
from torch_engine import Torch
from verify_controls import JOINT


@pytest.mark.parametrize("backend", [Scalar, Torch])
def test_only_latest_training_result_may_update(backend):
    model = backend(ARMS[-1], 17)
    train, valid = split()
    x, y = shift(next(batches(train, 0)))

    def rejected(p):
        before = deepcopy(model.state())
        with pytest.raises(RuntimeError, match="latest unused training"):
            model.update(p)
        assert model.state() == before

    old = model.forward(x, y, train=True)
    latest = model.forward(x, y, train=True)
    rejected(old)
    model.update(latest)
    rejected(latest)
    stale = model.forward(x, y, train=True)
    evaluation = model.forward(*shift(valid))
    rejected(evaluation)
    rejected(stale)
    rejected(None)


@pytest.mark.parametrize("backend", [Scalar, Torch])
@pytest.mark.parametrize("alpha,gamma", [(.2, 0.), (0., .02), (.1, .01)])
def test_separate_and_joint_rates(backend, alpha, gamma):
    rates = Rates(alpha, gamma)
    batch = shift(next(batches(split()[0], 0)))
    for arm in (ARMS[-2], ARMS[-1], JOINT):
        model = backend(arm, 17, rates)
        result = model.forward(*batch, train=True)
        if arm.mode in ("aux", "both"):
            assert result.penalty > 0
            assert (result.total - result.lm)/result.penalty == pytest.approx(alpha, abs=1e-13)
        else:
            assert result.penalty == 0 and result.total == result.lm
        model.update(result)
        offset = gamma if arm.mode in ("bias", "both") else 0.
        assert model.b[1] == [-offset, -offset, offset, offset]


@pytest.mark.parametrize("bad", [True, -1., float("nan"), float("inf")])
def test_reject_invalid_rates(bad):
    with pytest.raises(ValueError):
        Rates(alpha=bad)
    with pytest.raises(ValueError):
        Rates(gamma=bad)


def test_quota_groups_require_five_distinct_validation_endpoints():
    rows, sweep = read("runs"), read("capacity")
    good = quotas(rows, sweep)
    reverse = quotas(rows, list(reversed(sweep)))
    for c in good:
        assert sorted(reverse[c], key=lambda r: r["seed"]) == good[c]
    assert sum(x["rejected"] for x in good[6]) == 224
    with pytest.raises(ValueError):
        quotas(rows, sweep[:-1])
    with pytest.raises(ValueError):
        quotas(rows, sweep + sweep[:1])
    sample = good[6][0]
    for edit in (dict(seed=83), dict(capacity=3), dict(arm="aux"), dict(step=36),
                 dict(split="train"), dict(targets=48), dict(lm=sample["lm"]+.1)):
        with pytest.raises(ValueError):
            quotas(rows, [dict(r, **edit) if r is sample else r for r in sweep])


def test_summary_rejects_a_duplicate_even_with_the_expected_row_count(tmp_path):
    for name in ("capacity", "runs"):
        rows = read(name)
        if name == "capacity":
            dup = next(r for r in rows if r["seed"] == 17 and r["capacity"] == 6)
            rows = [dup if r["seed"] == 83 and r["capacity"] == 6 else r for r in rows]
        (tmp_path / f"{name}.jsonl").write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="duplicates"):
        summarize(tmp_path)
