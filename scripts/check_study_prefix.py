"""Replay the Chapter 11 prefix check on the 35 saved scalar models.

From the project root, run with Python 3.12 or later.

    python scripts/check_study_prefix.py

The nine-character prefix ends at the space immediately before the noun.
Both passes start each sentence with fresh queues. This uses the same scalar
implementation at two input lengths, with no sampling or incremental cache.
"""
from dataclasses import asdict
import gzip
import json
from math import isclose
from pathlib import Path
import sys

ARTIFACTS = Path(__file__).resolve().parents[1] / "book/saim"
REFERENCE = ARTIFACTS / "reference" / "ch11"
sys.path.insert(0, str(ARTIFACTS / "ch11" / "01_main-chapter-code"))
from engine import Trial
from step_01_plan import T, plan
from step_02_data import ABC, shift, split
from step_05_probe import select

LENGTH = 9
STEP = 48


def read(name):
    with (REFERENCE / f"{name}.jsonl").open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def audit():
    if not __debug__:
        raise RuntimeError("Run without -O so all assertions are active.")
    _, held = split()
    assert (REFERENCE / "valid.bin").read_bytes() == b"".join(held)
    x, y = shift(held)
    prefixes = [row[:LENGTH] for row in x]
    assert len(x) == 16 and len(ABC) == 29
    assert all(len(row) == LENGTH and row[-1] == ABC.index(" ") for row in prefixes)
    final = [r for r in read("runs") if r["split"] == "valid" and r["step"] == STEP]
    probes = read("probes")
    results = []
    for seed, arm in plan():
        path = REFERENCE / "states" / f"{seed}_{arm.name}.json.gz"
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            state = json.load(stream)
        assert (state["step"], state["seed"], state["arm"]) == (STEP, seed, asdict(arm))
        weights = state["weights"]
        bias = {int(k): row for k, row in state["bias"].items()}
        full = Trial(arm, weights, bias).run(x, y)
        short = Trial(arm, weights, bias).run(prefixes)
        endpoint, = (r for r in final if (r["seed"], r["arm"]) == (seed, arm.name))
        assert endpoint["targets"] == len(x)*T
        assert isclose(full.lm, endpoint["lm"], rel_tol=0, abs_tol=1e-12)
        errors = []
        for i in range(len(x)):
            a = full.logits[i*T + LENGTH - 1]
            b = short.logits[(i+1)*LENGTH - 1]
            assert len(a) == len(b) == len(ABC)
            assert a == b, (seed, arm.name, i)
            errors.extend(abs(u-v) for u, v in zip(a, b, strict=True))
        if arm.k:
            trace = select(probes, seed, STEP, arm.name)
            for key in ("ids", "served"):
                assert full.metrics[1][key] == trace[key]
                expected = [trace[key][i*T+t] for i in range(len(x)) for t in range(LENGTH)]
                assert short.metrics[1][key] == expected, (seed, arm.name, key)
        results.append(dict(arm=arm.name, seed=seed, logits=len(errors),
                            max_abs_logit_difference=max(errors),
                            routed_positions=len(x)*LENGTH if arm.k else 0,
                            abs_loss_difference=abs(full.lm-endpoint["lm"])))
    assert len(final) == len(results) == 35
    assert len({(r["arm"], r["seed"]) for r in results}) == 35
    assert sum(r["logits"] for r in results) == 16_240
    assert sum(r["routed_positions"] for r in results) == 4_320
    return dict(passed=True, step=STEP, implementation="scalar",
                checkpoints=len(results), validation_rows=len(x), prefix_length=LENGTH,
                position=LENGTH-1, vocabulary=len(ABC),
                matching_logits=sum(r["logits"] for r in results),
                max_abs_logit_difference=max(r["max_abs_logit_difference"] for r in results),
                positions_with_matching_requests_and_admissions=sum(
                    r["routed_positions"] for r in results),
                max_abs_loss_difference=max(r["abs_loss_difference"] for r in results),
                results=results)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
