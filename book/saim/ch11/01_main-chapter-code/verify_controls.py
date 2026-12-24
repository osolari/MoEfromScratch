"""Cross-check Chapter 11 rates on the same split and all 48 updates at seed 17."""
import argparse
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import torch

from engine import Rates, Scalar
from experiments import write
from positions import load
from step_01_plan import ARMS
from step_02_data import batches, save_data, shift, split
from step_06_report import REF
from study_sources import sources
from torch_engine import Torch

TOL = 1e-10
SEED = 17
ARMS_BY_NAME = {a.name: a for a in ARMS}
# The first three joint runs with one or both controls disabled should
# recover existing arms. A fourth isolates combined operation. The last
# two guard against hard-coded nonzero gains and the original zero bug.
JOINT = replace(ARMS_BY_NAME["shared"], name="joint", mode="both")
CASES = ((0., 0., "shared"), (.1, 0., "aux"), (0., .01, "bias"),
         (.1, .01, None), (.2, 0., None), (.2, .02, None))


def require(test, name):
    if not test:
        raise ValueError(name)


def check(alpha, gamma, reference):
    rates = Rates(alpha, gamma)
    a, b = Scalar(JOINT, SEED, rates), Torch(JOINT, SEED, rates)
    train, valid = split()
    gaps = {}
    trajectory = []

    def compare(x, y, label):
        u, v = [torch.as_tensor(t, dtype=torch.double) for t in (x, y)]
        require(u.shape == v.shape, label)
        gap = (u - v).abs().max().item()
        require(gap < TOL, f"{label} discrepancy {gap}")
        gaps[label] = max(gaps.get(label, 0.), gap)

    def visit(rows, step, training):
        x, y = shift(rows)
        p = a.forward(x, y, train=training)
        q = b.forward(x, y, train=training)
        for cfg in (p.cfg, b.model.cfg):
            require((cfg.alpha, cfg.gamma) == (alpha, gamma), "Wrong effective rates")
        for result in (p, q):
            require(result.penalty > 0, "Need a measurable auxiliary term")
            compare((result.total-result.lm)/result.penalty, alpha, "effective_alpha")
        compare([p.lm, p.penalty, p.total], [q.lm, q.penalty, q.total], "loss")
        compare(p.logits, q.output["logits"].detach().flatten(0, 1), "logits")
        left, right = p.metrics[1], q.metrics[1]
        for key in ("counts", "ids", "served"):
            require(left[key] == right[key], f"Different {key} at {step}")
        compare([[g[e] for e in row] for g, row in zip(left["gates"], left["ids"], strict=True)],
                [[g[e] for e in row] for g, row in zip(right["gates"], right["ids"], strict=True)],
                "gate")
        require(a.b == b.b, "Different offsets on entry")
        trajectory.append(dict(step=step, training=training, counts=left["counts"],
                               bias=a.b[1], lm=p.lm, penalty=p.penalty, total=p.total))
        if not training:
            return

        target = sum(left["counts"]) / len(left["counts"])
        expected = [v + gamma*((m < target) - (m > target))
                    for v, m in zip(a.b[1], left["counts"], strict=True)]
        a.update(p)
        b.update(q)
        require(a.b[1] == b.b[1] == expected, "Incorrect feedback or update timing")
        if gamma == 0:
            require(not any(expected), "Zero feedback changed offsets")
        for name, param in b.model.named_parameters():
            require(param.grad is not None, f"Missing gradient for {name}")
            grad = param.grad.view(-1, param.shape[-1])
            if name in p.grad:
                compare(p.grad[name], grad, "gradient")
            else:
                require(".bank." in name and not grad.any(), f"Unvisited gradient for {name}")
            compare(a.w[name], param.detach().view_as(grad), "weight")

    step = 0
    visit(valid, step, False)
    for epoch in range(4):
        for rows in batches(train, epoch):
            visit(rows, step, True)
            step += 1
        visit(valid, step, False)
    require(step == 48 and len(trajectory) == 53, "Incomplete study")
    if reference:
        w, offsets = load(REF, SEED, ARMS_BY_NAME[reference])
        require(a.b == offsets and a.w.keys() == w.keys(), "Wrong endpoint identity")
        for key in w:
            compare(a.w[key], w[key], "released_weight")
    return dict(rates=asdict(rates), updates=step, matches_released_arm=reference,
                max_abs_error=gaps, trajectory=trajectory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    save_data(out)
    result = dict(seed=SEED, arm=asdict(JOINT), tolerance=TOL, sources=sources(out),
                  diagnostic_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  torch=torch.__version__, cases=[])
    for case in CASES:
        row = check(*case)
        result["cases"].append(row)
        gap = row["max_abs_error"]
        print(f"alpha={case[0]} gamma={case[1]}  "
              f"loss {gap['loss']:.3e}  gradient {gap['gradient']:.3e}")
    write(out / "controls.json", result)
