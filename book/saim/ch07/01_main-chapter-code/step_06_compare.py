import argparse
import csv
from pathlib import Path
import torch
from step_01_demand import sci
from step_03_objective import batches, build
from step_04_zloss import objective
from step_05_update import optimizer, snapshot, update

RUNS = {"task": (0., 0.), "balance": (0.1, 0.),
        "both": (0.1, 0.01)}
FIELDS = ("run", "step", "split", "lm", "aux", "z", "total",
          "peak", "empty", "dropped", "entropy", "max_abs",
          "m0", "m1", "m2", "m3")


def compare(run, train, valid, steps=20):
    if type(steps) is not int or steps < 0:
        raise ValueError("Expected a nonnegative step count")
    alpha, beta = RUNS[run]
    model = build()
    opt = optimizer(model)
    records = []
    for step in range(steps+1):
        model.train()
        batch = objective(model, train, alpha, beta)
        records.append(dict(run=run, step=step, split="train",
                            **snapshot(batch)))
        model.eval()
        with torch.no_grad():
            check = objective(model, valid, alpha, beta)
            row = dict(run=run, step=step, split="valid",
                       **snapshot(check))
            records.append(row)
        if step < steps:
            update(batch, opt)
    return records


def experiment():
    train, valid = batches()
    rows = []
    for run in RUNS:
        rows.extend(compare(run, train, valid))
    for split in ("train", "valid"):
        start = [r for r in rows
                 if r["step"] == 0 and r["split"] == split]
        reference = start[0]
        for r in start[1:]:
            for key in FIELDS:
                if key not in ("run", "total"):
                    assert r[key] == reference[key]
    return rows


def write(rows, path):
    with path.open("x", newline="") as stream:
        out = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=Path("training.csv"))
    path = parser.parse_args().output
    rows = experiment()
    assert len(rows) == len(RUNS)*21*2
    write(rows, path)
    print("Run step split LM peak drops")
    for r in rows:
        if r["step"] in (0, 20):
            print(r["run"], r["step"], r["split"],
                  sci(r["lm"], 6), sci(r["peak"], 4),
                  r["dropped"])
