import argparse
import csv
from pathlib import Path
import torch
from step_01_config import DenseBaselineConfig, replace, budget
from step_01_config import MiniDeepSeekMoE16x2Config, sci
from step_02_block import spec
from step_04_train import smoke, example, initialize, train_step


def parameters(c):
    d = c.width
    base = (2*c.vocab+c.context)*d + 2*d
    base += c.layers*(4*d*d+4*d) + c.prefix*3*d*c.hidden
    stored, chosen, router = budget(spec(c))
    n = c.layers - c.prefix
    total = base + n*(stored+router)
    active = base + n*(chosen+router)
    touched = active - (c.vocab+c.context-2)*d
    return total, active, touched


def record(model, out, run, step):
    row = dict(run=run, step=step, lm=out["lm_loss"].item(),
               aux=0., total=out["total_loss"].item(),
               dropped=0)
    m, b = [0]*4, [0.]*4
    if run != "dense":
        info = out["router_metrics"][1]
        row["dropped"] = info["dropped"]
        m = info["counts"].tolist()
        b = model.blocks[1].ffn.bias.tolist()
        if run == "aux":
            row["aux"] = out["aux_loss"].item()
    row.update({f"m{i}": v for i, v in enumerate(m)})
    row.update({f"b{i}": v for i, v in enumerate(b)})
    return row


def experiment():
    rows = []
    x, y = example()
    configs = (DenseBaselineConfig(),
               replace(smoke(), balance="aux"), smoke())
    for run, cfg in zip(("dense", "aux", "bias"), configs):
        model = initialize(cfg)
        size = sum(p.numel() for p in model.parameters())
        assert size == parameters(cfg)[0]
        opt = torch.optim.SGD(model.parameters(), lr=.02)
        for step in range(3):
            out = model(x, y)
            rows.append(record(model, out, run, step))
            if step < 2:
                train_step(model, opt, out)
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path,
                   default=Path("runs.csv"))
    path = p.parse_args().output
    for cfg in (DenseBaselineConfig(), smoke(),
                MiniDeepSeekMoE16x2Config()):
        print("Stored, budget, touched", parameters(cfg))
    rows = experiment()
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r["run"], r["step"], sci(r["lm"], 6), r["dropped"])
