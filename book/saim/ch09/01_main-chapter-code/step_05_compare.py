import argparse
import csv
from pathlib import Path
import torch
from torch.nn.functional import cross_entropy
from step_01_cost import auxiliary, batches, choose, demand
from step_01_cost import dispatch, sci, update
from step_02_state import RouterBiasState, build, optimizer
from step_04_feedback import update_router_bias

RUNS = {"task": (0., 0.), "aux": (.1, 0.),
        "bias": (0., .01)}
FIELDS = ("run step split lm aux total peak entropy dropped "
          "m0 m1 m2 m3 b0 b1 b2 b3").split()


def measure(model, rows, alpha):
    x = rows[:, :-1]
    targets = rows[:, 1:].reshape(-1)
    a = model.blocks[0](model.embed(x))
    block = model.blocks[1]
    u = a + block.attn(block.norm1(a))
    z = block.norm2(u)
    layer = block.ffn

    logits = layer.router(z.flatten(0, 1))
    ids, gates = choose(logits, layer.bias, layer.cfg.k)
    counts = demand(ids, layer.cfg.e)
    r, keep = dispatch(z, layer.bank, ids, gates, layer.c)
    f = layer.shared(z) + r
    pred = model.head(model.norm(u + f))
    lm = cross_entropy(pred.flatten(0, 1), targets)
    aux = auxiliary(logits, ids)
    total = lm + alpha*aux

    p = logits.detach().softmax(dim=1)
    entropy = torch.special.entr(p).sum(dim=1).mean()
    mean = ids.numel() / layer.cfg.e
    row = dict(lm=lm.item(), aux=aux.item(), total=total.item(),
               peak=counts.max().item()/mean,
               entropy=entropy.item(),
               dropped=(~keep).sum().item())
    for i, m in enumerate(counts.tolist()):
        row[f"m{i}"] = m
        row[f"b{i}"] = layer.bias[i].item()
    return total, counts, row


def walk(model, run, train, valid, start=0, stop=20):
    if not 0 <= start <= stop:
        raise ValueError("Check state numbers")
    alpha, gamma = RUNS[run]
    layer = model.blocks[-1].ffn
    state = RouterBiasState(layer)
    opt = optimizer(layer)
    records = []

    for step in range(start, stop+1):
        model.train()
        loss, counts, row = measure(model, train, alpha)
        records.append(dict(run=run, step=step, split="train",
                            **row))
        model.eval()
        with torch.no_grad():
            _, _, row = measure(model, valid, alpha)
        records.append(dict(run=run, step=step, split="valid",
                            **row))

        if step < stop:
            model.train()
            update({"total_loss": loss}, opt)
            if gamma:
                update_router_bias(state, counts, gamma)
    return records


def experiment():
    train, valid = batches()
    records = []
    for run in RUNS:
        model = build()
        records.extend(walk(model, run, train, valid))
    return records


def write(rows, path):
    with path.open("x", newline="") as stream:
        out = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=Path("runs.csv"))
    path = parser.parse_args().output
    records = experiment()
    assert len(records) == 3*21*2
    write(records, path)
    print("Run step valid LM peak entropy drop fraction")
    for r in records:
        if r["split"] == "valid" and r["step"] in (0, 20):
            print(r["run"], r["step"], sci(r["lm"], 7),
                  sci(r["peak"], 4), sci(r["entropy"], 5),
                  sci(r["dropped"]/256, 5))
