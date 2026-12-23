from step_01_plan import B, T
from step_02_data import batches, shift
from step_03_measure import record


def train(model, seed, arm, train_rows, valid):
    rows, probes = [], []
    step = 0
    for epoch in range(5):
        if epoch:
            for batch in batches(train_rows, epoch-1):
                p = model.forward(*shift(batch), train=True)
                rows.append(record(seed, arm, step, "train",
                                   p, B*T))
                model.update(p)
                step += 1

        p = model.forward(*shift(valid))
        rows.append(record(seed, arm, step, "valid",
                           p, len(valid)*T))
        if arm.k and epoch in (0, 4):
            probes.append(trace(step, p))
    return rows, probes


def trace(step, p):
    r = p.metrics[1]
    return dict(step=step, ids=r["ids"], served=r["served"],
                gates=[[g[e] for e in pair] for g, pair in
                       zip(r["gates"], r["ids"], strict=True)])


def sweep(model, seed, arm, valid):
    rows = []
    for cap in (3, 6, 9, 12):
        p = model.forward(*shift(valid), cap=cap)
        row = record(seed, arm, 48, "valid", p, len(valid)*T)
        row["capacity"] = cap
        rows.append(row)
    return rows


if __name__ == "__main__":
    from engine import Scalar
    from step_01_plan import ARMS, SEEDS
    from step_02_data import split

    seed, arm = SEEDS[0], ARMS[-1]
    rows, _ = train(Scalar(arm, seed), seed, arm, *split())
    for r in rows:
        if r["split"] == "valid":
            print(r["step"], f'{r["lm"]:.5e}', r["counts"])
