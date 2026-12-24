from source import selected_weights
from source import C, E, checkpoint, prompts, sig
from step_01_generate import generate


def group(scores, bias, used):
    bins, routes = [[] for _ in range(E)], []
    for i, row in enumerate(scores):
        a = [sig(x) for x in row]
        order = sorted(range(E), key=lambda e: -(a[e]+bias[e]))
        ids = order[:2]
        weights = selected_weights(row, a, ids)
        gates = [weights[e] for e in ids]
        served = []
        for e, gate in zip(ids, gates):
            if used[i][e] < C:
                used[i][e] += 1
                served.append(e)
                bins[e].append((i, gate))
        routes.append(dict(ids=ids, gates=gates,
                           served=served, used=used[i].copy()))
    return bins, routes


def combine(z, bins, shared, expert):
    out = [row.copy() for row in shared]
    for e, jobs in enumerate(bins):
        if not jobs:
            continue
        values = expert(e, [z[i] for i, _ in jobs])
        for (i, g), v in zip(jobs, values, strict=True):
            out[i] = [x+g*y for x, y in zip(out[i], v, strict=True)]
    return out


def loads(event):
    return [sum(e in r["served"] for r in event["routes"])
            for e in range(E)]


def profile(model, size, steps=4):
    events = []
    generate(model, prompts(size), steps, trace=events)
    return events


if __name__ == "__main__":
    from decoder import Decoder
    for event in profile(Decoder(checkpoint()), 4):
        m = loads(event)
        print(event["n"]-1, m, "declined", 8-sum(m))
