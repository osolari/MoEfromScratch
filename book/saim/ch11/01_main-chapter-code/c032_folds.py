"""C032 study A. Fit all folds, retaining final states and every observed loss."""
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import argparse
import gzip
from hashlib import sha256
from itertools import product
import json
from math import isfinite, log
from pathlib import Path
from random import Random
import sys

import numpy as np
import torch
from step_01_plan import ARMS, SEEDS, LR
from step_02_data import ABC, NAMES, VERBS, NOUNS, batches, shift, split
from step_03_measure import record
from step_06_report import REF
from positions import load
from study_sources import sources
from torch_engine import Torch

ALL_SEEDS = (*SEEDS, 97, 109, 127, 149, 167, 181, 199)
TREATMENTS = {a.name: a for a in ARMS if a.name in ("dense", "shared", "aux", "bias")}
TREATMENTS["both"] = replace(TREATMENTS["shared"], name="both", mode="both")
CELLS = list(product(range(4), ALL_SEEDS, TREATMENTS))
LEGAL = [ABC.index(w[0]) for w in NOUNS]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(file):
    return sha256(Path(file).read_bytes()).hexdigest()


def raw(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def dataset(fold):
    tr, va = [], []
    for i, j, k in product(range(4), repeat=3):
        s = f"{NAMES[i]} {VERBS[j]} {NOUNS[k]}."
        (va if k == (i+j+fold) % 4 else tr).append(bytes(map(ABC.index, s)))
    require(len(tr) == 48 and len(va) == 16 and len(set(tr+va)) == 64, "split")
    if not fold:
        require((tr, va) == split(), "different original split")
    return tr, va


def counts(train, valid, order):
    hist = defaultdict(Counter)

    def key(row, t):
        return t, row[max(t+1-order, 0):t+1]

    for row in train:
        for t in range(12):
            hist[key(row, t)][row[t+1]] += 1
    dist = []
    for row in valid:
        for t in range(12):
            group = hist[key(row, t)]
            require(group[row[t+1]] > 0, "unseen count event")
            dist.append([(group[v]+.01)/(group.total()+.29) for v in range(29)])
    return score(torch.tensor(dist, dtype=torch.double).log().view(16, 12, 29), valid)


def score(logp, valid):
    labels = torch.tensor([list(s[1:]) for s in valid])
    require(logp.shape == (16, 12, 29) and logp.logsumexp(-1).abs().max() < 1e-12, "distribution")
    nll = -logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    support = -logp[:, 8, LEGAL].logsumexp(-1)
    cond = nll[:, 8] - support
    require((cond >= 0).all() and set(labels[:, 8].tolist()) == set(LEGAL), "noun labels")
    return dict(nll=nll.mean().item(), by_position=nll.mean(0).tolist(),
                noun_mass=support.neg().exp().tolist(), support_nll=support.tolist(),
                conditional_nll=cond.tolist())


def state(m):
    return {k: v.detach().cpu().numpy().copy() for k, v in m.model.state_dict().items()}


def fingerprint(weights):
    h = sha256()
    for name, data in sorted(weights.items()):
        h.update(raw([name, list(data.shape), str(data.dtype)]))
        h.update(data.tobytes())
    return h.hexdigest()


def fit(fold, seed, name, folder=None):
    train, valid = dataset(fold)
    arm = TREATMENTS[name]
    a = .1 if name in ('aux', 'both') else 0.
    g = .01 if name in ('bias', 'both') else 0.
    m = Torch(arm, seed)
    require((m.model.cfg.alpha, m.model.cfg.gamma) == (a, g) and LR == .05, "gains")
    initial = fingerprint(state(m))
    events = []
    step = 0
    for epoch in range(5):
        if epoch:
            for batch in batches(train, epoch-1):
                p = m.forward(*shift(batch), train=True)
                event = record(seed, arm, step, "train", p, 48)
                require(isfinite(p.lm) and abs(p.total-p.lm-a*p.penalty) < 1e-12, "objective")
                if a:
                    require(p.penalty > 0, "missing penalty")
                if arm.k:
                    require(sum(event['counts']) == 96, "training requests")
                    expected = [b + g*((v < 24)-(v > 24))
                                for b, v in zip(m.b[1], event["counts"], strict=True)]
                m.update(p)
                if arm.k:
                    require(expected == m.b[1], "feedback")
                events.append(event)
                step += 1
        p = m.forward(*shift(valid))
        events.append(record(seed, arm, step, 'valid', p, 192))
    require(step == 48 and len(events) == 53, "incomplete")
    final = state(m)
    verification = None
    if fold == 0 and seed in SEEDS and name != "both":
        w, b = load(REF, seed, arm)
        current, offsets = m.state()
        require(offsets == b and current.keys() == w.keys(), "reference identity")
        verification = max(float(np.max(np.abs(np.array(current[k])-w[k]))) for k in w)
        require(verification < 1e-10, "original fit")
    scores, ids, masks = {}, None, None
    for cap in ([3, 6, 9, 12] if arm.k else [6]):
        out = m.forward(*shift(valid), cap=cap)
        row = score(out.output['logits'].log_softmax(-1), valid)
        require(abs(row['nll']-out.lm) < 1e-12, "loss denominator")
        if cap == 6:
            require(out.lm == events[-1]['lm'], "endpoint")
        if arm.k:
            info = out.metrics[1]
            if ids is None:
                ids, gates = info["ids"], info["gates"]
            require((ids, gates) == (info['ids'], info['gates']), "changed requests")
            keep = []
            for t, (pair, served) in enumerate(zip(ids, info['served'], strict=True)):
                if t % 12 == 0:
                    used = Counter()
                accepted = [e for e in pair if used[e] < cap]
                used.update(pair)
                require(served == accepted and len(set(pair)) == 2, "admission")
                keep.extend(e in served for e in pair)
            require(len(keep) == 384 and (masks is None or all(
                not u or v for u, v in zip(masks, keep, strict=True))), "nested masks")
            masks = keep
            event = record(seed, arm, step, 'valid', out, 192)
            require(event['rejected'] == 384-sum(keep) and (cap != 12 or all(keep)), "rejected")
            row.update({k: event[k] for k in ("drop", "lost", "counts", "empty", "rejected")})
            row["mask_hex"] = np.packbits(keep).tobytes().hex()
        scores[str(cap)] = row
    require(fingerprint(final) == fingerprint(state(m)), "validation mutated state")
    if folder:
        np.savez_compressed(folder/f"{fold}-{seed}-{name}.npz", **final)
    return dict(fold=fold, seed=seed, arm=name, alpha=a, gamma=g, initial=initial,
                final=fingerprint(final), reference_max_error=verification, events=events,
                requests=ids, gates=([[g[e] for e in pair] for pair, g in
                zip(ids, gates, strict=True)] if arm.k else None), scores=scores)


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    folder = out/'states'
    folder.mkdir()
    sets = {}
    for r in range(4):
        tr, va = dataset(r)
        sets[r] = dict(train=[list(x) for x in tr], valid=[list(x) for x in va],
                       orders=[[tr.index(x) for batch in batches(tr, i) for x in batch] for i in range(4)],
                       counts=[counts(tr, va, k) for k in range(3)])
        for order in sets[r]['orders']:
            require(sorted(order) == list(range(48)), "shuffle")
    require(len({x for r in range(4) for x in dataset(r)[1]}) == 64, "validation rotation")
    write(out/'splits.json', sets)
    spec = dict(source=sources(REF), driver=digest(__file__), torch=torch.__version__,
                backend="CPU float64 PyTorch", threads=torch.get_num_threads(), python=sys.version,
                alphabet=ABC, learning_rate=LR, optimizer='SGD', epochs=4, batch=4,
                arms=[asdict(a) for a in TREATMENTS.values()], seeds=ALL_SEEDS,
                capacity=6, caps=[3, 6, 9, 12], splits_sha256=digest(out/'splits.json'),
                replay=Random(307).choice(CELLS), planned=len(CELLS))
    write(out/'protocol.json', spec)
    seen, initial = {}, {}
    for fold, seed, name in CELLS:
        key = (fold, seed, name)
        require(key not in seen, "duplicate")
        row = fit(*key, folder=folder)
        group = seed, name == 'dense'
        require(initial.setdefault(group, row['initial']) == row['initial'], "unpaired")
        seen[key] = row
        if len(seen) % 20 == 0 or len(seen) == 25:
            print(len(seen), "verified fits", flush=True)
    require(len(seen) == 240 and len(list(folder.glob('*.npz'))) == 240, "incomplete")
    (out/'observations.jsonl.gz').write_bytes(gzip.compress(
        b''.join(raw(row)+b'\n' for row in seen.values()), compresslevel=6, mtime=0))
    write(out/'manifest.json', dict(**spec, observations_sha256=digest(out/'observations.jsonl.gz'),
                                   completed=len(seen), targets=len(seen)*48*48))


def rows(folder):
    info = json.loads((folder/'manifest.json').read_text())
    require(info['driver'] == digest(__file__) and info['splits_sha256'] == digest(folder/'splits.json')
            and info['observations_sha256'] == digest(folder/'observations.jsonl.gz'), "damaged record")
    with gzip.open(folder/'observations.jsonl.gz') as f:
        data = [json.loads(line) for line in f]
    require([(r['fold'], r['seed'], r['arm']) for r in data] == CELLS, "wrong run keys")
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.replay:
        key = Random(307).choice(CELLS)
        original = rows(args.out)[CELLS.index(key)]
        result = fit(*key)
        require(raw(result) == raw(original), "replay mismatch")
        write(args.out/'replay.json', dict(key=key, sha256=sha256(raw(result)).hexdigest(),
                                           records=53, final=result['final'], matched=True))
        print(key, 'full replay matched')
    else:
        run(args.out)
