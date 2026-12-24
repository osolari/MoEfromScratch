"""C032 study C. Interchange functions after selection on the saved A checkpoints."""
import argparse
from hashlib import sha256
import gzip
from itertools import combinations
import json
from pathlib import Path
from random import Random

import numpy as np
import torch

from c032_folds import (TREATMENTS, VERBS, ABC, dataset, digest, fingerprint, raw,
                        require, rows, write)
from torch_engine import build

PAIRS = list(combinations(range(4), 2))
TOL = 1e-10


def error(left, right):
    value = (left-right).abs().max().item()
    require(value < TOL, f"Control failed with gap {value}")
    return value


def admit(ids, cap):
    hot = torch.nn.functional.one_hot(ids.reshape(16, 24), 4)
    return (hot.cumsum(1).gather(2, ids.reshape(16, 24, 1)) <= cap).view(192, 2)


def mixture(bank, ids, weights, keep):
    # bank[row, expert, coordinate]. Never reassign a dropped gate.
    chosen = bank[torch.arange(192)[:, None], ids]
    return ((keep*weights).unsqueeze(2)*chosen).sum(1)


@torch.inference_mode()
def cell(source, row):
    fold, seed, arm = row['fold'], row['seed'], row['arm']
    snapshot = source/'states'/f"{fold}-{seed}-{arm}.npz"
    with np.load(snapshot, allow_pickle=False) as data:
        require(fingerprint(data) == row['final'], "changed state")
        model = build(TREATMENTS[arm], seed)
        model.load_state_dict({k: torch.from_numpy(data[k]) for k in data}, strict=True)
    model.eval()
    valid = dataset(fold)[1]
    words = [''.join(ABC[i] for i in r).split()[1] for r in valid]
    require(words == list(VERBS)*4, "unexpected ordering")
    x = torch.tensor([list(r[:-1]) for r in valid])
    y = torch.tensor([list(r[1:]) for r in valid])
    h = model.blocks[0](model.embed(x))[0]
    last = model.blocks[1]
    u = h + last.attn(last.norm1(h))
    z = last.norm2(u)
    layer = last.ffn
    logits = layer.router(z.flatten(0, 1))
    bank = torch.stack([f(z.flatten(0, 1)) for f in layer.bank], dim=1)
    shared = layer.shared(z)
    centered = bank-bank.mean(-1, keepdim=True)
    norms = torch.linalg.vector_norm(centered, dim=-1)
    answers = []
    identical = bank[:, :1].expand_as(bank)
    for cap in (6, 12):
        layer.c = cap
        original = model(x)
        actual = layer.parts(z)
        ids, gates, mask = actual.ids, actual.gates, actual.keep
        require(ids.tolist() == row['requests'] and gates.tolist() == row['gates'], "routing")
        require(torch.equal(mask, admit(ids, cap)), "admissions")
        published = row['scores'][str(cap)]
        require(np.packbits(mask.numpy()).tobytes().hex() == published['mask_hex'], "mask")
        require(torch.equal(actual.shared, shared), "shared contribution")
        route = raw([ids.tolist(), mask.tolist(), gates.tolist()])

        def project(routed):
            return model.head(model.norm(u+(shared+routed.view_as(u))))

        def losses(out):
            return -out.log_softmax(-1).gather(2, y.unsqueeze(-1)).squeeze(-1)

        base = mixture(bank, ids, gates, mask)
        measured = project(base)
        identity = error(original, measured)
        nll = losses(measured)
        require(abs(nll.mean().item()-published['nll']) < TOL, "reference NLL")
        same = project(mixture(identical, ids, gates, mask))
        # Request shares use every top-two choice, whether admitted or not.
        by_verb = torch.nn.functional.one_hot(ids.reshape(4,4,12,2), 4).sum((0,2,3))
        require(by_verb.sum(1).tolist() == [96]*4, 'verb denominator')
        require(by_verb.sum(0).tolist() == published['counts'], 'marginal')
        swaps = []
        for i, j in PAIRS:
            perm = torch.arange(4)
            perm[i], perm[j] = j, i
            changed = mixture(bank[:, perm], ids, gates, mask)
            trial = project(changed)
            delta = losses(trial)-nll
            require(torch.isfinite(delta).all(), "nonfinite intervention")
            require(raw([ids.tolist(), mask.tolist(), gates.tolist()]) == route, "route changed")
            # Joint reindexing: the inverse permutation carries the original tie priority.
            priority = perm.argsort()
            new_scores = logits[:, perm].sigmoid()
            new_rank = new_scores + layer.bias[perm]
            order = new_rank[:, priority].argsort(dim=1, descending=True, stable=True)[:, :2]
            new_ids = priority[order]
            new_keep = admit(new_ids, cap)
            selected = new_scores.gather(1, new_ids)
            new_gates = selected/selected.sum(1, keepdim=True)
            require(torch.equal(perm[new_ids], ids) and torch.equal(new_keep, mask)
                    and torch.equal(new_gates, gates), "joint relabeling")
            joint = project(mixture(bank[:, perm], new_ids, new_gates, new_keep))
            copies = project(mixture(identical[:, perm], ids, gates, mask))
            prod = norms[:, i]*norms[:, j]
            live = prod > 0
            cosine = (centered[:, i]*centered[:, j]).sum(1)[live]/prod[live]
            require(len(cosine) and cosine.abs().max() <= 1+TOL, "cosine")
            altered = (changed-base).abs().amax(-1) > TOL
            eligible = (((ids == i) | (ids == j)) & mask).any(1)
            require(not (altered & ~eligible).any(), "changed unexposed row")
            swaps.append(dict(pair=[i,j], delta=delta.mean().item(),
                verb_position=delta.view(4,4,12).mean(0).tolist(),
                changed=int(altered.sum()), exposed=int(eligible.sum()),
                cosine=cosine.mean().item(), excluded=int((~live).sum()),
                joint_error=error(joint, original), copies_error=error(copies, same)))
        answers.append(dict(cap=cap, identity_error=identity, nll=nll.mean().item(),
                            demand=by_verb.tolist(), routing_sha256=sha256(route).hexdigest(),
                            swaps=swaps))
    return dict(fold=fold, seed=seed, arm=arm, checkpoint=row['final'], capacities=answers)


def run(source, target, replay):
    torch.set_num_threads(1)
    selected = [r for r in rows(source) if r['arm'] in ('shared','bias')]
    require(len(selected) == 96, "missing checkpoint")
    pick = Random(308).randrange(96)
    path = target/'interventions.jsonl.gz'
    if replay:
        manifest = json.loads((target/'manifest.json').read_text())
        require(manifest['output'] == digest(path) and manifest['script'] == digest(__file__)
                and manifest['source'] == digest(source/'manifest.json'), "stale replay")
        with gzip.open(path) as f:
            previous = list(f)[pick].strip()
        result = cell(source, selected[pick])
        require(previous == raw(result), "different intervention")
        write(target/'replay.json',dict(index=pick, key=[result[k] for k in ('fold','seed','arm')],
                                      matched=True, sha256=sha256(previous).hexdigest()))
        print("Independent full intervention replay matched", pick)
        return
    target.mkdir(parents=True, exist_ok=True)
    require(not any(target.iterdir()), "choose a fresh output directory")
    results = [cell(source, row) for row in selected]
    path.write_bytes(gzip.compress(b''.join(raw(r)+b'\n' for r in results), mtime=0))
    write(target/'manifest.json',dict(checkpoints=len(results), caps=[6,12], pairs=PAIRS,
            verbs=VERBS, source=digest(source/'manifest.json'), output=digest(path),
            script=digest(__file__), torch=torch.__version__, dtype='float64',
            threads=torch.get_num_threads(), tolerance=TOL, replay_index=pick))
    print("Verified 96 states at two caps with six interventions and three control families")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('source', type=Path)
    p.add_argument('target', type=Path)
    p.add_argument('--replay', action='store_true')
    args = p.parse_args()
    run(args.source, args.target, args.replay)
