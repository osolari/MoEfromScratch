"""C032 exposure controls. Run via book/saim/tools/c032_early.py."""
import json

import torch
from step_05_train import DenseLM, batch, documents, encode, windows
from c032_records import REF, close, loss, ordered_rows, require, save

SEEDS = (17, 29, 43, 61, 83)


def sample_schedule(train):
    """Record the window indices and verify each draw through the original sampler."""
    stream = torch.Generator().manual_seed(22)
    replay = torch.Generator().manual_seed(22)
    draws = []
    for _ in range(200):
        ids = torch.randint(len(train), (16,), generator=stream)
        x, y = batch(train, 16, replay)
        require(torch.equal(train[ids, :-1], x) and torch.equal(train[ids, 1:], y),
                'the archived sampling recipe changed')
        draws.extend(ids.tolist())
    return draws


def matches(source, rows):
    """At column t the lookup includes the prefix through t AND the target t+1."""
    columns = []
    for width in range(2, 18):
        keys = {r[:width] for r in source}
        columns.append([r[:width] in keys for r in rows])
    flags = torch.tensor(columns).T
    require((flags[:, 1:] <= flags[:, :-1]).all(), 'non-nested matches')
    return flags


def strata(nll, mask):
    mask = mask.expand_as(nll)
    groups = {}
    for label, flag in [('matched', mask), ('absent', ~mask)]:
        values = nll[flag]
        groups[label] = dict(targets=values.numel(),
                             mean=values.mean().item() if values.numel() else None)
    denominator = sum(r['targets'] for r in groups.values())
    require(denominator == nll.numel(), 'incomplete strata')
    close(sum(r['targets'] * (r['mean'] or 0) for r in groups.values()) / denominator,
          nll.mean().item(), 'strata-weighted NLL')
    return groups


def once_per_target(model, valid, folder):
    records = []
    for offset in range(1, max(map(len, valid))):
        rows = [(i, encode(doc[max(0, offset-16):offset+1]))
                for i, doc in enumerate(valid) if len(doc) > offset]
        x = torch.stack([v for _, v in rows])
        nll = loss(model(x[:, :-1])[:, -1], x[:, -1])
        records.extend((i, offset, min(offset, 16), ids[-1].item(), value)
                       for (i, ids), value in zip(rows, nll.tolist(), strict=True))
    keys = {(i, t) for i, t, *_ in records}
    require(len(keys) == len(records) == sum(len(s) - 1 for s in valid) == 2323, 'once denominator')
    save(folder/'once.csv.gz', 'document offset context_length target nll', records)
    return dict(targets=len(records), nll=sum(r[-1] for r in records)/len(records))


@torch.no_grad()
def run_c032(folder):
    state = torch.load(REF/'ch02/weights.pt', map_location='cpu', weights_only=True)
    model = DenseLM().double().eval()
    model.load_state_dict(state)
    archived = json.loads((REF/'ch02/metrics.json').read_text())['history'][-1]['valid_nll']
    summary = dict(cells=list(SEEDS), split_counts=[], stored_nll=archived,
                   sampler=dict(seed=22, steps=200, batch_size=16, replacement=True))
    schedule = []
    inputs = []
    for seed in SEEDS:
        (_, docs), (train, valid) = ordered_rows(documents, windows, seed)
        draws = sample_schedule(train)
        schedule.extend((seed, *divmod(i, 16), x) for i, x in enumerate(draws))
        held = list(map(tuple, valid.tolist()))
        pool = set(map(tuple, train.tolist()))
        sampled = set(map(tuple, train[draws].tolist()))
        require(sampled <= pool and len(draws) == 3200, 'invalid exposure source')
        masks = {'pool': matches(pool, held), 'draws': matches(sampled, held)}
        require((masks['draws'] <= masks['pool']).all(), 'sample exposure exceeds pool')
        record = dict(seed=seed, windows=len(valid), targets=valid[:, 1:].numel(),
                      train_windows=len(train), distinct_held=len(set(held)))
        for name, src in [('pool', pool), ('draws', sampled)]:
            mask = masks[name]
            record[name] = dict(unique_training_strings=len(src),
                                unique_held_matches=len(src & set(held)),
                                window_matches=mask[:, -1].sum().item(),
                                paired_matches=mask.sum().item(),
                                by_length=mask.sum(0).tolist())
        summary['split_counts'].append(record)
        if seed != 17:
            continue
        require((record['pool']['window_matches'], record['draws']['window_matches']) == (411, 388),
                'historical complete matches')
        nll = loss(model(valid[:, :-1]), valid[:, 1:])
        summary.update(rescored=nll.mean().item(), once=once_per_target(model, docs, folder))
        close(summary['rescored'], archived, 'single-precision reference', 1e-6)
        for name, mask in masks.items():
            summary[name] = dict(whole=strata(nll, mask[:, -1:]), prefix=strata(nll, mask),
                                 by_length=[strata(nll[:, i], mask[:, i]) for i in range(16)])
        summary['pool_only'] = strata(nll, masks['pool'] & ~masks['draws'])['matched']
        for i, row in enumerate(held):
            inputs.append((i, *row, int(masks['pool'][i].sum()), int(masks['draws'][i].sum()),
                           *nll[i].tolist()))
    save(folder/'sampling.csv.gz', 'seed step slot train_window', schedule)
    fields = ['window'] + [f'id{i}' for i in range(17)] + ['pool_length', 'draws_length']
    save(folder/'held.csv.gz', ' '.join(fields + [f'nll{i}' for i in range(16)]), inputs)
    return summary
