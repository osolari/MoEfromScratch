"""C032 parallel scalar and packed router trajectories for Chapters 7 and 9."""
import csv
from statistics import mean

import torch
import audit_training as scalar
from c032_records import PANEL, REF, close, grid, match, ordered_rows, require, save


def data(folder):
    from step_01_demand import documents, windows
    from step_03_objective import batches
    _, rows = ordered_rows(documents, windows)
    small = batches()
    for whole, panel in zip(rows, small, strict=True):
        require(torch.equal(whole[PANEL], panel), 'panel window order')
    pool = set(map(tuple, rows[0].tolist()))
    train, valid = [set(map(tuple, x.tolist())) for x in small]
    require(not train & valid and sum(tuple(x) in pool for x in small[1].tolist()) == 7,
            'panel overlap')
    save(folder/'panels.csv', 'split window ' + ' '.join('id'+str(i) for i in range(17)),
         ([name, i, *row] for name, panel in zip(['train', 'valid'], small, strict=True)
          for i, row in zip(PANEL, panel.tolist(), strict=True)))
    return small


def scores_and_routes(chapter, reader, model, panel, alpha, beta):
    """Independently collect each tensor decision on the same unmodified state."""
    x = panel[:, :-1]
    if chapter == 7:
        from step_03_objective import capture
        batch = reader.objective(model, panel, alpha, beta)
        metrics = reader.snapshot(batch)
        with torch.no_grad():
            _, _, ids, keep = capture(model, x)
        result, counts = batch, None
    else:
        total, counts, metrics = reader.measure(model, panel, alpha)
        with torch.no_grad():
            a = model.blocks[0](model.embed(x))
            block = model.blocks[-1]
            z = block.norm2(a + block.attn(block.norm1(a)))
            parts = block.ffn.parts(z)
            ids, keep = parts.ids, parts.keep
        result = {'total_loss': total}
    require(ids.shape == keep.shape == (128, 2) and (ids[:, 0] != ids[:, 1]).all(),
            'expected 128 distinct top-two requests')
    require(sum(metrics[f'm{e}'] for e in range(4)) == 256 and
            metrics['dropped'] == int((~keep).sum()), 'request denominator')
    close(metrics['total'], metrics['lm'] + alpha*metrics['aux'] + beta*metrics.get('z', 0),
          'objective accounting')
    paths = [(*pair, *bits) for pair, bits in zip(ids.tolist(), keep.tolist(), strict=True)]
    return metrics, paths, result, counts


def encoded(paths):
    """One byte per target, low bits store the two admission decisions."""
    return bytes(16*i + 4*j + 2*left + right for i, j, left, right in paths).hex()


def archive_error(chapter, rows, arms):
    """Require every original cell to match the archived scalar record."""
    present = grid(rows, dict(run=list(arms), step=range(21), split=['train', 'valid']))
    checks = [('training', list(scalar.ARMS))] if chapter == 7 else [
        ('runs', ['task', 'bias', 'aux']), ('rates', [k for k in arms if k != 'aux'])]
    err = 0.
    for table, labels in checks:
        with (REF/f'ch{chapter:02}/{table}.csv').open() as f:
            saved = list(csv.DictReader(f))
        for old in saved:
            if table == 'rates':
                rate = float(old.pop('rate'))
                old['run'], = [k for k in labels if arms[k][1] == rate]
            old['step'] = int(old['step'])
        records = grid(saved, dict(run=labels, step=range(21), split=['train', 'valid']))
        for key, old in records.items():
            err = max(err, match(old, present[key], set(old)-{'run', 'split', 'step'}))
    return err


def compare(chapter, reader, arms, folder, feedback=None):
    inputs = data(folder)
    w = scalar.weights()
    panels = scalar.prepare(w)
    if chapter == 9:
        panels = [feedback.split_panel(p, w) for p in panels]
    rows, independent, weights, codes = [], [], [], []
    peak = dict(metrics=0., gradient=0., state=0.)
    resets = {}
    for run, (alpha, gain) in arms.items():
        beta, gamma = (gain, 0.) if chapter == 7 else (0., gain)
        model = reader.build()
        layer = model.blocks[-1].ffn
        if chapter == 7:
            weight = layer.layer.router.proj.weight
            opt = reader.optimizer(model)
        else:
            weight = layer.router.weight
            bias = reader.RouterBiasState(layer)
            opt = reader.optimizer(layer)
        require(weight.dtype == torch.float64 and weight.shape == (4, 32)
                and [id(p) for p in model.parameters() if p.requires_grad] == [id(weight)],
                'router must be the only trainable weight')
        state = scalar.initial(), [0.]*4
        for step in range(21):
            weight_error = (weight.detach()-weight.new_tensor(state[0])).abs().max().item()
            peak['state'] = max(peak['state'], close(weight_error, 0, 'router state'))
            if step in (0, 20):
                weights.extend([run, step, i, state[1][i], *row]
                               for i, row in enumerate(weight.detach().tolist()))
            for n, split in enumerate(['train', 'valid']):
                training = n == 0
                model.train(training)
                if chapter == 7:
                    expected, grad, decisions = scalar.evaluate(
                        state[0], panels[n], w, alpha, beta, training)
                    baseline = [(*pair, *(x != 0 for x in mul)) for pair, mul in decisions]
                else:
                    expected, grad, baseline = feedback.evaluate(
                        *state, panels[n], w, alpha, training)
                with torch.set_grad_enabled(training):
                    actual, paths, batch, counts = scores_and_routes(
                        chapter, reader, model, inputs[n], alpha, beta)
                require(paths == baseline, f'{run}/{step}/{split} decisions')
                peak['metrics'] = max(peak['metrics'], match(expected, actual, expected))
                key = dict(run=run, step=step, split=split)
                rows.append({**key, **actual})
                independent.append({**key, **expected})
                codes.append([run, step, split, encoded(paths)])
                if training:
                    train_batch, demands, train_grad, train_metrics = batch, counts, grad, expected
            if step < 20:
                model.train()
                reader.update(train_batch, opt)
                diff = (weight.grad - weight.new_tensor(train_grad)).abs().max().item()
                peak['gradient'] = max(peak['gradient'], close(diff, 0, 'router gradient'))
                if chapter == 7:
                    state = [[v - .1*d for v, d in zip(row, g, strict=True)]
                             for row, g in zip(state[0], train_grad, strict=True)], state[1]
                else:
                    if gamma:
                        reader.update_router_bias(bias, demands, gamma)
                    state = feedback.update(state, train_grad, train_metrics, gamma)
        if chapter == 9:
            # Reset only the accumulated offsets, without another gradient step.
            with torch.no_grad():
                layer.bias.zero_()
                reset, replay, _, _ = scores_and_routes(9, reader, model, inputs[1], alpha, 0.)
            target, _, trace = feedback.evaluate(state[0], [0.]*4, panels[1], w, alpha)
            require(trace == replay, 'offset ablation trace')
            peak['metrics'] = max(peak['metrics'], match(target, reset, target))
            changes = sum(set(a[:2]) != set(b[:2]) for a, b in zip(paths, replay, strict=True))
            resets[run] = dict(lm=reset['lm'], dropped=reset['dropped'], changed_sets=changes,
                               reset_minus_actual=reset['lm']-actual['lm'], replay=encoded(replay))
    err = archive_error(chapter, rows, arms)
    indexed = grid(rows, dict(run=list(arms), step=range(21), split=['train', 'valid']))
    for split in ['train', 'valid']:
        first = indexed['task', 0, split]
        for name in arms:
            require(all(indexed[name, 0, split][k] == v for k, v in first.items()
                        if k not in ('run', 'total')), 'different starting states')
    fields = reader.FIELDS
    for name, history in [('packed', rows), ('scalar', independent)]:
        save(folder/f'{name}.csv.gz', ' '.join(fields), ([r[k] for k in fields] for r in history))
    save(folder/'decisions.csv.gz', 'run step split ids_and_keep_hex', codes)
    save(folder/'routers.csv.gz', 'run step expert offset ' +
         ' '.join(f'w{i}' for i in range(32)), weights)
    report = dict(cells=list(arms), settings=arms, records=len(rows), per_pass_targets=128,
                  requests=256, max_error=peak, archive_error=err,
                  endpoints={k: indexed[k, 20, 'valid'] for k in arms})
    if resets:
        report['offset_reset'] = resets
    return report, indexed


def effects(report, pairs):
    rows = report['endpoints']
    out = {name: {k: rows[a][k] - rows[b][k] for k in ('lm', 'dropped')}
           for name, a, b in pairs}
    report['contrasts'] = out
    return out


def histories(report, rows):
    rates = {}
    for run, (_, rate) in report['settings'].items():
        if run == 'aux':
            continue
        tail = [rows[run, k, 'valid'] for k in range(15, 21)]
        series = {key: [r[key] for r in tail] for key in ('lm', 'dropped')}
        rates[str(rate)] = dict(tail=tail, per_state_mean={k: mean(v) for k, v in series.items()},
                                minimum={k: min(v) for k, v in series.items()},
                                maximum={k: max(v) for k, v in series.items()})
    report['rates'] = rates
    report['contrasts'] = {}
    for key in ('lm', 'dropped'):
        delta = [x[key]-y[key] for x, y in zip(rates['0.005']['tail'], rates['0.01']['tail'],
                                               strict=True)]
        report['contrasts'][key] = dict(tail=delta, average=mean(delta))
