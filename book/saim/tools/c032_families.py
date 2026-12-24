"""Separate ID incidence, group incidence, gate mass and function exchange."""
import math

import torch

import compare_split
from c032_records import PANEL, REF, close, loss, match, ordered_rows, require, save


def incidence(chapter, ids, gates, labels):
    """Condition request shares on input category, before any rejection."""
    left, right = ids.sort(1).values.unbind(1)
    require(((left < 2) & (right >= 2)).all(), 'not exactly one A and one B')
    choices = dict(id=(ids, 4), family=(ids//2, 2), pair=((2*left+right-2).unsqueeze(1), 4))
    result = {}
    for key, (codes, count) in choices.items():
        counts, _, tv = chapter.usage(codes, labels, count)
        require(counts.sum() == codes.numel(), 'incidence denominator')
        result[key] = dict(counts=counts.tolist(), tv=tv.item())
    close(result['family']['tv'], 0, 'collapsed association', 0)
    weight = gates[ids < 2]
    result['gate_a'] = [weight[labels == c].mean().item() for c in range(3)]
    return result


@torch.no_grad()
def study(folder, reference, alphabet):
    import step_06_split_decoder as chapter

    _, (train, valid) = ordered_rows(chapter.documents, chapter.windows)
    require(torch.equal(valid[PANEL], chapter.validation()), 'panel mismatch')
    pool = set(map(tuple, train.tolist()))
    seen = torch.tensor([tuple(r) in pool for r in valid.tolist()])
    require(int(seen.sum()) == 411, 'wrong overlap groups')

    dense = chapter.load_dense()
    ordinary = chapter.convert(dense)
    swap = chapter.convert(dense, swap=True)
    x, y = valid[:, :-1], valid[:, 1:]
    a = ordinary.blocks[0](ordinary.embed(x))
    block = ordinary.blocks[1]
    u = a + block.attn(block.norm1(a))
    z = block.norm2(u)
    p = block.ffn.parts(z)
    q = swap.blocks[1].ffn.parts(z)
    for key in ['shared', 'ids', 'keep', 'gates']:
        require(torch.equal(getattr(p, key), getattr(q, key)), f'exchange changed {key}')
    require(p.keep.all() and p.keep.numel() == 20576, 'lost requests')
    for bank in [block.ffn.bank, swap.blocks[1].ffn.bank]:
        for index in (0, 2):
            for i, j in zip(bank[index].parameters(), bank[index+1].parameters(), strict=True):
                require(torch.equal(i, j), 'family copies differ')
    z0 = dense.blocks[1].ffn(z)
    dense_logits = dense(x)

    def head(branch):
        return ordinary.head(ordinary.norm(u + branch))

    half = torch.full_like(p.gates, .5)
    equal = p.shared + chapter.dispatch(z, block.ffn.bank, p.ids, half, 16)[0]
    midpoint = p.shared + (p.routed + q.routed)*.5
    checks = dict(equal=equal-z0, midpoint=midpoint-z0, logits=head(equal)-dense_logits,
                  ordinary=head(p.shared+p.routed)-ordinary(x),
                  swapped=head(q.shared+q.routed)-swap(x))
    error = {k: close(v.abs().max().item(), 0, k) for k, v in checks.items()}
    branches = dict(equal=equal, both=p.shared+p.routed, shared=p.shared, routed=p.routed,
                    neither=torch.zeros_like(z), swapped=q.shared+q.routed)
    values = dict(baseline=loss(dense_logits, y))
    values.update({k: loss(head(v), y) for k, v in branches.items()})

    labels = chapter.categories(x).reshape(-1, 16)
    ids, gates = p.ids.reshape(-1, 16, 2), p.gates.reshape(-1, 16, 2)
    groups = dict(panel=PANEL, all=slice(None), seen=seen, absent=~seen)
    results = {}
    gaps = values['both'] - values['swapped']
    for name, ix in groups.items():
        selected = gaps[ix]
        averages = {k: v[ix].mean().item() for k, v in values.items()}
        results[name] = dict(windows=len(selected), targets=selected.numel(), nll=averages,
                             gap=selected.mean().item(), positive=int((selected > 0).sum()),
                             negative=int((selected < 0).sum()),
                             incidence=incidence(chapter, ids[ix].reshape(-1, 2),
                                                 gates[ix].reshape(-1, 2), labels[ix].flatten()))
    close(sum(results[k]['gap']*results[k]['windows'] for k in ['seen', 'absent']) / len(valid),
          results['all']['gap'], 'exchange strata')
    require(results['panel']['incidence']['family']['counts'] == [[27, 27], [39, 39], [62, 62]],
            'panel category counts')
    # Compare every field on all 128 published targets against the scalar construction.
    raw = [[*divmod(t, 16), lab, i, j, g, *losses] for t, (lab, (i, j), g, *losses) in
           enumerate(zip(labels.flatten().tolist(), p.ids.tolist(), p.gates[:, 0].tolist(),
                         *(v.flatten().tolist() for v in values.values()), strict=True))]
    save(folder/'targets.csv.gz', ' '.join(compare_split.FIELDS), raw)
    archived = compare_split.load(REF/'ch08/decoder.csv')
    scalar, sweep, _ = reference()
    error['panel'] = 0.
    for old, direct in zip(archived, scalar, strict=True):
        index = PANEL[old['window']] * 16 + old['position']
        fresh = dict(zip(compare_split.FIELDS, raw[index], strict=True))
        require(direct[:2] == [old['window'], old['position']], 'reference coordinate')
        for source in (old, dict(zip(compare_split.FIELDS, direct, strict=True))):
            diff = match(source, fresh, compare_split.FIELDS[2:])
            error['panel'] = max(diff, error['panel'])

    # Both mixtures differ from the midpoint by opposite signed perturbations.
    direction = (p.routed - q.routed)*.5
    curve = []
    for t, scalar_nll in sweep:
        nll = loss(head(midpoint + t*direction), y)
        row = [t, *(nll[ix].mean().item() for ix in groups.values())]
        close(row[1], scalar_nll, 'panel gate sweep')
        curve.append(row)
    require([r[0] for r in curve] == [k/8 for k in range(-8, 9)], 'sweep settings')
    save(folder/'interpolation.csv', 't ' + ' '.join(groups), curve)
    for i, name in [(0, 'swapped'), (8, 'baseline'), (16, 'both')]:
        close(curve[i][2], values[name].mean().item(), name)
    panel = gaps[PANEL]
    omitted = (panel.sum()-panel.sum(1))/112
    remove_one = (panel.sum()-panel)/127
    t = 12
    window = PANEL[6]
    text = ''.join(alphabet[k] for k in valid[window].tolist())
    require(window == 66 and text[:t+1] == 'eli finds a g' and text[t+1] == 'r' and
            int(labels[window, t]) == 2, 'prefix and target')
    probabilities = {}
    for kind in ['both', 'swapped']:
        prob = math.exp(-values[kind][window, t].item())
        logits = head(branches[kind])[window, t]
        close(prob, logits.softmax(0)[y[window, t]].item(), 'target probability')
        probabilities[kind] = prob
    return dict(cells=list(groups), groups=results, max_error=error,
                deletion=dict(window_gaps=panel.mean(1).tolist(), omitted=omitted.tolist(),
                              smallest_target_omission=remove_one.min().item()),
                highlighted=dict(window=window, position=t, prefix=text[:t+1], target=text[t+1],
                                 category='other', probabilities=probabilities))
