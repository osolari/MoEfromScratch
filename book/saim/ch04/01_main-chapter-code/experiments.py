"""C032 crossing of gate and quota on the frozen decoder's final branch."""
from math import comb

import torch
from step_06_decoder import converted, documents, load_dense, windows
from c032_records import close, loss, ordered_rows, require, save


def uniform_null(n=16, cap=4):
    """Earlier requests for the current ID have distribution Binomial(t, 1/4)."""
    tail = [sum(comb(t, i) * 3**(t-i) for i in range(cap, t+1)) / 4**t for t in range(n)]
    excess = 4 * sum((i-cap)*comb(n, i)*3**(n-i) for i in range(cap+1, n+1)) / 4**n
    close(sum(tail), excess, 'uniform excess identity', 0)
    return tail


@torch.no_grad()
def run_c032(folder):
    _, (_, valid) = ordered_rows(documents, windows)
    x, y = valid[:, :-1], valid[:, 1:]
    dense = load_dense()
    a = dense.blocks[0](dense.embed(x))
    block = dense.blocks[1]
    u = a + block.attn(block.norm1(a))
    z = block.norm2(u)
    f = block.ffn(z)
    scores = torch.stack([z[..., 0], -z[..., 0], z[..., 1], -z[..., 1]], -1)
    winner = scores.argmax(-1)
    p = (scores.max(-1).values - scores.logsumexp(-1)).exp()
    mask = winner[..., None] == torch.arange(4)
    keep = (mask.cumsum(1)*mask).sum(-1) <= 4
    cases = dict(dense=(True, None), unit=(True, None), unit_cap=(True, 4),
                 retained=(False, None), retained_cap=(False, 4))
    losses, models = {}, {}
    for name, (unit, c) in cases.items():
        model = dense if name == 'dense' else converted(dense, unit=unit, c=c)
        if name != 'dense':
            calls = []

            def record(module, inputs, outputs):
                _, route, support = outputs
                calls.append((route.ids, route.gates, support))

            hook = model.blocks[-1].ffn.layer.register_forward_hook(record)
            try:
                logits = model(x)
            finally:
                hook.remove()
            ids, gates, support = [torch.stack(xs) for xs in zip(*calls, strict=True)]
            require(torch.equal(ids, winner) and torch.equal(support, keep if c else torch.ones_like(keep)),
                    f'{name} requests or admissions')
            close((gates-p).abs().max().item(), 0, 'retained probability')
        else:
            logits = dense(x)
        scale = torch.ones_like(p) if unit else p
        if c:
            scale = scale * keep
        independent = dense.head(dense.norm(u + f*scale[..., None]))
        err = close((independent-logits).abs().max().item(), 0, 'reconstructed logits')
        losses[name] = loss(logits, y)
        models[name] = dict(nll=losses[name].mean().item(), logit_error=err, cap=c)
    null = uniform_null()
    change = {k: losses[k+'_cap'] - losses[k] for k in ('retained', 'unit')}
    for delta in change.values():
        close(delta[keep].abs().max().item(), 0, 'admitted-row change')
    rows = [dict(position=t, targets=len(y), rejected=int((~keep[:, t]).sum()),
                 uniform_rate=null[t], **{k: v[:, t].mean().item() for k, v in change.items()})
            for t in range(16)]
    require(sum(r['rejected'] for r in rows) == 2011, 'rejected total')
    for k, v in change.items():
        close(sum(r[k] for r in rows)/16, v.mean().item(), 'mean over positions')
    save(folder/'positions.csv', ' '.join(rows[0]), [r.values() for r in rows])
    save(folder/'targets.csv.gz', 'window position id probability keep ' + ' '.join(cases),
         ((*divmod(i, 16), e, gate, int(kept), *values)
          for i, (e, gate, kept, *values) in enumerate(zip(
              *(a.flatten().tolist() for a in [winner, p, keep, *losses.values()]), strict=True))))
    return dict(cells=list(cases), models=models, targets=y.numel(), positions=rows,
                requests=mask.sum((0, 1)).tolist(), served=mask[keep].sum(0).tolist(),
                rejected=int((~keep).sum()), uniform_rate=sum(null)/16,
                retained=change['retained'].mean().item(), unit=change['unit'].mean().item(),
                interaction=(change['retained']-change['unit']).mean().item(),
                loss_increased=int((change['retained'] > 0).sum()),
                loss_decreased=int((change['retained'] < 0).sum()))
