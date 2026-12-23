"""Executable solutions to the twelve additional Chapter 1 exercises."""
import torch
from moefs_display import sci
from torch import nn
from step_01_dense import make_ffn, width8_inputs, dense_ffn_cost
from step_02_experts import example_scores, select_experts, equal_mix, selected_outputs
from step_03_weighted import story_inputs, story_experts, topk_gates, weighted_mix
from step_04_trace import trace_moe, check_trace
from step_05_config import DEFAULT


def width_sweep():
    x = width8_inputs()
    counts = []
    for h, expected in [(16, (256, 1024)), (64, (1024, 4096))]:
        ffn = make_ffn(8, h)
        p = sum(w.numel() for w in ffn.parameters())
        cost = dense_ffn_cost(8, h, 4)
        assert ffn(x).shape == x.shape
        assert (p, cost['macs_batch']) == expected
        assert cost['params'] == p
        counts.append((p, cost['macs_batch']))
    return counts


def relu_hand():
    ffn = make_ffn(2, 2)
    x = torch.tensor([[2., -1.]])
    with torch.no_grad():
        ffn[0].weight.copy_(torch.eye(2))
        ffn[2].weight.copy_(torch.tensor([[1., 2.], [-1., 3.]]))
    z = ffn[0](x)
    a = ffn[1](z)
    f = ffn[2](a)
    torch.testing.assert_close(z, x)
    torch.testing.assert_close(a, torch.tensor([[2., 0.]]))
    torch.testing.assert_close(f, torch.tensor([[2., -2.]]))
    return f.tolist()


def local_gradient():
    x = width8_inputs().requires_grad_(True)
    torch.manual_seed(2026)
    ffn = make_ffn(8, 32)
    grad, = torch.autograd.grad(ffn(x)[0, 0].sum(), x)
    torch.testing.assert_close(grad[0, 1:], torch.zeros_like(grad[0, 1:]), rtol=0, atol=0)
    return grad[0, 1:].abs().max().item()


def router_cost():
    p = dense_ffn_cost(8, 32, 4)['params']
    rows = []
    for e, expected in [(4, (2080, 1056)), (16, (8320, 1152))]:
        router = nn.Linear(8, e, bias=False)
        rp = sum(w.numel() for w in router.parameters())
        assert rp == 8 * e
        row = (e*p + rp, 2*p + rp)
        assert row == expected
        rows.append(row)
    return rows


def load_counts():
    s = example_scores()
    balanced = torch.bincount(select_experts(s, 2).flatten(), minlength=4)
    concentrated = torch.bincount(select_experts(s[:1].expand(4, -1), 2).flatten(), minlength=4)
    assert balanced.tolist() == [2, 2, 2, 2]
    assert concentrated.tolist() == [4, 0, 4, 0]
    assert balanced.sum() == concentrated.sum() == 8
    return balanced.tolist(), concentrated.tolist()


def lost_mass():
    x, s = story_inputs()
    experts = story_experts()
    ids, gates = topk_gates(s, 2)
    wrong = (s / s.sum(-1, keepdim=True)).gather(1, ids)
    output = (wrong[..., None] * selected_outputs(x, experts, ids)).sum(1)
    torch.testing.assert_close(wrong[0].sum(), torch.tensor(.85, dtype=x.dtype))
    torch.testing.assert_close(output[0], torch.tensor([3.3, 1.3], dtype=x.dtype))
    torch.testing.assert_close(output[0], .85 * weighted_mix(x, experts, ids, gates)[0, 0])
    try:
        weighted_mix(x, experts, ids, wrong)
    except ValueError:
        return output[0].tolist()
    raise AssertionError('Unnormalized gates were accepted.')


def equal_gates():
    x, s = story_inputs()
    experts = story_experts()
    old = select_experts(s, 2)
    flat = torch.zeros_like(s).scatter_(1, old, 1.)
    ids, gates = topk_gates(flat, 2)
    assert torch.equal(ids.sort(-1).values, old.sort(-1).values)
    torch.testing.assert_close(gates, torch.full_like(gates, .5))
    f = weighted_mix(x, experts, ids, gates)
    torch.testing.assert_close(f, equal_mix(x, experts, ids))
    return gates[0].tolist()


def score_scale():
    x, s = story_inputs()
    experts = story_experts()
    ids, gates = topk_gates(s, 2)
    ids2, gates2 = topk_gates(s * torch.tensor([2., 3., 4., 5.], dtype=s.dtype)[:, None], 2)
    assert torch.equal(ids, ids2)
    torch.testing.assert_close(gates, gates2)
    f = weighted_mix(x, experts, ids, gates)
    f2 = weighted_mix(x, experts, ids2, gates2)
    torch.testing.assert_close(f, f2)
    return (f-f2).abs().max().item()


def paired_permutation():
    x, s = story_inputs()
    experts = story_experts()
    trace = trace_moe(x, s, experts, 2)
    ids, gates = trace.ids.flip(-1), trace.gates.flip(-1)
    f = weighted_mix(x, experts, ids, gates)
    torch.testing.assert_close(f, trace.branch)
    check_trace(x, s, trace._replace(ids=ids, gates=gates, branch=f), 2)
    try:
        check_trace(x, s, trace._replace(gates=gates), 2)
    except AssertionError:
        return 'Joint permutation passed; gate-only rejected.'
    raise AssertionError('Gate-only permutation accepted.')


def residual_once():
    x, s = story_inputs()
    f = trace_moe(x, s, story_experts(), 2).branch
    y, wrong = x+f, x+2*f
    torch.testing.assert_close(y[0, 0], torch.tensor([100/17,43/17], dtype=x.dtype))
    torch.testing.assert_close(wrong[0, 0], torch.tensor([166/17,69/17], dtype=x.dtype))
    torch.testing.assert_close(wrong-y, f)
    return y[0, 0].tolist(), wrong[0, 0].tolist()


def gated_accounting():
    c = DEFAULT
    d, e, k, m = (c[n] for n in ('d_model','n_routed_experts','routed_experts_per_token','n_shared_experts'))
    pr, ps = 3*d*c['routed_expert_hidden_dim'], 3*d*c['shared_expert_hidden_dim']
    stored = e*pr + m*ps + d*e
    active = k*pr + m*ps + d*e
    assert (e*pr, m*ps, d*e) == (12582912, 3145728, 8192)
    assert (stored, active) == (15736832, 4726784)
    return stored, active, k/e, active/stored


def selection_bias():
    s = torch.tensor([[.6,.5,.2]], dtype=torch.float64)
    b = torch.tensor([0.,-.4,.35], dtype=s.dtype)
    old = select_experts(s, 2)
    ids = select_experts(s+b, 2)
    v = s.gather(1, ids)
    gates = v/v.sum(-1, keepdim=True)
    bad = (s+b).gather(1, ids)
    bad = bad/bad.sum(-1, keepdim=True)
    assert old.tolist() == [[0,1]] and ids.tolist() == [[0,2]]
    torch.testing.assert_close(gates, torch.tensor([[.75,.25]], dtype=s.dtype))
    torch.testing.assert_close(bad, torch.tensor([[12/23,11/23]], dtype=s.dtype))
    return ids.tolist(), gates.tolist(), bad.tolist()


EXERCISES = (width_sweep, relu_hand, local_gradient, router_cost, load_counts,
             lost_mass, equal_gates, score_scale, paired_permutation,
             residual_once, gated_accounting, selection_bias)


def main():
    for fn in EXERCISES:
        places = 2 if fn in (local_gradient, score_scale) else 3
        print(f"{fn.__name__}: {sci(fn(), places)}")


if __name__ == '__main__':
    main()
