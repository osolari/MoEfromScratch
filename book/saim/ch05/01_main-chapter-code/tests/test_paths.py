"""Check selection, gate derivatives, dispatch and load statistics on CPU."""
from itertools import permutations
import json
from math import exp, log
import random

import pytest
import torch
from torch.testing import assert_close

from step_01_paths import ROOT, example, make_bank, select
from step_02_gates import normalize, route
from step_03_combine import admit, combine, token_loop
from step_04_compare import compare, measure
from step_05_stable import from_logits


def test_paths_keep_the_row_and_slot_axes():
    z, a = example()
    assert z.shape == (1, 4, 2) and a.shape == (4, 4)
    ids, w = route(a)
    assert ids.dtype == torch.long and w.dtype == torch.float64
    assert ids.tolist() == [[1, 3], [0, 2], [1, 2], [1, 3]]
    assert_close(w, a.new_tensor([[.8, .2], [.6, .4], [.51, .49], [.7, .3]]))
    single, unit = route(a, 1)
    assert_close(single, ids[:, :1])
    assert_close(unit, a.new_ones(4, 1))
    all_ids, all_w = route(a[:1], 4)
    assert all_ids.tolist() == [[1, 3, 2, 0]]
    assert_close(all_w, a.new_tensor([[.64, .16, .12, .08]]))


def test_lowest_id_wins_at_the_cutoff():
    x = torch.tensor([[1., 2., 1., 1.], [0., 0., 0., 0.]])
    assert select(x).tolist() == [[1, 0], [0, 1]]
    assert select(x, 4).tolist() == [[1, 0, 2, 3], [0, 1, 2, 3]]


@pytest.mark.parametrize("k", [0, 5, True, 2.0])
def test_invalid_fanout(k):
    with pytest.raises(ValueError):
        select(example()[1], k)


@pytest.mark.parametrize("bad", [torch.ones(4), torch.empty(0, 4),
                                 torch.ones(1, 2, 1), torch.tensor([[1, 2]])])
def test_invalid_score_matrix(bad):
    for op in (select, normalize, from_logits):
        with pytest.raises(ValueError):
            op(bad)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_input_is_rejected_even_outside_top_two(value):
    x = torch.tensor([[2., 1., value]])
    for op in (route, normalize, from_logits):
        with pytest.raises(ValueError):
            op(x)


def test_zero_and_negative_affinities():
    assert_close(normalize(torch.tensor([[1., 0.]])), torch.tensor([[1., 0.]]))
    for x in (torch.tensor([[0., 0.]]), torch.tensor([[.6, .4, -.1]])):
        with pytest.raises(ValueError):
            route(x)


@pytest.mark.parametrize("scale", [1e-300, 1., 1e300])
def test_common_scale_has_no_effect(scale):
    x = torch.tensor([[4., 1.], [3., 2.]], dtype=torch.float64)
    assert_close(normalize(x * scale), x.new_tensor([[.8, .2], [.6, .4]]),
                 rtol=0, atol=2e-15)


def test_no_overflow_from_summing_large_affinities():
    a = torch.tensor([[1.6e308, 8e307]], dtype=torch.float64)
    assert_close(normalize(a), a.new_tensor([[2/3, 1/3]]), atol=1e-15, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16,
                                   torch.float32, torch.float64])
def test_saturated_logits_keep_their_order(dtype):
    x = torch.tensor([[-1000., -1001., -1002.], [100., 101., -2.]],
                     dtype=dtype)
    # bfloat16 cannot distinguish the first two values near -1000.
    if dtype == torch.bfloat16:
        x[0] = x.new_tensor([-120., -121., -122.])
    ids, w = from_logits(x)
    assert ids.tolist() == [[0, 1], [1, 0]]
    assert w.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    p = 1/(1+exp(-1))
    assert_close(w, w.new_tensor([[p, 1-p], [.5, .5]]), atol=1e-6, rtol=0)
    assert normalize(x.new_tensor([[4., 1.]])).dtype == w.dtype


def test_logsigmoid_pair_has_the_expected_derivative():
    x = torch.tensor([[.3, -.6, -2.]], dtype=torch.float64, requires_grad=True)
    _, w = from_logits(x)
    a, b = 1/(1+exp(-.3)), 1/(1+exp(.6))
    p = a/(a+b)
    grad, = torch.autograd.grad(w[0, 0], x)
    expected = x.new_tensor([[1-a, -(1-b), 0.]]) * p * (1-p)
    assert_close(grad, expected, rtol=0, atol=1e-14)
    assert torch.autograd.gradcheck(lambda t: from_logits(t)[1], (x,))


def test_positive_score_derivative_on_row_zero():
    z, a = example()
    ids, w = route(a.requires_grad_())
    y = combine(z, make_bank(), ids, w, admit(ids, 4))
    da, = torch.autograd.grad(y[0, 0, 0], a)
    # d(sum a_i*v_i / sum a_i)/da_j = (v_j-y)/sum a_i.
    expected = torch.zeros_like(a)
    expected[0, 1] = -.4/(1+exp(-1))
    expected[0, 3] = 1.6/(1+exp(-1))
    assert_close(da, expected, rtol=0, atol=1e-14)
    assert abs((a[0] @ da[0]).item()) < 1e-14


@pytest.mark.parametrize("c", [0, -1, True, 1.5])
def test_admission_requires_a_whole_positive_quota(c):
    with pytest.raises(ValueError):
        admit(torch.tensor([[0, 1]]), 4, c)


@pytest.mark.parametrize("ids", [torch.tensor([[1, 1]]), torch.tensor([[-1, 2]]),
                                 torch.tensor([[0, 4]]), torch.tensor([0, 1]),
                                 torch.tensor([[0., 1.]]), torch.empty(0, 2, dtype=torch.long)])
def test_invalid_request_ids(ids):
    with pytest.raises(ValueError):
        admit(ids, 4, 2)


def first_come(ids, c):
    used, accepted = [0] * 4, []
    for pair in ids.tolist():
        row = []
        for e in pair:
            row.append(c is None or used[e] < c)
            used[e] += 1
        accepted.append(row)
    return torch.tensor(accepted)


@pytest.mark.parametrize("c", [None, 1, 2, 3])
def test_all_orders_against_a_sequential_counter(c):
    ids, w = route(example()[1])
    for order in permutations(range(4)):
        perm = list(order)
        paths, weights = ids[perm], w[perm]
        mask = first_come(paths, c)
        assert_close(admit(paths, 4, c), mask)
        stats = measure(paths, weights, mask, 4)
        assert stats["loads"] == [1, 3, 2, 2]
        assert stats["dropped"] == stats["partial"] + 2*stats["empty"]
        assert stats["entropy"] == pytest.approx(
            -sum(p*log(p) for p in [1/8, 3/8, 2/8, 2/8]))
        assert stats["lost"] == pytest.approx(1-(weights*mask).sum().item()/4)


@pytest.mark.parametrize("c", [None, 1, 2])
def test_grouped_forward_and_backward_match_token_loop(c):
    z, a = example()
    z, a = z.requires_grad_(), a.requires_grad_()
    bank = make_bank()
    ids, w = route(a)
    keep = admit(ids, 4, c)
    grouped = combine(z, bank, ids, w, keep)
    expected = token_loop(z, bank, ids, w, first_come(ids, c))
    assert_close(grouped, expected, atol=1e-13, rtol=0)
    # An asymmetric sensitivity detects swaps that disappear in a total sum.
    sensitivity = z.new_tensor([[[3, -1], [-2, 5], [7, 4], [-8, 6]]])
    params = (z, a, *bank.parameters())
    dg = torch.autograd.grad(grouped, params, sensitivity, retain_graph=True)
    dt = torch.autograd.grad(expected, params, sensitivity)
    for actual, ref in zip(dg, dt, strict=True):
        assert_close(actual, ref, rtol=0, atol=1e-12)


def test_filter_before_calling_an_expert():
    z, a = example()
    ids, w = route(a)
    bank, calls = make_bank(), []
    handles = [f.register_forward_pre_hook(
        lambda mod, args, e=e: calls.append((e, args[0].tolist())))
        for e, f in enumerate(bank)]
    try:
        combine(z, bank, ids, w, admit(ids, 4, 2))
        expected = [[1], [0, 2], [1, 2], [0, 3]]
        assert sorted(calls) == [(e, z[0, rows].tolist()) for e, rows in enumerate(expected)]
        calls.clear()
        combine(z, bank, ids[:, :1], w[:, :1], admit(ids[:, :1], 4))
        assert sorted(e for e, _ in calls) == [0, 1]
    finally:
        for handle in handles:
            handle.remove()


def test_admitted_path_preserves_gradient_through_both_scores():
    z, a = example()
    bank = make_bank()
    ids, w = route(a.requires_grad_())
    keep = admit(ids, 4, 2)
    assert keep.tolist() == [[True, True]] * 3 + [[False, True]]
    y = combine(z, bank, ids, w, keep)
    full = bank[3](z[0, 3])
    assert_close(y[0, 3], .3*full)
    grad, = torch.autograd.grad(y[0, 3, 1], a)
    # The rejected score still occurs in the original gate denominator.
    assert_close(grad[3], a.new_tensor([0., -.3, 0., .7]) * full[1],
                 atol=1e-13, rtol=0)
    assert not grad[:3].count_nonzero()


def test_fully_rejected_rows_lose_only_the_branch():
    z, a = example()
    ids, w = route(a)
    keep = admit(ids, 4, 1)
    assert keep.sum(1).tolist() == [2, 2, 0, 0]
    f = combine(z.requires_grad_(), make_bank(), ids, w, keep)
    assert not f[0, 2:].count_nonzero()
    grad, = torch.autograd.grad((z+f)[0, 2:].sum(), z)
    assert_close(grad[:, :2], torch.zeros_like(z[:, :2]))
    assert_close(grad[:, 2:], torch.ones_like(z[:, 2:]))


def test_shape_and_mask_checks():
    z, a = example()
    ids, w = route(a)
    keep, bank = admit(ids, 4), make_bank()
    for weights, mask in ((w[:, :1], keep), (w, keep[:-1]), (w, keep.long())):
        with pytest.raises(ValueError):
            combine(z, bank, ids, weights, mask)


def test_worked_and_seeded_comparisons_match_the_scalar_record():
    _, a = example()
    rng = random.Random(17)
    sample = a.new_tensor([[rng.randint(1, 99) for _ in range(4)] for _ in range(16)])
    expected = json.loads((ROOT / "reference/ch05/comparison.json").read_text())
    for name, scores in (("worked", a), ("sampled", sample)):
        got = compare(scores)
        for result, ref in zip(got, expected[name], strict=True):
            assert result.keys() == ref.keys()
            for key, value in ref.items():
                if isinstance(value, float):
                    assert result[key] == pytest.approx(value, abs=1e-13, rel=0)
                else:
                    assert result[key] == value
    with pytest.raises(ValueError):
        compare(a[:3])
