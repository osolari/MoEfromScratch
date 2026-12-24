"""Structural checks for the dispatch path, including padding and ordering."""
from itertools import product
import math

import pytest
import torch
from torch.testing import assert_close

from step_01_requests import example, make_bank, requests
from step_02_groups import group
from step_03_pack import capacity, pack, plan
from step_04_combine import dispatch, execute, unpack


def test_known_record_table_and_inverse():
    z, ids, w = example()
    assert z.shape == (2, 3, 4) and ids.shape == w.shape == (6, 2)
    assert requests(ids, 2, 4).tolist() == [1, 3, 0, 2, 1, 2, 5, 7, 5, 4, 7, 6]
    order, counts, rank = group(ids, 2, 4)
    assert counts.tolist() == [1, 2, 2, 1, 1, 2, 1, 2]
    assert order.tolist() == [2, 0, 4, 3, 5, 1, 9, 6, 8, 11, 7, 10]
    assert rank.tolist() == [0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1]
    inverse = order.argsort()
    assert inverse.tolist() == [1, 5, 0, 3, 2, 4, 7, 10, 8, 6, 11, 9]
    assert_close(w.flatten()[order][inverse], w.flatten(), rtol=0, atol=0)


@pytest.mark.parametrize("b,e", [(0, 4), (True, 4), (1, 0), (1, 4.), (4, 4)])
def test_bad_group_dimensions(b, e):
    with pytest.raises(ValueError):
        requests(example()[1], b, e)


@pytest.mark.parametrize("bad", [
    torch.zeros(3, dtype=torch.long), torch.empty((0, 2), dtype=torch.long),
    torch.tensor([[0., 1.]]), torch.tensor([[-1, 2]]), torch.tensor([[4, 2]]),
    torch.tensor([[0, 1, 0]]), torch.tensor([[True, False]])])
def test_bad_expert_ids(bad):
    with pytest.raises(ValueError):
        group(bad, 1, 4)


def test_group_starts_include_empty_interior_and_trailing_groups():
    ids = torch.tensor([[1], [1], [0], [2]])
    order, counts, rank = group(ids, 2, 4)
    assert counts.tolist() == [0, 2, 0, 0, 1, 0, 1, 0]
    assert order.tolist() == [0, 1, 2, 3]
    assert rank.tolist() == [0, 1, 0, 0]


@pytest.mark.parametrize("c", [0, -1, 1.0, True, None])
def test_integer_limits_only(c):
    with pytest.raises(ValueError):
        plan(example()[1], 2, 4, c)


@pytest.mark.parametrize("t,k,e,factor", [
    (0, 2, 4, 1), (1, True, 4, 1), (1, 1, 0, 1), (1, 4, 3, 1),
    (3, 2, 4, True), (3, 2, 4, "1"), (3, 2, 4, -1), (3, 2, 4, 0),
    (3, 2, 4, math.nan), (3, 2, 4, math.inf)])
def test_invalid_factor_inputs(t, k, e, factor):
    with pytest.raises(ValueError):
        capacity(t, k, e, factor)


def test_capacity_ceilings_by_integer_arithmetic():
    assert capacity(25, 1, 4, 1.12) == 7
    assert capacity(12, 2, 4, 1.25) == 8
    for t, e, cents in product(range(1, 26), range(1, 7), [1, 75, 100, 112, 125, 200]):
        for k in range(1, e+1):
            denom = 100*e
            assert capacity(t, k, e, cents/100) == (t*k*cents + denom-1)//denom


@pytest.mark.parametrize("factor,drops,unused", [(1., 4, 4), (1.25, 2, 10)])
def test_twelve_row_capacity_example(factor, drops, unused):
    ids = torch.tensor([[0, 1]]*5 + [[0, 2]]*3 + [[0, 3]]*2 + [[1, 2], [2, 3]])
    c = capacity(len(ids), 2, 4, factor)
    assert group(ids, 1, 4).counts.tolist() == [10, 6, 5, 3]
    p = plan(ids, 1, 4, c)
    assert p.addr.unique().numel() == p.r.numel() == 24-drops
    assert 4*c-p.r.numel() == unused


def sequential(ids, batch, experts, c):
    """Place requests in simple counters and read the occupied addresses."""
    n, k = ids.shape
    slots = [None]*(batch*experts*c)
    for row, line in enumerate(ids.tolist()):
        for j, expert in enumerate(line):
            start = ((row//(n//batch))*experts + expert)*c
            for address in range(start, start+c):
                if slots[address] is None:
                    slots[address] = row*k+j
                    break
    return [(a, r) for a, r in enumerate(slots) if r is not None]


@pytest.mark.parametrize("b,t,e,k,c", [
    (1, 1, 1, 1, 1), (2, 3, 5, 3, 1), (3, 2, 4, 1, 4),
    (3, 7, 5, 2, 3), (4, 5, 5, 5, 2), (2, 17, 4, 2, 17)])
def test_slot_addresses_against_sequential_counters(b, t, e, k, c):
    generator = torch.Generator().manual_seed(33)
    ids = torch.rand(b*t, e, generator=generator).argsort(1)[:, :k]
    p = plan(ids, b, e, c)
    actual = list(zip(p.addr.tolist(), p.r.tolist(), strict=True))
    assert actual == sequential(ids, b, e, c)
    assert torch.unique(p.r).numel() == len(p.r)
    assert torch.equal(p.keep.flatten().nonzero().flatten(), p.r.sort().values)
    assert p.keep.sum() + (~p.keep).sum() == b*t*k


def test_known_addresses_and_repeated_input_rows():
    z, ids, w = example()
    p = plan(ids, 2, 4, 1)
    assert p.r.tolist() == [2, 0, 3, 1, 9, 6, 11, 7]
    assert p.addr.tolist() == list(range(8))
    assert p.keep.sum(1).tolist() == [2, 2, 0, 2, 1, 1]
    x = pack(z, p, 4, 1)
    assert x.shape == (2, 4, 1, 4)
    assert x[:, :, 0, 0].tolist() == [[2., 1., 2., 1.], [5., 4., 6., 4.]]
    full = plan(ids, 2, 4, 2)
    assert full.addr.tolist() == [0, 2, 3, 4, 5, 6, 8, 10, 11, 12, 14, 15]
    assert full.keep.all()


def test_padding_never_reaches_the_answer_or_the_gradient():
    z, ids, w = example()
    p = plan(ids, 2, 4, 3)
    slots = pack(z, p, 4, 3)
    pad = torch.ones(24, dtype=torch.bool)
    pad[p.addr] = False
    assert slots.reshape(-1, 4)[pad].count_nonzero() == 0
    # Even if the padded answers are NaNs, only admitted slots may be read.
    values = execute(slots, make_bank()).detach()
    expected = unpack(values, w, p)
    values.reshape(-1, 4)[pad] = math.nan
    values.requires_grad_()
    actual = unpack(values, w, p)
    assert_close(actual, expected, rtol=0, atol=0)
    grad, = torch.autograd.grad(actual.sum(), values)
    assert not grad.reshape(-1, 4)[pad].count_nonzero()
    assert_close(grad.reshape(-1, 4)[p.addr, 0], w.flatten()[p.r])


def test_accepted_zero_inputs_are_distinct_from_padding():
    z, ids, _ = example()
    p = plan(ids, 2, 4, 2)
    assert p.keep.sum().item() == 12
    slots = pack(torch.zeros_like(z), p, 4, 2)
    assert not slots.count_nonzero()
    assert len(p.addr) < slots.numel()//z.shape[-1]


@pytest.mark.parametrize("c,multipliers", [
    (1, [2.4, 1.8, 0., 2.6, .1, 1.2]), (2, [2.4, 1.8, 2.49, 2.6, 1.9, 3.6])])
def test_unequal_answers_and_partial_paths(c, multipliers):
    z, ids, w = example()
    f, keep = dispatch(z, make_bank(), ids, w, c)
    scales = z.new_tensor(multipliers).reshape(2, 3, 1)
    expected = scales * z.square() * z.sigmoid()
    assert_close(f, expected, atol=1e-12, rtol=0)
    if c == 1:
        assert keep[4].tolist() == [False, True]
        assert_close(f[1, 1, 1], z.new_tensor(.1/(1+math.exp(-1))))


def test_independent_window_quotas_change_the_answer():
    z, ids, w = example()
    bank = make_bank()
    separate, a = dispatch(z, bank, ids, w, 1)
    joint, b = dispatch(z.reshape(1, 6, 4), bank, ids, w, 1)
    assert a.sum().item() == 8 and b.sum().item() == 4
    assert_close(separate[0], joint[0, :3])
    assert not joint[0, 3:].count_nonzero()
    assert separate[1].count_nonzero() > 0


def test_gates_must_be_finite_and_have_one_entry_per_request():
    z, ids, w = example()
    bank = make_bank()
    for invalid in [w[:, 0], w.long(), w*math.nan, w*math.inf]:
        with pytest.raises(ValueError):
            dispatch(z, bank, ids, invalid, 1)


def test_plan_rejects_reused_addresses_under_a_different_layout():
    z, ids, w = example()
    p = plan(ids, 2, 4, 1)
    assert p.layout == (2, 3, 4, 1)
    for reshaped, experts, quota in ((z, 4, 2), (z, 2, 2),
                                      (z.reshape(1, 6, 4), 4, 1)):
        with pytest.raises(ValueError, match="layout"):
            pack(reshaped, p, experts, quota)
    output = execute(pack(z, p, 4, 1), make_bank())
    with pytest.raises(ValueError, match="layout"):
        unpack(output.reshape(2, 2, 2, 4), w, p)


def test_failures_on_changed_token_and_expert_counts():
    z, ids, w = example()
    p = plan(ids, 2, 4, 2)
    with pytest.raises(ValueError):
        pack(z[:, :2], p, 4, 2)
    with pytest.raises(ValueError):
        execute(pack(z, p, 4, 2)[:, :3], make_bank())
    with pytest.raises(ValueError):
        dispatch(z.flatten(0, 1), make_bank(), ids, w, 2)
