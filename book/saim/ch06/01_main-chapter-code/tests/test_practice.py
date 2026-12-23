"""PyTorch checks for Exercises 6.1–6.15.

Run from ch06/01_main-chapter-code with python -m pytest -q tests/test_practice.py.
The last two tests compare the routed decoder with the independent saved records.
"""
from copy import deepcopy
import csv
from fractions import Fraction
from math import ceil, exp, inf, nextafter

import pytest
import torch
from torch.nn.functional import cross_entropy
from torch.testing import assert_close

from step_01_requests import (ROOT, documents, example, load_dense,
                              make_bank, requests, windows)
from step_02_groups import group
from step_03_pack import capacity, pack, plan
from step_04_combine import dispatch, execute, unpack
from step_05_check import reference
from step_06_vectorized import converted


def test_06_01_recover_a_token_from_a_request():
    ids = torch.tensor([[0, 2]] * 15)
    groups = requests(ids, 3, 4)
    n, j = divmod(23, ids.size(1))
    b, t = divmod(n, 5)
    assert (n, b, t, j, groups[23].item()) == (11, 2, 1, 1, 10)
    addresses = torch.arange(15).reshape(3, 5)
    rows = addresses.flatten().repeat_interleave(2)
    assert (rows == addresses[b, t]).nonzero().flatten().tolist() == [22, 23]
    assert groups[22].item() == 8


def test_06_02_false_round_trip():
    z, ids, _ = example()
    swapped = z.transpose(0, 1)
    flat = swapped.reshape(-1, 4)
    assert_close(flat.reshape_as(swapped).transpose(0, 1), z)
    assert (flat[:, 0] - 1).tolist() == [0, 3, 1, 4, 2, 5]
    n = 8 // ids.size(1)
    b, t = divmod(n, z.size(1))
    assert flat[n, 0].item() == 3
    assert z[b, t, 0].item() == 5


def test_06_03_recover_the_inverse():
    z, ids, _ = example()
    order = group(ids, len(z), 4).order
    inverse = torch.empty_like(order)
    positions = torch.arange(order.numel())
    inverse[order] = positions
    assert inverse[[8, 9]].tolist() == [8, 6]
    assert order[6].item() == 9
    assert_close(order[inverse], positions)
    assert_close(inverse[order], positions)
    assert not torch.equal(order, inverse)


def test_06_04_absent_expert():
    ids = torch.tensor([[2, 0], [0, 2], [2, 3]])
    order, counts, rank = group(ids, 1, 4)
    assert counts.tolist() == [2, 0, 3, 1]
    assert (counts.cumsum(0) - counts).tolist() == [0, 2, 2, 5]
    assert order.tolist() == [1, 2, 0, 3, 4, 5]
    assert rank.tolist() == [0, 1, 0, 1, 2, 0]
    keep = plan(ids, 1, 4, 2).keep
    assert (~keep).flatten().nonzero().flatten().tolist() == [4]


def test_06_05_one_extra_place_per_expert():
    ids = torch.tensor([[0, 1]]*4 + [[0, 2]]*4 + [[0, 3]]*2 + [[1, 2], [1, 3]])
    assert ids.flatten().bincount().tolist() == [10, 6, 5, 3]
    z = torch.ones(1, 12, 4, dtype=torch.float64)
    bank = make_bank()
    per_row = sum(p.numel() for p in bank[0].parameters())
    records = []
    for c in (7, 8):
        p = plan(ids, 1, 4, c)
        slots = pack(z, p, 4, c)
        rows = slots.numel() // z.size(-1)
        used = p.r.numel()
        assert (slots[..., 0] != 0).sum().item() == used
        records.append((used, rows-used, rows*per_row, used*per_row))
    assert [r[:2] for r in records] == [(21, 7), (22, 10)]
    assert records[1][2] - records[0][2] == 192
    assert records[1][3] - records[0][3] == 48


def test_06_06_threshold_with_rational_endpoints():
    lo, hi = Fraction(7, 6), Fraction(4, 3)
    # The endpoints are exact rationals. The reader API takes decimal factors.
    assert [ceil(6 * f) for f in (lo, (lo+hi)/2, hi)] == [7, 8, 8]
    for x, result in [(lo, (7, 8)), (hi, (8, 9))]:
        below = nextafter(float(x), -inf)
        above = nextafter(float(x), inf)
        assert Fraction(str(below)) < x < Fraction(str(above))
        assert tuple(capacity(12, 2, 4, f) for f in (below, above)) == result


def test_06_07_a_quota_shared_by_mistake():
    z, ids, _ = example()
    separate = plan(ids, len(z), 4, 1).keep.flatten()
    pooled = plan(ids, 1, 4, 2).keep.flatten()
    assert separate.nonzero().flatten().tolist() == [0, 1, 2, 3, 6, 7, 9, 11]
    assert pooled.nonzero().flatten().tolist() == [0, 1, 2, 3, 4, 5, 7, 9]
    assert (separate & ~pooled).nonzero().flatten().tolist() == [6, 11]
    assert (pooled & ~separate).nonzero().flatten().tolist() == [4, 5]


def test_06_08_recover_a_partial_output():
    z, ids, w = example()
    u = 1/(1 + exp(-1))
    bank = make_bank()
    for c, multiplier in [(1, .1), (2, 1.9)]:
        out, keep = dispatch(z, bank, ids, w, c)
        assert out[1, 1, 1].item() == pytest.approx(multiplier*u, abs=1e-13, rel=0)
        if c == 1:
            assert keep[4].tolist() == [False, True]
            changed = w.clone()
            changed[4] = w[4] * keep[4] / w[4, 1]
            wrong = dispatch(z, bank, ids, changed, c)[0]
            error = (wrong - out)[1, 1, 1].item()
            assert error == pytest.approx(.9*u, abs=1e-13, rel=0)


def test_06_09_give_padded_slots_a_bias():
    z, ids, w = example()
    p = plan(ids, len(z), 4, 2)
    y = execute(pack(z, p, 4, 2), make_bank())
    flat = y.reshape(-1, z.size(-1))
    unused = torch.ones(len(flat), dtype=torch.bool)
    unused[p.addr] = False
    changed = flat.clone()
    changed[unused] = 7
    assert unused.sum().item() == 4 and (changed != flat).sum().item() == 16
    assert_close(unpack(changed.reshape_as(y), w, p), unpack(y, w, p), rtol=0, atol=0)


def test_06_10_detect_an_exchanged_gate():
    z, ids, w = example()
    bank = make_bank()
    changed = w.clone()
    changed[3] = w[3].flip(0)
    before, mask = dispatch(z, bank, ids, w, 1)
    after, same_mask = dispatch(z, bank, ids, changed, 1)
    assert_close(mask, same_mask)
    u = 1/(1 + exp(-1))
    assert before[1, 0, 1].item() == pytest.approx(2.6*u, abs=1e-13, rel=0)
    assert after[1, 0, 1].item() == pytest.approx(3.4*u, abs=1e-13, rel=0)
    assert (after - before)[1, 0, 1].item() == pytest.approx(.8*u, abs=1e-13, rel=0)


def test_06_11_check_a_gate_derivative():
    z, ids, w = example()
    u = 1/(1 + exp(-1))
    bank = make_bank()
    for normalize, expected in [(False, [0., u]), (True, [-.1*u, .9*u])]:
        s = w.clone().requires_grad_()
        gates = s / s.sum(1, keepdim=True) if normalize else s
        out, _ = dispatch(z, bank, ids, gates, 1)
        grad, = torch.autograd.grad(out[1, 1, 1], s)
        target = torch.zeros_like(s)
        target[4] = s.new_tensor(expected)
        assert_close(grad, target, rtol=0, atol=1e-13)


def test_06_12_decay_with_absent_and_zero_gradients():
    z, _, w = example()
    ids = torch.tensor([[0, 1]] * 6)
    slow = make_bank()
    fast = deepcopy(slow)
    a = slow[3].down.weight
    b = fast[3].down.weight
    original = a.detach().clone()
    reference(z, slow, ids, w, 1)[0].sum().backward()
    dispatch(z, fast, ids, w, 1)[0].sum().backward()
    assert a.grad is None
    assert_close(b.grad, torch.zeros_like(b), rtol=0, atol=0)
    optimizer = torch.optim.SGD([a, b], lr=.1, weight_decay=.2)
    optimizer.step()
    assert_close(a, original, rtol=0, atol=0)
    assert_close(b, .98 * original, rtol=0, atol=1e-13)


def test_06_13_why_a_sum_can_miss_a_gradient_error():
    for vector, expected in [([1., 1.], (3., 3.)), ([1., 2.], (5., 4.))]:
        p = torch.tensor(0., dtype=torch.float64, requires_grad=True)
        correct = torch.stack((p, 2*p))
        wrong = torch.stack((2*p, p))
        assert_close(correct, wrong, rtol=0, atol=0)
        v = p.new_tensor(vector)
        gradients = tuple(torch.autograd.grad(y, p, v)[0].item() for y in (correct, wrong))
        assert gradients == expected


def decoder_records():
    with (ROOT / "reference/ch06/decoder.csv").open(newline="") as stream:
        return {row["case"]: row for row in csv.DictReader(stream)}


def decoder_inputs():
    dense = load_dense()
    _, valid = documents(seed=17)
    rows = windows(valid, dense.cfg.context)
    assert rows.shape == (643, 17)
    return dense, rows[:, :-1], rows[:, 1:]


def routed_logits(dense, x, c):
    model = converted(dense, c)
    branch = model.blocks[-1].ffn
    observations = []
    branch.record = observations.append
    try:
        logits = model(x)
    finally:
        branch.record = None
    assert len(observations) == 1
    ids, _, keep = observations[0]
    return logits, ids, keep


@torch.no_grad()
def test_06_14_recover_decoder_work():
    record = decoder_records()["8"]
    dense, x, y = decoder_inputs()
    logits, _, keep = routed_logits(dense, x, 8)
    n = int(record["targets"])
    d, b = int(record["dropped"]), int(record["empty"])
    paths = keep.sum(1)
    assert y.numel() == n == 10288
    assert (~keep).sum().item() == d == 3126
    assert (paths == 0).sum().item() == b == 500
    assert (paths == 1).sum().item() == d - 2*b == int(record["partial"]) == 2126
    assert (paths == 2).sum().item() == n - d + b == 7662
    used = keep.sum().item()
    slots = x.size(0) * 4 * 8
    assert used == 17450 and slots == 20576
    assert (slots-used)/slots == pytest.approx(.1519, abs=.00005)
    loss = cross_entropy(logits.flatten(0, 1), y.reshape(-1))
    assert loss.item() == pytest.approx(float(record["nll"]), abs=1e-10, rel=0)


@torch.no_grad()
def test_06_15_more_capacity_and_mean_loss():
    records = decoder_records()
    dense, x, y = decoder_inputs()

    def nll(logits):
        return cross_entropy(logits.flatten(0, 1), y.reshape(-1)).item()

    base = nll(dense(x))
    assert base == pytest.approx(float(records["dense"]["nll"]), abs=1e-10, rel=0)
    delta = []
    for c in (14, 15, 16):
        out, ids, keep = routed_logits(dense, x, c)
        ref = records[str(c)]
        assert (~keep).sum().item() == int(ref["dropped"])
        assert (~keep.any(1)).sum().item() == int(ref["empty"]) == 0
        if c > 14:
            assert_close(ids, previous_ids)
            assert not (previous_keep & ~keep).any()
        previous_ids, previous_keep = ids, keep
        measured = nll(out)
        assert measured == pytest.approx(float(ref["nll"]), abs=1e-10, rel=0)
        delta.append(measured - base)
    assert delta[0] == pytest.approx(-1.17e-5, abs=5e-8)
    assert delta[1] == pytest.approx(2.37e-6, abs=5e-9)
    assert abs(delta[2]) < 1e-10
