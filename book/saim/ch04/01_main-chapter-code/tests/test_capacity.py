"""Check admission order, physical work, conservation and prefix stability."""
from itertools import product

import pytest
import torch
from torch.testing import assert_close

from step_01_top1 import example, probe
from step_02_buckets import buckets
from step_04_capacity import admit, capacity, fixture
from step_05_loads import counts


@pytest.mark.parametrize("n,e,factor,c", [(6, 4, 1., 2), (6, 4, .5, 1),
                                         (8, 4, 1., 2), (8, 4, 1.01, 3),
                                         (1, 4, .25, 1), (25, 4, 1.12, 7)])
def test_capacity_rounds_up_once(n, e, factor, c):
    assert capacity(n, e, factor) == c


@pytest.mark.parametrize("factor", [0., -.5, float("nan"), float("inf")])
def test_factor_must_be_positive_and_finite(factor):
    with pytest.raises(ValueError):
        capacity(6, 4, factor)


@pytest.mark.parametrize("c", [0, -1, True, 2.0])
def test_slot_count_is_a_positive_integer_or_none(c):
    mask, _ = buckets(example().ids, 4)
    with pytest.raises(ValueError):
        admit(mask, c)


@pytest.mark.parametrize("bad", [[False] * 4, [True, False, True, False]])
def test_exactly_one_request_per_row(bad):
    mask, _ = buckets(example().ids, 4)
    mask[3] = torch.tensor(bad)
    with pytest.raises(ValueError):
        admit(mask, 2)


def test_higher_probability_cannot_displace_an_earlier_request():
    route = example()
    mask, _ = buckets(route.ids, 4)
    slots, keep = admit(mask, 2)
    assert slots.dtype == torch.long and keep.dtype == torch.bool
    assert slots.tolist() == [0, 0, 0, 1, 1, 2]
    assert route.gates[5] > route.gates[1]
    assert keep.tolist() == [True] * 5 + [False]
    a, b, d = counts(route.ids, keep, 4)
    assert a.tolist() == [2, 3, 1, 0]
    assert b.tolist() == [2, 2, 1, 0]
    assert d.tolist() == [0, 1, 0, 0]


def test_all_short_routes_against_independent_counters():
    # 81 different request sequences, including ties in the load counts.
    for winners in product(range(3), repeat=4):
        ids = torch.tensor(winners)
        mask, _ = buckets(ids, 3)
        previous = [winners[:n].count(e) for n, e in enumerate(winners)]
        attempted = [winners.count(e) for e in range(3)]
        for c in (None, 1, 2, 4):
            slots, keep = admit(mask, c)
            assert slots.tolist() == previous
            assert keep.tolist() == [c is None or i < c for i in previous]
            a, b, d = counts(ids, keep, 3)
            assert all(t.dtype == torch.long for t in (a, b, d))
            assert a.tolist() == attempted
            assert b.tolist() == [min(x, c) if c else x for x in attempted]
            assert torch.equal(a, b + d)
            assert b.sum() == keep.sum() and a.sum() == 4


@pytest.mark.parametrize("cap,rows", [(None, [[0, 4], [1, 3, 5], [2], []]),
                                      (2, [[0, 4], [1, 3], [2], []]),
                                      (1, [[0], [1], [2], []])])
def test_one_batched_call_per_occupied_expert(cap, rows):
    layer, z = fixture(), probe()
    calls = [[] for _ in layer.experts]

    def record(e):
        def hook(module, args, output):
            calls[e].append(args[0].detach().clone())
        return hook

    handles = [m.register_forward_hook(record(e)) for e, m in enumerate(layer.experts)]
    try:
        f, decision, keep = layer(z, c=cap)
    finally:
        for handle in handles:
            handle.remove()

    for history, indices in zip(calls, rows, strict=True):
        assert len(history) == int(bool(indices))
        if indices:
            assert_close(history[0], z[0, indices])
    assert sum(len(h) for h in calls) == 3
    assert sum(h[0].size(0) for h in calls if h) == keep.sum()
    assert decision.ids.tolist() == [0, 1, 2, 1, 0, 1]
    assert f[0, ~keep].count_nonzero().item() == 0


def test_fixed_quota_never_revises_a_prefix():
    layer, z = fixture(), probe()
    whole, ids, keep = layer(z, c=1)
    for t in range(1, z.size(1)):
        prefix, route, kept = layer(z[:, :t], c=1)
        assert_close(prefix, whole[:, :t])
        assert torch.equal(kept, keep[:t])
        assert torch.equal(route.ids, ids.ids[:t])


def test_fixed_quota_is_not_the_same_as_growing_it_with_length():
    # All requests go to expert 0. Extending the sequence can change the
    # second decision only if the length also changes the chosen capacity.
    layer = fixture()
    z = probe()[:, :1].expand(1, 5, 2)
    short = layer(z[:, :4], c=capacity(4, 4, 1.))[2]
    long = layer(z, c=capacity(5, 4, 1.))[2]
    assert short.tolist() == [True, False, False, False]
    assert long.tolist() == [True, True, False, False, False]


def test_equal_mean_probabilities_can_hide_unequal_demand():
    from step_05_loads import summarize

    equal = torch.zeros(4, 4, dtype=torch.float64)
    a, kept, lost, mean, ratio, entropy = summarize(equal, 1)
    assert a.tolist() == [4, 0, 0, 0]
    assert kept.tolist() == [1, 0, 0, 0] and lost.tolist() == [3, 0, 0, 0]
    assert ratio == 4 and entropy == 0
    balanced = 2 * torch.eye(4, dtype=torch.float64)
    a, kept, lost, other_mean, ratio, entropy = summarize(balanced, 1)
    assert a.tolist() == kept.tolist() == [1, 1, 1, 1]
    assert lost.sum().item() == 0 and ratio == 1
    assert entropy == pytest.approx(1.3862943611198906)
    assert_close(mean, other_mean)


def test_saved_histogram_and_strict_warning_threshold(tmp_path, capsys):
    import csv
    from step_05_loads import experiment

    output = tmp_path / "loads.csv"
    experiment(output)
    lines = capsys.readouterr().out.splitlines()
    # The worked case reaches exactly twice the mean and still loses one row.
    warnings = [lines[i-1].split()[0] for i, s in enumerate(lines)
                if s.startswith("Warning")]
    assert warnings == ["skewed", "collapsed"]
    with output.open(newline="") as handle:
        records = list(csv.DictReader(handle))
    assert len(records) == 16
    for name, drops in [("balanced", 0), ("worked", 1), ("skewed", 2), ("collapsed", 4)]:
        group = [r for r in records if r["case"] == name]
        assert [int(r["expert"]) for r in group] == list(range(4))
        assert sum(int(r["attempted"]) for r in group) == 6
        assert sum(int(r["dropped"]) for r in group) == drops
        assert sum(int(r["accepted"]) for r in group) == 6 - drops
        assert sum(float(r["mean_probability"]) for r in group) == pytest.approx(1.)
    with pytest.raises(FileExistsError):
        experiment(output)
