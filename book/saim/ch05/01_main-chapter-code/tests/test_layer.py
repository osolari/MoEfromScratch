"""Check the learned projection and the copied decoder independently of dispatch."""
from math import exp

import pytest
import torch
from torch.testing import assert_close

from step_01_paths import documents, example, load_dense, windows
from step_06_layer import Top2MoELayer, TopKRouter, converted, evaluate, fixture


@pytest.mark.parametrize("width,experts", [(0, 4), (True, 4), (2, 0), (2, 2.)])
def test_router_dimensions(width, experts):
    with pytest.raises(ValueError):
        TopKRouter(width, experts)


@pytest.mark.parametrize("width,hidden,experts", [(2, 0, 4), (2, True, 4),
                                                 (-1, 5, 4), (2, 5, 1)])
def test_layer_dimensions(width, hidden, experts):
    with pytest.raises(ValueError):
        Top2MoELayer(width, hidden, experts)


@pytest.mark.parametrize("k", [0, 5, True, 2.5])
def test_router_requires_valid_k(k):
    with pytest.raises(ValueError):
        TopKRouter(3, 4, k)


@pytest.mark.parametrize("shape", [(4, 2), (1, 2, 3), (1, 0, 2)])
def test_bad_input_dimensions(shape):
    with pytest.raises(ValueError):
        fixture()(torch.zeros(shape, dtype=torch.float64))


def test_router_on_nonsquare_noncontiguous_batch():
    router = TopKRouter(width=3, experts=5, k=3).double()
    with torch.no_grad():
        router.proj.weight.copy_(torch.tensor([[1., 2., 0.], [0., 1., 1.],
                                               [-1., 0., 1.], [3., -2., 0.],
                                               [0., 0., -1.]], dtype=torch.float64))
    z = torch.arange(-9, 9, dtype=torch.float64).reshape(3, 2, 3).transpose(0, 1)
    assert not z.is_contiguous()
    ids, w = router(z)
    assert ids.shape == w.shape == (6, 3)
    for i, (x, y, v) in enumerate(z.reshape(-1, 3).tolist()):
        scores = [x+2*y, y+v, -x+v, 3*x-2*y, -v]
        order = sorted(range(5), key=lambda e: -scores[e])[:3]
        assert ids[i].tolist() == order
        raw = [1/(1+exp(-scores[j])) for j in order]
        assert_close(w[i], z.new_tensor([s/sum(raw) for s in raw]), rtol=0, atol=1e-14)


def test_learned_fixture_uses_original_chapter_three_projection():
    z, _ = example()
    f, ids, w, keep = fixture()(z)
    assert ids.tolist() == [[0, 2], [1, 2], [2, 0], [1, 2]]
    assert keep.all() and f.shape == z.shape
    first = 1/(1+exp(-2))
    second = 1/(1+exp(-1))
    p = first/(first+second)
    assert_close(w[0], z.new_tensor([p, 1-p]), rtol=0, atol=1e-14)
    assert_close(f[0, 0], z.new_tensor([(p+3*(1-p))*second, 0.]), rtol=0, atol=1e-14)


def test_input_and_router_gradient_away_from_the_cutoff():
    layer = fixture()
    # Both winning logits have a positive margin over the other two.
    z = torch.tensor([[[1., .1]]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: layer(x)[0], (z,))
    f, ids, _, _ = layer(z)
    assert ids.tolist() == [[0, 2]]
    grad, = torch.autograd.grad(f[0, 0, 0], layer.router.proj.weight)
    assert grad[0, 0].item() < 0 < grad[2, 0].item()
    assert not grad[[1, 3]].count_nonzero()


def test_converted_parameter_storage_and_router_weights():
    dense = load_dense()
    model = converted(dense)
    assert sum(p.numel() for p in dense.parameters()) == 23168
    assert sum(p.numel() for p in model.parameters()) == 41728
    assert all(p.dtype == torch.float64 for p in model.parameters())
    assert not any(m.training for m in model.modules())
    for name, p in dense.named_parameters():
        if name.startswith("blocks.1.ffn."):
            continue
        copy = model.get_parameter(name)
        assert p.data_ptr() != copy.data_ptr()
        assert_close(copy, p, rtol=0, atol=0)
    layer = model.blocks[-1].ffn.layer
    for key, p in dense.blocks[-1].ffn.named_parameters():
        copies = [e.get_parameter(key) for e in layer.experts]
        assert len({t.data_ptr() for t in [p, *copies]}) == 5
        for t in copies:
            assert_close(t, p, rtol=0, atol=0)
    unit = torch.eye(dense.cfg.width, dtype=torch.float64)
    expected = torch.stack((unit[0], -unit[0], unit[1], -unit[1]))
    assert_close(layer.router.proj.weight, expected, rtol=0, atol=0)


def independent_mass(z, c):
    """Compute the multiplier on a copied FFN with scalar per-window counters."""
    mass = z.new_zeros(z.shape[:2])
    rejected = 0
    for b, window in enumerate(z[..., :2].tolist()):
        counts = [0] * 4
        for t, (x, y) in enumerate(window):
            logits = [x, -x, y, -y]
            e0, e1 = sorted(range(4), key=lambda e: -logits[e])[:2]
            a, d = (1/(1+exp(-logits[e])) for e in (e0, e1))
            for e, raw in ((e0, a), (e1, d)):
                if c is None or counts[e] < c:
                    mass[b, t] += raw/(a+d)
                else:
                    rejected += 1
                counts[e] += 1
    return mass, rejected


@torch.no_grad()
def test_full_partial_and_empty_rows_in_two_independent_windows():
    dense = load_dense()
    model = converted(dense, c=1)
    z = torch.zeros(2, 4, dense.cfg.width, dtype=torch.float64)
    z[:, :, :2] = z.new_tensor([[2., 1.], [-2., 1.], [2., -1.], [-2., -1.]])
    # Winners are (0,2), (1,2), (0,3), (1,3). Each ID has one place.
    a, b = 1/(1+exp(-2)), 1/(1+exp(-1))
    mass = z.new_tensor([1., a/(a+b), b/(a+b), 0.])
    expected = dense.blocks[-1].ffn(z) * mass[None, :, None]
    actual = model.blocks[-1].ffn(z)
    assert_close(actual, expected, rtol=0, atol=1e-12)
    assert not actual[:, -1].count_nonzero()
    assert_close(actual[0], actual[1], rtol=0, atol=0)


@pytest.mark.parametrize("c", [None, 1, 4, 8])
@torch.no_grad()
def test_independent_branch_and_residual_at_every_position(c):
    dense = load_dense()
    model = converted(dense, c)
    ids = torch.arange(48).reshape(3, 16) % dense.cfg.vocab
    x = dense.blocks[0](dense.embed(ids))
    block = dense.blocks[-1]
    u = x + block.attn(block.norm1(x))
    z = block.norm2(u)
    mass, _ = independent_mass(z, c)
    branch = block.ffn(z) * mass.unsqueeze(-1)
    assert_close(model.blocks[-1].ffn(z), branch, rtol=0, atol=1e-11)
    assert_close(model.blocks[-1](x), u+branch, rtol=0, atol=1e-11)
    expected = dense.head(dense.norm(u+branch))
    assert_close(model(ids), expected, rtol=0, atol=1e-10)
    if c is None:
        assert_close(model(ids), dense(ids), rtol=0, atol=1e-10)


@torch.no_grad()
def test_fixed_quota_cannot_leak_between_windows_or_backwards_in_time():
    model = converted(load_dense(), c=2)
    ids = torch.tensor([[4, 3, 1, 8, 7, 6, 2, 9]])
    other = (ids + 5) % model.cfg.vocab
    want = model(ids)
    batch = torch.cat([other, ids, other, ids])
    assert_close(model(batch)[[1, 3]], want.expand(2, -1, -1), rtol=0, atol=1e-10)
    for k in (1, 3, 6):
        changed = torch.cat([ids[:, :k], other[:, k:]], dim=1)
        assert_close(model(changed)[:, :k], want[:, :k], rtol=0, atol=1e-10)
        assert_close(model(ids[:, :k]), want[:, :k], rtol=0, atol=1e-10)


@torch.no_grad()
def test_evaluation_records_all_targets_and_rejects_no_loss_terms():
    dense = load_dense()
    _, valid = documents(seed=17)
    rows = windows(valid, dense.cfg.context)
    assert rows.shape == (643, 17)
    batch = rows[[0, 321, 642]]
    summary = evaluate(dense, batch)
    assert set(summary) == {"full", "8", "4"}
    ids, labels = batch[:, :-1], batch[:, 1:]
    x = dense.blocks[0](dense.embed(ids))
    block = dense.blocks[-1]
    u = x + block.attn(block.norm1(x))
    z = block.norm2(u)
    for key, c in (("full", None), ("8", 8), ("4", 4)):
        mass, dropped = independent_mass(z, c)
        logits = dense.head(dense.norm(u + mass.unsqueeze(-1)*block.ffn(z)))
        logp = logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1))
        record = summary[key]
        assert record["targets"] == labels.numel() == 48
        assert record["dropped"] == dropped
        assert record["empty"] == (mass == 0).sum().item()
        assert record["lost"] == pytest.approx((1-mass).mean().item(), abs=1e-12)
        assert record["nll"] == pytest.approx(-logp.mean().item(), abs=1e-10, rel=0)
    assert summary["4"]["dropped"] >= 48
