"""One executable example for every Chapter 9 exercise."""
from math import log
import pytest
import torch
from torch.testing import assert_close

from step_01_cost import batches, toy
from step_02_state import RouterBiasState, build
from step_03_ranking import example
from step_04_feedback import direction, update_router_bias
from step_05_compare import experiment, measure, walk
from step_06_resume import checkpoint, decisions, restore


@pytest.fixture(scope="module")
def records():
    return {(r["run"], r["step"], r["split"]): r for r in experiment()}


def test_09_01_turn():
    x = torch.tensor(log(3), dtype=torch.float64, requires_grad=True)
    _, _, total = toy(x, 4/75)
    assert abs(torch.autograd.grad(total, x)[0].item()) < 1e-14
    lm, _, total = toy(x, .1)
    slope, = torch.autograd.grad(total, x)
    assert toy(x-.1*slope, .1)[0] > lm


def test_09_02_total():
    lm = torch.tensor([.4, .41])
    total = lm + .1*torch.tensor([1.5, 1.2])
    assert_close(total, torch.tensor([.55, .53]))
    assert lm.argmin() == 0 and total.argmin() == 1


def test_09_03_snapshot():
    b = torch.zeros(2)
    view = b.detach()
    copy = b.detach().clone()
    b.add_(torch.tensor([.01, -.01]))
    assert_close(view, torch.tensor([.01, -.01]))
    assert_close(copy, torch.zeros(2))


def test_09_04_parameters():
    w = torch.nn.Linear(512, 16, bias=False, dtype=torch.float32).weight
    b = w.new_zeros(16)
    assert w.numel() == 8192 and b.numel() == 16
    assert w.numel()*w.element_size()+b.numel()*b.element_size() == 32832


def test_09_05_dyadic():
    # Start directly with scores. A logit-sigmoid round trip can perturb ties.
    scores = torch.tensor([[5/8, 4/8, 3/8, 1/8]], dtype=torch.double)
    for d, chosen, expected in [(1/8, [0,1], [5/9,4/9]), (3/16, [2,1], [3/7,4/7])]:
        rank = scores + scores.new_tensor([-d, 0, d, 0])
        ids = rank.argsort(dim=1, descending=True, stable=True)[:, :2]
        assert ids.tolist() == [chosen]
        raw = scores.gather(1,ids)
        assert_close(raw/raw.sum(), scores.new_tensor([expected]))


def test_09_06_offset():
    s, b, ids, gates = example(.12)
    for shift, faulty in [(0.,25/51), (.2,35/71)]:
        rank = s+b+shift
        same = rank.argsort(dim=1, descending=True, stable=True)[:,:2]
        assert torch.equal(ids, same)
        raw = s.gather(1,same)
        assert_close(raw/raw.sum(), gates)
        assert gates[0,1].item() == pytest.approx(5/9)
        assert (rank[0,1]/rank.gather(1,ids).sum()).item() == pytest.approx(faulty)


def test_09_07_partial():
    _, _, ids, g = example(.12)
    served = g * (ids == 1)
    r = served @ g.new_tensor([[9,0],[0,9]])
    state = g.new_tensor([[2,3]]) + g.new_tensor([[1,-1]])
    assert_close(r, g.new_tensor([[0,5]]))
    assert_close(state+r, g.new_tensor([[3,7]]))
    assert_close(state+r/served.sum(), g.new_tensor([[3,11]]))


def test_09_08_fractional():
    counts = torch.tensor([3,3,2,2])
    assert counts.sum()/4 == 2.5
    assert (counts.sum()-4*counts).tolist() == [-2,-2,2,2]
    layer = build().train().blocks[-1].ffn
    update_router_bias(RouterBiasState(layer), counts, .01)
    assert_close(layer.bias, layer.bias.new_tensor([-.01,-.01,.01,.01]))


def test_09_09_pool():
    a, b = torch.tensor([5,1]), torch.tensor([2,4])
    assert (direction(a)+direction(b)).tolist() == [0,0]
    assert direction(a+b).tolist() == [-1,1]


def test_09_10_tie():
    # Integer units of .005 make the decimal tie exact.
    scores = torch.tensor([102,98])
    bias = torch.zeros_like(scores)
    winners = []
    for _ in range(4):
        k = (scores+bias).argmax()
        winners.append(int(k))
        bias += direction(k.repeat(2).bincount(minlength=2))
    assert winners == [0,0,0,1]


def test_09_11_training_only(records):
    train, valid = [records["bias",1,k] for k in ("train","valid")]
    def candidate(row):
        m = torch.tensor([row[f"m{i}"] for i in range(4)])
        b = torch.tensor([row[f"b{i}"] for i in range(4)])
        return b+.01*direction(m)
    actual = torch.tensor([records["bias",2,"train"][f"b{i}"] for i in range(4)])
    assert_close(candidate(train), actual)
    assert_close(candidate(train), torch.tensor([.02,-.02,-.01,.01]))
    assert_close(candidate(valid), torch.tensor([.02,-.02,-.02,.02]))


def test_09_12_pooling(records):
    row = records["bias",20,"valid"]
    short = sum(max(0,row[f"m{i}"]-64) for i in range(4))
    assert short == 14 and row["dropped"]-short == 8


def test_09_13_extra_admissions(records):
    task, bias = [records[k,20,"valid"] for k in ("task","bias")]
    assert 100*(task["dropped"]-bias["dropped"])/256 == 6.25
    assert bias["lm"]-task["lm"] == pytest.approx(.00255837, abs=5e-9)


def test_09_14_join():
    train, valid = batches()
    model = build()
    left = walk(model, "bias", train, valid, stop=10)
    restarted, step = restore(checkpoint(model,10))
    right = walk(restarted, "bias", train, valid, start=step)
    assert len(left) == len(right) == 22
    assert left[-2:] == right[:2]
    assert len(left[:-2]+right) == 42


def test_09_15_quota():
    train, valid = batches()
    model = build()
    walk(model, "bias", train, valid, stop=10)
    other, _ = restore(checkpoint(model,10))
    old = decisions(model.train(), train)
    assert old[0][0].tolist() == [3, 1]
    assert_close(decisions(other.train(), train), old, atol=0, rtol=0)
    other.blocks[-1].ffn.c = 16
    changed = decisions(other, train)
    assert_close(changed[:2], old[:2], atol=0, rtol=0)
    assert (changed[2] != old[2]).sum().item() == 21

    def observe(model):
        block = model.blocks[-1]
        h = model.blocks[0](model.embed(train[:,:-1]))
        z = block.norm2(h+block.attn(block.norm1(h)))
        ids = block.ffn.parts(z).ids
        loss, counts, row = measure(model,train,0.)
        grad, = torch.autograd.grad(loss,block.ffn.router.weight)
        return ids, counts, row["dropped"], grad
    i, a, d, g = observe(model)
    j, b, e, h = observe(other)
    assert torch.equal(i,j) and torch.equal(a,b)
    assert d == 21 and e == 0
    assert (0.1 * (g - h)).norm().item() == pytest.approx(8.26116e-4, abs=5e-10)
