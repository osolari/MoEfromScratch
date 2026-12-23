"""Check all three learning trajectories against the independent CPU calculation."""
from copy import deepcopy
import csv
from io import BytesIO
import math

import pytest
import torch
from torch.nn.functional import cross_entropy
from torch.testing import assert_close

from step_01_cost import ROOT, batches
from step_02_state import build
from step_05_compare import FIELDS, RUNS, experiment, measure, walk, write
from step_06_resume import checkpoint, predict, restore, resume

REFERENCE = ROOT/"reference/ch09/runs.csv"


@pytest.fixture(scope="module")
def trajectory():
    return experiment()


@pytest.fixture(scope="module")
def panel():
    return batches()


def inputs(model, rows):
    block = model.blocks[-1]
    x = model.blocks[0](model.embed(rows[:,:-1]))
    return block.norm2(x+block.attn(block.norm1(x)))


def test_protocol(panel):
    train, valid = panel
    assert train.shape==valid.shape==(8,17)
    assert train.dtype==valid.dtype==torch.long
    assert not (train[:,None,:] == valid[None,:,:]).all(dim=2).any()
    assert RUNS == {"task": (0.,0.), "aux": (.1,0.), "bias": (0.,.01)}


def test_all_records_match(trajectory):
    with REFERENCE.open(newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames==FIELDS
        saved = list(reader)
    assert len(trajectory) == len(saved) == 126
    for n,(row,ref) in enumerate(zip(trajectory,saved,strict=True)):
        assert set(row) == set(FIELDS)
        for key in FIELDS:
            value = row[key]
            if key in ("run","step","split","dropped","m0","m1","m2","m3"):
                assert str(value) == ref[key], (n,key)
            else:
                assert math.isfinite(value)
                assert value == pytest.approx(float(ref[key]),rel=0,abs=1e-9), (n,key)


def test_preserve_full_precision_and_fresh_path(trajectory,tmp_path):
    p = tmp_path/"runs.csv"
    write(trajectory,p)
    with p.open(newline="") as stream:
        results = list(csv.DictReader(stream))
    for expected,actual in zip(trajectory,results,strict=True):
        assert all(str(expected[k])==actual[k] for k in FIELDS)
    with pytest.raises(FileExistsError):
        write(trajectory,p)


@pytest.mark.parametrize("offset", [0,1])
def test_starting_panels_match(trajectory,offset):
    task, aux, bias = [trajectory[42*j+offset] for j in range(3)]
    for k in set(FIELDS)-{"run","total"}:
        assert task[k] == aux[k] == bias[k]
    assert aux["total"] == pytest.approx(aux["lm"]+.1*aux["aux"])
    assert task["total"] == bias["total"] == task["lm"]


@pytest.mark.parametrize("run", ["task","aux","bias"])
def test_all_feedback_steps(trajectory,run):
    sample = [r for r in trajectory if r["run"]==run]
    gamma = RUNS[run][1]
    expected = [0.]*4
    for t in range(21):
        left, right = sample[2*t:2*t+2]
        assert (left["split"],right["split"]) == ("train","valid")
        assert left["step"]==right["step"]==t
        for row in (left,right):
            assert [row[f"b{e}"] for e in range(4)]==pytest.approx(expected,abs=1e-12)
            m = [row[f"m{e}"] for e in range(4)]
            assert sum(m) == 256 and row["peak"] == max(m)/64
            assert 0 <= row["entropy"] <= math.log(4)
            assert sum(max(0,n-64) for n in m)<=row["dropped"]
        for e in range(4):
            err = 64-left[f"m{e}"]
            expected[e] += gamma*((err>0)-(err<0))


@pytest.mark.parametrize("split", [0,1])
@pytest.mark.parametrize("step", [0,10,20])
def test_unrolled_and_module_predictions_and_gradients_match(panel,split,step):
    model = build()
    walk(model,"bias",*panel,stop=step)
    rows = panel[split]
    layer = model.blocks[-1].ffn
    target = rows[:,1:].reshape(-1)
    expected = cross_entropy(model(rows[:,:-1]).flatten(0,1),target)
    got, counts, report = measure(model,rows,0.)
    assert_close(expected,got,atol=1e-12,rtol=0)
    grad, = torch.autograd.grad(got,layer.router.weight)
    ref, = torch.autograd.grad(expected,layer.router.weight)
    assert_close(grad,ref,atol=1e-12,rtol=0)
    parts = layer.parts(inputs(model,rows))
    assert torch.equal(counts,parts.ids.flatten().bincount(minlength=4))
    assert report["dropped"]==int((~parts.keep).sum())


@pytest.mark.parametrize("alpha", [0.,.1])
def test_centered_direction_at_initialization(panel,alpha):
    train, _ = panel
    model = build()
    layer = model.blocks[-1].ffn
    w = layer.router.weight
    loss, _, _ = measure(model, train, alpha)
    g, = torch.autograd.grad(loss,w)
    with torch.no_grad():
        v = torch.arange(w.numel(),device=w.device,dtype=w.dtype).reshape_as(w).cos()
        v = v/v.norm()
        h = 1e-6
        original = w.clone()
        z = inputs(model,train)
        base = layer.parts(z)
        values = []
        for epsilon in [-h,h]:
            w.copy_(original+epsilon*v)
            other = layer.parts(z)
            assert torch.equal(base.ids,other.ids) and torch.equal(base.keep,other.keep)
            values.append(measure(model,train,alpha)[0])
        w.copy_(original)
        assert_close((values[1]-values[0])/(2*h),(g*v).sum(),atol=1e-8,rtol=0)


def test_validation_cannot_affect_training(panel):
    train, valid = panel
    a,b = build(),build()
    walk(a,"bias",train,valid)
    walk(b,"bias",train,train)
    for key,value in a.state_dict().items():
        assert torch.equal(value,b.state_dict()[key])


def test_only_matrix_and_buffer_move(panel):
    model = build()
    prior = deepcopy(model.state_dict())
    walk(model,"bias",*panel)
    assert not model.training
    moved = {k for k,v in model.state_dict().items() if not torch.equal(v,prior[k])}
    assert moved=={"blocks.1.ffn.router.weight","blocks.1.ffn.bias"}


@pytest.mark.parametrize("start,stop", [(-1,4),(10,9),(1,-1)])
def test_bad_range(start,stop,panel):
    with pytest.raises(ValueError):
        walk(build(),"bias",*panel,start=start,stop=stop)


@pytest.mark.parametrize("step", [0,1,10,20])
def test_checkpoints_are_snapshots(panel,step):
    model = build()
    walk(model,"bias",*panel,stop=step)
    layer = model.blocks[-1].ffn
    stored = layer.bias.clone()
    layer.c = 7
    stream = checkpoint(model,step)
    layer.bias.add_(10.)
    layer.c = 16
    revived, n = restore(stream)
    assert n == step and revived.blocks[-1].ffn.c == 7
    assert torch.equal(revived.blocks[-1].ffn.bias,stored)
    assert revived.blocks[-1].ffn.router.weight.requires_grad


def test_missing_bias_key_fails():
    data = torch.load(checkpoint(build(),0),weights_only=True)
    del data["weights"]["blocks.1.ffn.bias"]
    bad = BytesIO()
    torch.save(data,bad)
    bad.seek(0)
    with pytest.raises(RuntimeError,match="bias"):
        restore(bad)


def test_continuation_and_reset():
    assert resume().item() == pytest.approx(1.5292442693233879,rel=0,abs=1e-9)


@torch.no_grad()
def observe(model,rows):
    layer = model.blocks[-1].ffn
    parts = layer.parts(inputs(model,rows))
    return parts.ids.sort(dim=1).values, measure(model,rows,0.)[2]


def test_reset_changes_sets_and_losses(panel):
    model = build()
    _, valid = panel
    walk(model,"bias",*panel)
    ids, a = observe(model,valid)
    bias = model.blocks[-1].ffn.bias
    before = bias.clone()
    assert torch.equal(predict(model,valid),predict(model,valid))
    assert torch.equal(bias,before)
    bias.zero_()
    other, b = observe(model,valid)
    assert (ids!=other).any(dim=1).sum().item()==22
    assert (a["dropped"],b["dropped"]) == (22,38)
    assert a["lm"] == pytest.approx(.2837297885350177,rel=0,abs=1e-9)
    assert b["lm"] == pytest.approx(.28110858969942076,rel=0,abs=1e-9)
