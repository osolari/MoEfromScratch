"""End-to-end CPU tests for the smoke model and small multilayer variants."""
from copy import deepcopy
import csv
from dataclasses import replace
from io import BytesIO
import json

import pytest
import torch
from torch.nn.functional import cross_entropy
from torch.testing import assert_close

from step_01_config import DenseBaselineConfig, ROOT
from step_03_decoder import initialize
from step_04_train import restore, sample, save, smoke, train, train_step
from step_05_smoke import causal_check, smoke_test

REF = ROOT / "reference/ch10"
CHECKS = json.loads((REF/"checks.json").read_text())


@pytest.mark.parametrize("mode", ["dense","none","aux","bias"])
def test_output_keys_and_layout(mode,tiny,xy):
    cfg = replace(tiny,prefix=3,balance="none") if mode=="dense" else replace(tiny,balance=mode)
    model = initialize(cfg)
    x,y = xy
    logits = model(x)
    assert logits.shape == (2,8,29) and logits.dtype==torch.float64
    out = model(x,y)
    keys = {"logits","lm_loss","total_loss","router_metrics"}
    if mode=="aux":
        keys.add("aux_loss")
    assert set(out) == keys
    assert torch.equal(out["logits"],logits)
    assert_close(out["lm_loss"],cross_entropy(logits.reshape(-1,29),y.reshape(-1)))
    metrics = out["router_metrics"]
    assert list(metrics)==list(range(cfg.prefix,cfg.layers))
    for row in metrics.values():
        m = row["counts"]
        assert m.dtype==torch.long and not m.requires_grad
        assert m.sum()==32 and row["peak"]==m.max().item()/8
        assert 16 <= row["dropped"] <= 24
    if mode=="aux":
        h,terms = model.embed(x),[]
        for block in model.blocks:
            h,_,term = block(h,report=True)
            if term is not None:
                terms.append(term)
        assert len(terms)==2
        assert_close(out["aux_loss"],(terms[0]+terms[1])/2)
        assert_close(out["total_loss"],out["lm_loss"]+.1*out["aux_loss"])
    else:
        assert out["total_loss"] is out["lm_loss"]


def test_example_and_no_ignore_index(xy,tiny):
    model = initialize(tiny)
    x,y = xy
    assert [x.tolist(),y.tolist()] == CHECKS["training_examples"]
    assert torch.equal(x[:,1:],y[:,:-1])
    for bad in [x[0],x[:,:0],torch.zeros(1,9,dtype=torch.long)]:
        with pytest.raises(ValueError):
            model(bad)
    with pytest.raises(ValueError):
        model(x,y[:,:-1])
    y = y.clone()
    y[0,0] = -100
    with pytest.raises(ValueError):
        model(x,y)


@pytest.mark.parametrize("capacity", [1,2,4,8,32])
@torch.no_grad()
def test_two_sparse_layers_are_causal_and_window_local(capacity,tiny,xy):
    model = initialize(replace(tiny,capacity=capacity)).eval()
    x,_ = xy
    baseline = model(x)
    alone = model(x[1:])
    assert_close(alone,baseline[1:],rtol=0,atol=1e-10)
    for cut in (1,4,7):
        altered = x.clone()
        altered[:,cut:] = (altered[:,cut:]+1)%29
        new = model(altered)
        assert_close(new[:,:cut],baseline[:,:cut],rtol=0,atol=1e-10)
        assert_close(model(x[:,:cut]),baseline[:,:cut],rtol=0,atol=1e-10)
        assert not torch.equal(new[:,cut:],baseline[:,cut:])


@pytest.mark.parametrize("mode", ["dense","aux","bias"])
def test_every_gradient_norm(mode,xy):
    cfg = DenseBaselineConfig() if mode=="dense" else replace(smoke(),balance=mode)
    model = initialize(cfg)
    opt = torch.optim.SGD(model.parameters(),lr=.02)
    for expected in CHECKS["norms"][mode]:
        before = deepcopy(model.state_dict())
        train_step(model,opt,model(*xy))
        assert set(expected)==set(dict(model.named_parameters()))
        for name,p in model.named_parameters():
            assert p.grad.norm().item()==pytest.approx(expected[name],abs=1e-10,rel=1e-9)
            assert not torch.equal(before[name],p)
        if mode!="dense":
            bias = model.blocks[1].ffn.bias
            assert bias.grad is None
            assert torch.equal(before["blocks.1.ffn.bias"],bias)==(mode!="bias")


@pytest.fixture(scope="module")
def trained():
    return train(smoke(),BytesIO())


@torch.no_grad()
def test_final_assignment_and_admission(trained,xy):
    x,_ = xy
    h = trained.embed(x)
    h,_,_ = trained.blocks[0](h)
    block = trained.blocks[1]
    z = block.norm2(h+block.attn(block.norm1(h)))
    p = block.ffn.parts(z)
    assert p.ids.tolist()==CHECKS["final_ids"]
    actual = [sorted(ids[keep].tolist()) for ids,keep in zip(p.ids,p.keep,strict=True)]
    assert actual==CHECKS["final_served"]
    raw = block.ffn.router(z.flatten(0,1)).sigmoid().gather(1,p.ids)
    assert_close(p.gates,raw/raw.sum(1,keepdim=True))
    assert (p.keep.sum(1)==0).any()


@torch.no_grad()
def test_quota_sweep_at_fixed_parameters(trained,xy):
    with (REF/"work.csv").open() as src:
        table = list(csv.DictReader(src))
    assert len(table)==10
    for r in table:
        model = initialize(replace(trained.cfg, capacity=int(r["capacity"])))
        model.load_state_dict(trained.state_dict())
        model.eval()
        out = model(*xy)
        row = out["router_metrics"][1]
        assert row["counts"].tolist()==[8,11,7,6]
        assert row["dropped"]==int(r["dropped"])
        assert out["lm_loss"].item()==pytest.approx(float(r["lm"]),abs=1e-10)


@torch.no_grad()
def test_suffix_effects(trained,xy):
    x,_ = xy
    changed = x.clone()
    changed[:,4:] = (x[:,4:]+1)%29
    delta = (trained(changed)-trained(x)).abs().amax(dim=(0,2))
    with (REF/"causality.csv").open() as src:
        expected = [float(r["maximum"]) for r in csv.DictReader(src) if r["mode"]=="correct"]
    assert_close(delta,delta.new_tensor(expected),atol=1e-10,rtol=0)


def test_forward_and_generation_leave_model_unchanged(trained,xy):
    start = deepcopy(trained.state_dict())
    assert sample(trained)==CHECKS["sample"]=="ada ssss"
    assert sample(trained,temp=.7,seed=71)==sample(trained,temp=.7,seed=71)
    assert sample(trained,count=0)=="ada "
    opt = torch.optim.SGD(trained.parameters(),lr=.02)
    with pytest.raises(RuntimeError):
        train_step(trained,opt,trained(*xy))
    causal_check(trained)
    assert not trained.training
    for name,x in trained.state_dict().items():
        assert torch.equal(x,start[name])


@pytest.mark.parametrize("bad", [{"prompt":""},{"count":-1},{"temp":-.1},
                                 {"temp":float("nan")},{"temp":float("inf")}])
def test_invalid_sampling(trained,bad):
    with pytest.raises(ValueError):
        sample(trained,**bad)


def test_smoke_and_bias():
    verdict = smoke_test()
    assert verdict["counts"].tolist()==[8,11,7,6] and verdict["dropped"]==8


def test_resume_is_exact(tiny,xy):
    model = initialize(tiny)
    opt = torch.optim.SGD(model.parameters(),lr=.02)
    train_step(model,opt,model(*xy))
    stream = BytesIO()
    save(model,1,stream)
    stream.seek(0)
    restored,step = restore(stream)
    assert step==1 and restored.cfg==tiny and not restored.training
    assert sample(model,count=8)==sample(restored,count=8)
    assert model.training and not restored.training
    other = torch.optim.SGD(restored.parameters(),lr=.02)
    restored.train()
    train_step(model,opt,model(*xy))
    train_step(restored,other,restored(*xy))
    for name,p in restored.state_dict().items():
        assert torch.equal(p,model.state_dict()[name])


@pytest.mark.parametrize("defect", ["version","bias","router"])
def test_bad_checkpoint(trained,defect):
    stream = BytesIO()
    save(trained,2,stream)
    stream.seek(0)
    data = torch.load(stream,weights_only=True)
    if defect=="version":
        data["version"] = -1
    elif defect=="bias":
        del data["weights"]["blocks.1.ffn.bias"]
    else:
        data["config"]["experts"] += 1
    corrupted = BytesIO()
    torch.save(data,corrupted)
    corrupted.seek(0)
    with pytest.raises(ValueError if defect=="version" else RuntimeError):
        restore(corrupted)


def test_quota_metadata_and_legacy_checkpoint(tiny, xy):
    cfg = replace(tiny, capacity=7, balance="both", alpha=.2, gamma=0.)
    model = initialize(cfg)
    bad = BytesIO()
    model.blocks[-1].ffn.c = 2
    with pytest.raises(ValueError, match="quota"):
        save(model, 0, bad)
    assert bad.getvalue() == b""
    model.blocks[-1].ffn.c = 7
    buf = BytesIO()
    save(model, 0, buf)
    buf.seek(0)
    other, _ = restore(buf)
    assert other.cfg == cfg
    assert torch.equal(other(xy[0]), model(xy[0]))
    for a, b in zip(other.blocks, model.blocks, strict=True):
        if b.sparse:
            assert a.ffn.c == b.ffn.c == 7
            z = model.embed(xy[0])
            assert torch.equal(a.ffn.parts(z).keep, b.ffn.parts(z).keep)
    buf.seek(0)
    record = torch.load(buf, weights_only=True)
    record["config"]["capacity"] = 2
    mismatch = BytesIO()
    torch.save(record, mismatch)
    mismatch.seek(0)
    with pytest.raises(ValueError, match="quotas"):
        restore(mismatch)
    record["version"] = 1
    record.pop("quotas")
    record["config"]["balance"] = "bias"
    for key in ("alpha", "gamma"):
        record["config"].pop(key)
    old = BytesIO()
    torch.save(record, old)
    old.seek(0)
    restored, _ = restore(old)
    assert restored.cfg == tiny


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_center_before_scaling(tiny, monkeypatch, dtype):
    model = initialize(tiny).to(dtype)
    logits = torch.tensor([[[2., 2., 1.]]], dtype=dtype)
    monkeypatch.setattr(model, "forward", lambda ids: logits)
    observed = []
    def capture(prob, count, generator):
        observed.append(prob)
        return prob.argmax(-1, keepdim=True)
    monkeypatch.setattr(torch, "multinomial", capture)
    sample(model, count=1, temp=1e-310)
    assert observed.pop().tolist() == [[.5, .5, 0.]]
    sample(model, count=1, temp=.5)
    assert_close(observed.pop(), (logits[:, -1].double()/.5).softmax(-1))
    assert model.training
    logits[0, 0, 1] = float("inf")
    with pytest.raises(ValueError, match="Nonfinite"):
        sample(model, count=1, temp=.5)
    assert model.training


def test_scale_before_centering_extreme_spread(tiny, monkeypatch):
    model = initialize(tiny)
    logits = torch.tensor([[[-1e308, 1e308]]], dtype=torch.double)
    monkeypatch.setattr(model, "forward", lambda ids: logits)
    observed = []

    def capture(prob, *args, **kwargs):
        observed.append(prob)
        return prob.argmax(-1, keepdim=True)

    monkeypatch.setattr(torch, "multinomial", capture)
    sample(model, count=1, temp=1e308)
    expected = torch.tensor([[-1., 1.]], dtype=torch.double).softmax(-1)
    assert_close(observed.pop(), expected)
    assert model.training


def test_positive_tiny_temperature(trained):
    assert sample(trained, temp=1e-310) == sample(trained)
