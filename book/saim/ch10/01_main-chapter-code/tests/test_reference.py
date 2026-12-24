"""Compare local routes and all derivatives with the independent CPU program."""
import csv
from dataclasses import replace

import pytest
import torch
from torch.testing import assert_close

from reference_model import Design, Pass, initial, shapes, step
from step_01_config import ROOT
from step_03_decoder import initialize
from step_04_train import train_step
from step_06_compare import experiment


def tensor(values, like):
    return like.new_tensor(values).reshape_as(like)


@torch.no_grad()
def check_routes(model, x, expected):
    z = model.embed(x)
    for i,block in enumerate(model.blocks):
        u = z + block.attn(block.norm1(z))
        inputs = block.norm2(u)
        if not block.sparse:
            z = u + block.ffn(inputs)
            continue
        actual = block.ffn.parts(inputs)
        z = u + (actual.shared+actual.routed)
        row = expected.metrics[i]
        assert actual.ids.tolist() == row["ids"]
        for j,pair in enumerate(row["ids"]):
            keep = [e in row["served"][j] for e in pair]
            gates = [row["gates"][j][e] for e in pair]
            assert actual.keep[j].tolist() == keep
            assert_close(actual.gates[j],actual.gates.new_tensor(gates),atol=1e-12,rtol=0)


@pytest.mark.parametrize("mode", ["dense","none","aux","bias","both"])
def test_full_gradient_and_step(mode,tiny,xy):
    c = replace(tiny,prefix=3,balance="none") if mode=="dense" else replace(tiny,balance=mode)
    if mode == "both":
        c = replace(c, alpha=.2, gamma=.03)
    ref = Design(mode=mode,alpha=c.alpha,gamma=c.gamma,d=c.width,heads=c.heads,context=c.context,layers=c.layers,
                 prefix=c.prefix,hidden=c.hidden,experts=c.experts,shared=c.shared,
                 s=c.shared_width,r=c.routed,cap=c.capacity)
    w,b = initial(ref)
    x,y = xy
    model = initialize(c)
    opt = torch.optim.SGD(model.parameters(),lr=.02)
    assert {k:tuple(p.shape) for k,p in model.named_parameters()} == shapes(ref)
    for name,p in model.named_parameters():
        assert torch.equal(p,tensor(w[name],p))
    for _ in range(2):
        oracle = Pass(ref,w,b).run(x.tolist(),y.tolist(),backward=True)
        out = model(x,y)
        check_routes(model,x,oracle)
        logits = out["logits"]
        assert_close(logits,tensor(oracle.logits,logits),atol=1e-11,rtol=0)
        assert out["total_loss"].item()==pytest.approx(oracle.total,abs=1e-11)
        for i,row in out["router_metrics"].items():
            assert row["counts"].tolist() == oracle.metrics[i]["counts"]
            assert row["dropped"] == oracle.metrics[i]["dropped"]
        train_step(model,opt,out)
        w,b = step(oracle)
        for name,p in model.named_parameters():
            assert p.grad is not None and p.grad.isfinite().all()
            g = oracle.grad.get(name)
            ref_grad = tensor(g,p) if g is not None else torch.zeros_like(p)
            assert_close(p.grad,ref_grad,atol=1e-10,rtol=0,msg=name)
            assert_close(p,tensor(w[name],p),atol=1e-11,rtol=0,msg=name)
        for i,values in b.items():
            actual = model.blocks[i].ffn.bias
            assert torch.equal(actual,tensor(values,actual))


def test_nine_records_match():
    with (ROOT/"reference/ch10/runs.csv").open(newline="") as source:
        expected = list(csv.DictReader(source))
    actual = experiment()
    assert len(actual)==len(expected)==9
    exact = {"run","step","dropped","m0","m1","m2","m3"}
    for row,ref in zip(actual,expected,strict=True):
        assert list(row)==list(ref)
        for key,value in row.items():
            if key in exact:
                assert str(value)==ref[key]
            else:
                assert value==pytest.approx(float(ref[key]),abs=1e-9,rel=0)
