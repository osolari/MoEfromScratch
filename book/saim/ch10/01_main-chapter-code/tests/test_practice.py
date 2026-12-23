"""One executable check for each exercise in Chapter 10."""
from dataclasses import replace
from math import log

import pytest
import torch
from torch.testing import assert_close

from config import MiniDeepSeekMoE16x2Config
from model import MiniDeepSeekMoE
from step_01_config import (RouterBiasState, decode, demand, encode,
                            update_router_bias)
from step_03_decoder import initialize
from step_04_train import sample, smoke
from step_06_compare import parameters
from step_03_pack import plan  # Loaded by the Chapter 6 dispatch module.


def test_10_01_fanout():
    c = smoke()
    extra = replace(c,k=3)
    assert extra.shared*extra.shared_width+extra.k*extra.routed==640
    assert parameters(extra)[1]-parameters(c)[1]==49152
    assert parameters(extra)[0]==parameters(c)[0]


def test_10_02_places():
    cfg = MiniDeepSeekMoE16x2Config()
    ids = torch.tensor([[0,1]]).repeat(cfg.context,1)
    assert ids.numel()==cfg.experts*cfg.capacity==512
    p = plan(ids,1,cfg.experts,cfg.capacity)
    assert p.keep.sum()==64 and (~p.keep).sum()==448


def test_10_03_boundary(tiny):
    model = MiniDeepSeekMoE(replace(tiny,layers=6,prefix=2,experts=16))
    selected = {i:b.ffn.bias for i,b in enumerate(model.blocks) if b.sparse}
    assert list(selected)==[2,3,4,5]
    assert sum(v.numel() for v in selected.values())==64
    assert all(not v.requires_grad and all(p is not v for p in model.parameters())
               for v in selected.values())


def test_10_04_residual():
    u,s = torch.tensor([2,3]),torch.tensor([1,-1])
    values = torch.tensor([[4,0],[0,5]])
    branch = s + values[torch.tensor([True,False])].sum(0)
    assert branch.tolist()==[5,-1]
    assert (u+branch).tolist()==[7,2]
    assert (u+u+branch).tolist()==[9,5]


def test_10_05_slot():
    ids = torch.tensor([[1,0],[1,2],[3,1],[0,3]])
    keep = plan(ids,1,4,2).keep
    assert demand(ids,4).tolist()==[2,3,1,2]
    assert (~keep).nonzero().tolist()==[[2,1]]
    assert ids[keep].bincount(minlength=4).tolist()==[2,2,1,2]


def test_10_06_average():
    a = torch.tensor([1.20,1.10],dtype=torch.double)
    assert (2+.1*a.mean()).item()==pytest.approx(2.115)
    assert (2+.1*a.sum()/3).item()==pytest.approx(2.0766666667)


def test_10_07_layers(tiny):
    m = torch.tensor([[2,3,1,2],[2,1,3,2]])
    assert m.sum(dim=0).tolist()==[4]*4
    model = initialize(tiny)
    for i,counts in enumerate(m,1):
        state = RouterBiasState(model.blocks[i].ffn)
        update_router_bias(state,counts,.01)
    first,second = (b.ffn.bias for b in model.blocks[1:])
    assert_close(first,first.new_tensor([0.,-.01,.01,0.]))
    assert torch.equal(first,-second)


@torch.no_grad()
def test_10_08_reduction(tiny,xy):
    model = initialize(tiny)
    model.head.weight.zero_()
    out = model(*xy)
    assert out["logits"].numel()==464 and xy[1].numel()==16
    for m in out["router_metrics"].values():
        assert m["counts"].sum()==32
    assert out["lm_loss"].item()==pytest.approx(log(29))


def test_10_09_bias(tiny):
    state = RouterBiasState(initialize(tiny).blocks[1].ffn)
    for m,b in [([10,14,3,5],[-.01,-.01,.01,.01]),([8,9,8,7],[-.01,-.02,.01,.02])]:
        update_router_bias(state,torch.tensor(m),.01)
        assert state.snapshot().tolist()==pytest.approx(b)


def test_10_10_crop(tiny):
    model = initialize(replace(tiny,context=4))
    ids,positions = [],[]
    model.embed.token.register_forward_pre_hook(lambda _,a:ids.append(a[0].clone()))
    model.embed.position.register_forward_pre_hook(lambda _,a:positions.append(a[0].clone()))
    for prompt in ("ada s","ada se"):
        sample(model,prompt,count=1)
    assert [decode(row[0]) for row in ids]==["da s","a se"]
    assert [p.tolist() for p in positions]==[[0,1,2,3]]*2
    assert torch.equal(ids[0][0],encode("da s"))


def test_10_11_future():
    a,b = torch.tensor([[0],[1],[0]]),torch.tensor([[0],[1],[1]])
    def first(ids):
        return bool(plan(ids,1,2,1).keep[0,0])
    def last(ids):
        return bool(plan(ids.flip(0),1,2,1).keep[-1,0])
    assert first(a) and first(b)
    assert not last(a) and last(b)


def test_10_12_independent():
    ids = torch.zeros(4,1,dtype=torch.long)
    both = plan(ids,2,2,1).keep
    alone = plan(ids[2:],1,2,1).keep
    pooled = plan(ids,1,2,1).keep
    assert both.flatten().tolist()==[True,False,True,False]
    assert torch.equal(alone,both[2:])
    assert not torch.equal(alone,pooled[2:])


def test_10_13_embeddings():
    c = smoke()
    total,active,touched = parameters(c)
    assert active-touched==11648 and touched==530048
    model = MiniDeepSeekMoE(c)
    model.head.weight = model.embed.token.weight
    assert total-sum(p.numel() for p in model.parameters())==3712
    assert touched-c.width==529920


def test_10_14_padding():
    c = smoke()
    slots = 2*c.experts*c.capacity
    empty = slots-(32-8)
    assert slots==32 and empty==8
    assert empty*3*c.width*c.routed==393216


def test_10_15_experts():
    a,b = smoke(),replace(smoke(),experts=8)
    assert parameters(b)[0]-parameters(a)[0]==197120
    assert parameters(b)[1]-parameters(a)[1]==512
    assert [2*c.experts*c.capacity for c in (a,b)]==[32,64]
