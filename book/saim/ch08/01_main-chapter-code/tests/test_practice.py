"""One PyTorch check for each Chapter 8 exercise."""
import math
import pytest
import torch
from torch.testing import assert_close

from step_01_shared import ExpertMLP, fixture, load_dense
from step_02_bank import FINE, Spec, budget, copy_slice
from step_03_layer import MiniDeepSeekMoELayer, choose
from step_04_combine_paths import branches, demo
from step_05_usage import usage
from step_06_split_decoder import study, validation


@pytest.fixture(scope="module")
def panel():
    return study(load_dense(),validation())


def test_08_01():
    z, shared = fixture()
    layer = MiniDeepSeekMoELayer(Spec(2,4,2,2,1,2),c=2).double()
    layer.shared = shared
    with torch.no_grad():
        layer.router.weight.zero_()
    assert not layer.parts(z).keep[2].any()
    f = layer(z)[0,2]
    u = 1/(1+math.exp(-1))
    assert_close(f,z.new_tensor([u,u]))
    assert_close(f+z.new_tensor([2,-1]),z.new_tensor([2+u,-1+u]))


def test_08_02():
    z, shared = fixture()
    z[0,2].zero_()
    seen = []
    expert = shared.experts[0]
    handle = expert.register_forward_hook(lambda m,args,y: seen.append(args[0]))
    try:
        shared(z)[0,2].sum().backward()
    finally:
        handle.remove()
    assert len(seen)==1 and torch.equal(seen[0],z)
    assert expert.down.weight.grad.norm().item()==0


def test_08_03():
    source = ExpertMLP(4,7).double()
    a,b = ExpertMLP(4,3).double(),ExpertMLP(4,4).double()
    copy_slice(a,source,0)
    copy_slice(b,source,3)
    assert a.down.weight.shape==(4,3) and b.down.weight.shape==(4,4)
    assert sum(p.numel() for m in (a,b) for p in m.parameters())==84
    z = torch.eye(4,dtype=torch.double)
    assert_close(a(z)+b(z),source(z),atol=1e-12,rtol=0)


def test_08_04():
    a,b = torch.tensor([2.,8.]),torch.tensor([-3.,6.])
    g = .75
    y = 2*g*a + 2*(1-g)*b
    assert_close(y,a.new_tensor([1.5,15]))
    assert_close(y-(a+b),a.new_tensor([2.5,1.]))
    assert_close(y-(a+b),(2*g-1)*(a-b))


def test_08_05():
    assert budget(Spec(32,8,4,8,1,32))==(9216,6144,256)
    cfg = Spec(32,8,2,8,1,32)
    assert budget(cfg)==(9216,4608,256)
    layer = MiniDeepSeekMoELayer(cfg)
    assert sum(p.numel() for p in layer.parameters())==9216+256


def test_08_06():
    x = torch.tensor([[.6,.3,.2,.1]],dtype=torch.double).logit()
    for offset in (.15,.25):
        ids,w = choose(x,x.new_tensor([0.,0.,offset,0.]),2)
        assert ids.tolist()==[[0,2]]
        assert_close(w,x.new_tensor([[.75,.25]]))


def test_08_07():
    s = torch.tensor([[.5,.25,.25,.125],[.5,.25,5/16,.125]],dtype=torch.double)
    ids,w = choose(s.logit(),s.new_zeros(4),2)
    assert ids.tolist()==[[0,1],[0,2]]
    assert_close(w,s.new_tensor([[2/3,1/3],[8/13,5/13]]))


def test_08_08():
    layer = MiniDeepSeekMoELayer(FINE,c=16)
    z = torch.ones(1,16,FINE.d)
    p = layer.parts(z)
    shared = len(layer.shared.experts)*z.shape[1]*FINE.s
    useful = shared+p.keep.sum().item()*FINE.h
    padded = shared+len(layer.bank)*layer.c*FINE.h
    assert (useful,padded,padded/useful)==(1024,1536,1.5)


def test_08_09():
    u,s,paths = demo()
    r = paths.sum(1)
    wrong = {(a,b):2*u+branches(s,r,a,b) for a in (0,1) for b in (0,1)}
    assert_close(wrong[1,1],u.new_tensor([[8.,7.]]))
    assert_close(wrong[0,0],u.new_tensor([[4.,6.]]))
    for k in (0,1):
        assert_close(wrong[1,k]-wrong[0,k],s)
        assert_close(wrong[k,1]-wrong[k,0],r)
    assert not torch.equal(wrong[0,0],u)


def test_08_10():
    u,s,paths = demo()
    second = paths[:,1]
    assert_close(u+branches(s,second),u.new_tensor([[3.,4.]]))
    assert_close(u+branches(s,second/.25),u.new_tensor([[3.,10.]]))


def test_08_11(panel):
    labels,ids,_,_ = panel
    counts,p,_ = usage(ids,labels,4)
    spaces = ids[labels==0]
    assert len(spaces)==27 and counts[0,1]==26
    assert (spaces==1).any(1).double().mean().item()==pytest.approx(26/27)
    assert p[0,1].item()==pytest.approx(26/54)


def test_08_12():
    ids = torch.tensor([[0,1],[2,3],[0,2],[1,3]])
    labels = torch.tensor([0,0,1,1])
    _,p,tv = usage(ids,labels,4)
    assert tv.item()==0.
    assert_close(p[:2],p.new_full((2,4),.25))
    pairs = [set(map(tuple,ids[labels==k].tolist())) for k in (0,1)]
    assert pairs[0].isdisjoint(pairs[1])


def test_08_13(panel):
    _,ids,gates,_ = panel
    assert ids[2].tolist()==[2,1]
    coeff = 2*gates[2][ids[2]<2].sum()
    assert_close(coeff,2*(1-gates[2,0]))
    assert coeff.item()==pytest.approx(.91490,abs=1e-5)


def test_08_14(panel):
    g = torch.linspace(0,1,17,dtype=torch.double)[:,None]
    s,a,b = g.new_tensor([[1,-1],[2,8],[-3,6]])
    both = s + 2*g*a + 2*(1-g)*b
    swapped = s + 2*g*b + 2*(1-g)*a
    assert_close((both+swapped)/2,(s+a+b).expand_as(both))
    values = panel[-1]
    midpoint = (values["both"]+values["swapped"]).mean()/2
    assert midpoint.item()==pytest.approx(.2814494,abs=1e-7)
    assert midpoint > values["baseline"].mean()


def test_08_15(panel):
    values = panel[-1]
    delta = (values["both"]-values["swapped"]).reshape(8,16).mean(1)
    omitted = delta[torch.arange(8)!=6].mean()
    assert_close(omitted,(8*delta.mean()-delta[6])/7)
    assert delta.mean().item()==pytest.approx(.002106069,abs=1e-9)
    assert omitted.item()==pytest.approx(-.0006040505,abs=1e-9)
    assert omitted < 0 < delta.mean()
