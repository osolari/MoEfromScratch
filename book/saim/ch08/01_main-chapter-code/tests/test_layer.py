"""Projection slicing, selection, packing, residual ownership and gradients."""
from copy import deepcopy
import math

import pytest
import torch
from torch.testing import assert_close

from step_01_shared import ExpertMLP, SharedExpertMLP, fixture
from step_02_bank import Spec, DEFAULT, SMOKE, FINE, ExpertBank, budget, copy_slice
from step_03_layer import MiniDeepSeekMoELayer, choose
from step_04_combine_paths import branches, demo


@pytest.mark.parametrize("cfg", [SMOKE, DEFAULT, FINE])
@torch.no_grad()
def test_shapes_and_distinct_parameter_sets(cfg):
    layer = MiniDeepSeekMoELayer(cfg)
    z = torch.randn(2, 3, cfg.d)
    p = layer.parts(z)
    assert p.shared.shape == p.routed.shape == z.shape
    assert p.ids.shape == p.gates.shape == p.keep.shape == (6, cfg.k)
    assert p.keep.all()
    assert_close(p.gates.sum(1), torch.ones(6))
    assert_close(layer(z), p.shared+p.routed)
    shared = sum(v.numel() for v in layer.shared.parameters())
    bank = sum(v.numel() for v in layer.bank.parameters())
    router = sum(v.numel() for v in layer.router.parameters())
    stored, active, rank = budget(cfg)
    assert shared == 3*cfg.d*cfg.m*cfg.s and bank == cfg.e*3*cfg.d*cfg.h
    assert stored == shared + bank
    assert active == shared + cfg.k*bank//cfg.e
    assert rank == router == cfg.d*cfg.e
    assert stored + rank == sum(v.numel() for v in layer.parameters())
    assert len({p.data_ptr() for p in layer.parameters()}) == 3*(cfg.e+cfg.m)+1


@pytest.mark.parametrize("field", ["d","e","k","h","m","s"])
def test_zero_size(field):
    values = vars(FINE).copy()
    values[field] = 0
    with pytest.raises(ValueError):
        Spec(**values)


@pytest.mark.parametrize("bad", [False,1.5,5])
def test_bad_fanout(bad):
    with pytest.raises(ValueError):
        Spec(32, 4, bad, 16, 1, 32)


@pytest.mark.parametrize("d,h,m", [(0,4,1),(2,-1,1),(2,1,0),(1,1,True)])
def test_shared_sizes(d,h,m):
    with pytest.raises(ValueError):
        SharedExpertMLP(d,h,m)


@pytest.mark.parametrize("k", [1,2,4])
def test_fixed_widths(k):
    cfg = Spec(32, 2*k, k, 32//k, 1, 32)
    bank = ExpertBank(cfg)
    assert budget(cfg) == (9216,6144,64*k)
    assert sum(p.numel() for p in bank.parameters()) == 6144


def test_shared_adds_two_independent_experts_without_averaging():
    z,_ = fixture()
    model = SharedExpertMLP(2,2,2).double()
    for i,m in enumerate(model.experts):
        m.set_example(i)
    y = model(z)
    u = 1/(1+math.exp(-1))
    assert_close(y, 3*u*z)
    for expert in model.experts:
        for i in range(3):
            grad, = torch.autograd.grad(y[0,i].sum(), expert.down.weight,
                                        retain_graph=True)
            assert_close(grad, u*z[0,i].expand(2,2))


def test_disjoint_slices_restore_full_expert_and_input_gradient():
    torch.manual_seed(11)
    source = ExpertMLP(3,7).double()
    x = torch.randn(4,3, dtype=torch.float64, requires_grad=True)
    a,b = ExpertMLP(3,2).double(), ExpertMLP(3,5).double()
    copy_slice(a,source,0,scale=2)
    copy_slice(b,source,2,scale=2)
    left = source(x)
    right = (a(x)+b(x)) / 2
    assert_close(left, right, rtol=0, atol=1e-13)
    grad_out = torch.randn_like(left)
    g1, = torch.autograd.grad(left,x,grad_out)
    g2, = torch.autograd.grad(right,x,grad_out)
    assert_close(g1,g2,rtol=0,atol=1e-13)
    assert not torch.allclose(.75*a(x)+.25*b(x),left)


@pytest.mark.parametrize("width,start", [(3,-1),(3,4),(1,0)])
def test_invalid_slice(width,start):
    with pytest.raises(ValueError):
        copy_slice(ExpertMLP(width,2),ExpertMLP(3,5),start)


def test_bias_changes_membership_only_and_is_saved_as_a_buffer():
    layer = MiniDeepSeekMoELayer(FINE).double()
    score = torch.tensor([[.6,.3,.2,.1]],dtype=torch.float64)
    x = score.logit().requires_grad_()
    b = layer.bias
    assert "bias" in dict(layer.named_buffers())
    assert "bias" not in dict(layer.named_parameters()) and not b.requires_grad
    ids,w = choose(x,b,2)
    assert ids.tolist() == [[0,1]]
    assert_close(w, x.new_tensor([[2/3,1/3]]))
    b[2] = .2
    changed,v = choose(x,b,2)
    assert changed.tolist() == [[0,2]]
    assert_close(v,x.new_tensor([[.75,.25]]))
    g1, = torch.autograd.grad(v[0,0],x)
    b[2] = .25
    _,t = choose(x,b,2)
    g2, = torch.autograd.grad(t[0,0],x)
    assert_close(t,v,rtol=0,atol=0)
    assert_close(g1,g2,rtol=0,atol=0)
    assert_close(g1,x.new_tensor([[.075,0.,-.15,0.]]))
    other = MiniDeepSeekMoELayer(FINE).double()
    other.load_state_dict(layer.state_dict())
    assert_close(other.bias,b)


@pytest.mark.parametrize("k", [1,2,4])
def test_tie_order_is_by_lower_id(k):
    ids,w = choose(torch.zeros(3,4),torch.zeros(4),k)
    assert_close(ids,torch.arange(k).expand(3,k))
    assert_close(w,torch.full((3,k),1/k))


@pytest.mark.parametrize("dtype", [torch.float16,torch.bfloat16])
def test_small_affinities_promote_before_sigmoid(dtype):
    x = torch.tensor([[-20.,-21.]],dtype=dtype)
    _,w = choose(x,torch.zeros(2,dtype=dtype),2)
    assert w.dtype == torch.float32
    p = x.float().sigmoid()
    assert_close(w,p/p.sum())


@pytest.mark.parametrize("bad", [float("inf"),float("-inf"),float("nan")])
@pytest.mark.parametrize("which", ["logit","bias"])
def test_nonfinite_rejected(bad,which):
    x,b = torch.zeros(1,4),torch.zeros(4)
    (b if which=="bias" else x[0])[0] = bad
    with pytest.raises(ValueError):
        choose(x,b,2)


def test_zero_selected_denominator():
    x = torch.tensor([[-1000.,-1000.,0.,1.]])
    with pytest.raises(ValueError,match="sum"):
        choose(x,torch.tensor([1.,1.,0.,0.]),2)


@pytest.mark.parametrize("k", [0,5,-1,True,1.5])
def test_illegal_k(k):
    with pytest.raises(ValueError):
        choose(torch.zeros(1,4),torch.zeros(4),k)


def test_invalid_shapes_and_types():
    for x,b in [(torch.zeros(4),torch.zeros(4)),(torch.zeros(0,4),torch.zeros(4)),
                (torch.zeros(1,4),torch.zeros(1,4)),(torch.zeros(1,4),torch.arange(4)),
                (torch.ones(1,4,dtype=torch.long),torch.zeros(4))]:
        with pytest.raises(ValueError):
            choose(x,b,2)
    layer = MiniDeepSeekMoELayer(FINE)
    for z in [torch.zeros(2,32),torch.ones(2,3,3),torch.empty(1,0,32)]:
        with pytest.raises(ValueError):
            layer(z)


def direct(layer, z, quota):
    """Loop over the windows, following token order with a fresh counter."""
    windows = []
    for window in z:
        counts = [0]*layer.cfg.e
        outputs = []
        for row in window:
            s = torch.sigmoid(layer.router(row))
            ids = sorted(range(len(s)), key=lambda e: -float((s[e]+layer.bias[e]).detach()))
            chosen = ids[:layer.cfg.k]
            denom = s[chosen].sum()
            f = sum(m(row) for m in layer.shared.experts)
            for e in chosen:
                if counts[e] < quota:
                    f = f + (s[e]/denom)*layer.bank[e](row)
                counts[e] += 1
            outputs.append(f)
        windows.append(torch.stack(outputs))
    return torch.stack(windows)


@pytest.mark.parametrize("quota", [1,2,4])
def test_packed_gradients_agree_with_window_loop(quota):
    torch.manual_seed(23)
    a = MiniDeepSeekMoELayer(Spec(3,4,2,5,2,6), c=quota).double()
    a.bias.copy_(a.bias.new_tensor([.1,.2,-.2,0]))
    b = deepcopy(a)
    x = torch.randn(2,4,3,dtype=torch.double,requires_grad=True)
    y = x.detach().clone().requires_grad_()
    fast, slow = a(x), direct(b,y,quota)
    assert_close(fast,slow,atol=1e-12,rtol=0)
    v = torch.randn_like(fast)
    fast.backward(v)
    slow.backward(v)
    assert_close(x.grad,y.grad,atol=1e-12,rtol=0)
    assert a.router.weight.grad.norm() > 0
    for (name,p),(other,q) in zip(a.named_parameters(),b.named_parameters(),strict=True):
        assert name == other
        expected = q.grad if q.grad is not None else torch.zeros_like(p)
        assert_close(p.grad,expected,atol=1e-12,rtol=0)


def test_double_drop_preserves_only_shared_path_and_gradient():
    z,shared = fixture()
    model = MiniDeepSeekMoELayer(Spec(2,4,2,2,1,2), c=2).double()
    model.shared = shared
    with torch.no_grad():
        model.router.weight.zero_()
    p = model.parts(z)
    assert p.keep.tolist() == [[True,True],[True,True],[False,False]]
    assert_close(p.routed[0,2],torch.zeros_like(z[0,2]))
    out = model(z)
    assert_close(out[0,2],shared(z)[0,2])
    out[0,2].sum().backward()
    assert shared.experts[0].down.weight.grad.norm() > 0
    assert model.router.weight.grad.norm() == 0
    for m in model.bank:
        assert m.down.weight.grad.norm() == 0


def test_one_drop_does_not_renormalize_the_survivor():
    layer = MiniDeepSeekMoELayer(Spec(2,4,2,2,1,2),c=1).double()
    x = torch.eye(2,dtype=torch.float64).unsqueeze(0)
    with torch.no_grad():
        choices = x.new_tensor([[.7,.6,.2,.1],[.6,.1,.2,.5]])
        layer.router.weight.copy_(choices.logit().T)
        layer.bank[3].set_example(3)
    p = layer.parts(x)
    assert p.ids.tolist() == [[0,1],[0,3]]
    assert p.keep.tolist() == [[True,True],[False,True]]
    assert_close(p.routed[0,1],layer.bank[3](x[0,1])*(5/11))
    p.routed[0,1].sum().backward()
    assert layer.router.weight.grad[0,1] < 0


@pytest.mark.parametrize("left,right,expected", [
    (True,True,[6,4]), (True,False,[3,2]),
    (False,True,[5,5]), (False,False,[2,3])])
def test_one_residual(left,right,expected):
    u,s,paths = demo()
    y = u + branches(s,paths.sum(dim=1),left,right)
    assert_close(y,u.new_tensor([expected]))
    assert_close(u+branches(s,paths[:,0]),u.new_tensor([[6.,2.]]))


def test_no_broadcasting_across_tokens():
    with pytest.raises(ValueError):
        branches(torch.ones(2,4),torch.ones(1,4))


@pytest.mark.parametrize("dtype,v", [(torch.float32, -88.), (torch.float64, -709.),
                                      (torch.float16, -88.), (torch.bfloat16, -88.)])
def test_tiny_gates_preserve_backward_and_other_rows(dtype, v):
    logits = torch.tensor([[v]*4, [.2, -.5, .5, -.8]], dtype=dtype, requires_grad=True)
    bias = logits.new_tensor([0., 0., .2, .1])
    ids, gates = choose(logits, bias, 2)
    assert ids[0].tolist() == [2, 3]
    assert gates[0].tolist() == [.5, .5]
    grad, = torch.autograd.grad(10*gates[0, 0], logits)
    assert_close(grad, logits.new_tensor([[0., 0., 2.5, -2.5], [0.]*4]), rtol=0, atol=0)
    other_ids, other = choose(logits[1:], bias, 2)
    assert torch.equal(ids[1:], other_ids)
    assert torch.equal(gates[1:], other)


def test_underflowed_slot_recovers_without_changing_rank_or_bias_units():
    x = torch.tensor([[-88., -89., -90.]], requires_grad=True)
    ids, w = choose(x, x.new_zeros(3), 2)
    assert ids.tolist() == [[0, 1]]
    assert_close(w, x[:, :2].softmax(1))
    flipped, reversed_w = choose(x, x.new_tensor([0., .2, 0.]), 2)
    assert torch.equal(flipped, ids.flip(1))
    assert_close(reversed_w, w.flip(1))
    g, = torch.autograd.grad(w[0, 0], x)
    p = 1 / (1+math.exp(-1))
    assert_close(g, x.new_tensor([[p*(1-p), -p*(1-p), 0.]]))


def test_fixed_selection_difference_in_tiny_branch():
    x = torch.tensor([[-709., -709.1, -500.]], dtype=torch.double, requires_grad=True)
    b = x.new_tensor([.2, .1, 0.])
    def first_gate(z):
        ids, w = choose(z, b, 2)
        assert ids.tolist() == [[0, 1]]
        return w[0, 0]
    assert torch.autograd.gradcheck(first_gate, (x,), eps=1e-5, atol=1e-8, rtol=0)


def test_saturation_preserves_stable_affinity_order():
    x = torch.tensor([[40., 41., 42., 43.]], dtype=torch.double)
    ids, gates = choose(x, x.new_zeros(4), 2)
    assert ids.tolist() == [[0, 1]]
    assert gates.tolist() == [[.5, .5]]
