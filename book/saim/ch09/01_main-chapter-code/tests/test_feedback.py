"""Gradient, ownership, ranking and feedback checks for the bias controller."""
from math import log
import pytest
import torch
from torch.testing import assert_close
from step_01_cost import choose, demand, toy
from step_02_state import RouterBiasState, build, optimizer
from step_03_ranking import check_gates, contribution, example
from step_04_feedback import cycle, direction, update_router_bias


@pytest.mark.parametrize("alpha,expected", [(0.,-.02),(.1,.0175),(.2,.055)])
def test_competing_slopes(alpha, expected):
    x = torch.tensor(log(3), dtype=torch.double, requires_grad=True)
    lm, aux, total = toy(x, alpha)
    assert lm.item() == pytest.approx(.4)
    assert aux.item() == pytest.approx(1.5)
    assert total.item() == pytest.approx(.4+1.5*alpha)
    grad, = torch.autograd.grad(total, x)
    assert grad.item() == pytest.approx(expected)
    h = 1e-5
    centered = (toy(x+h,alpha)[2]-toy(x-h,alpha)[2])/(2*h)
    assert_close(centered, grad, atol=1e-10, rtol=0)


def test_trainable_matrix_and_buffer():
    model = build()
    layer = model.blocks[-1].ffn
    trainable = [v for v in model.parameters() if v.requires_grad]
    assert len(trainable)==1 and trainable[0] is layer.router.weight
    assert tuple(trainable[0].shape)==(4,32) and trainable[0].dtype==torch.double
    assert dict(layer.named_buffers())["bias"] is layer.bias
    assert not layer.bias.requires_grad and layer.bias.ndim == 1
    assert "bias" not in dict(layer.named_parameters())
    assert layer.bias.tolist()==[0.]*4 and layer.c==8
    assert "blocks.1.ffn.bias" in model.state_dict()


def test_single_owner_survives_dtype_change():
    model = build().train()
    state = RouterBiasState(model.blocks[-1].ffn)
    old = state.snapshot()
    model.float()
    update_router_bias(state,torch.tensor([8,2,1,1]),.02)
    assert old.dtype == torch.float64 and not old.any()
    assert state.snapshot().dtype == torch.float32
    assert_close(state.snapshot(), torch.tensor([-.02,.02,.02,.02]))


def test_optimizer_and_controller_mutate_disjoint_tensors():
    layer = build().train().blocks[-1].ffn
    state = RouterBiasState(layer)
    previous = layer.router.weight.detach().clone()
    bias = state.snapshot()
    opt = optimizer(layer)
    opt.zero_grad(set_to_none=True)
    layer.router.weight.square().sum().backward()
    opt.step()
    assert_close(layer.router.weight, .8*previous)
    assert torch.equal(state.snapshot(), bias)
    post = layer.router.weight.detach().clone()
    update_router_bias(state, torch.tensor([8,2,1,1]), .02)
    assert torch.equal(post, layer.router.weight)
    assert not torch.equal(layer.bias, bias)
    assert layer.bias.grad is None and not layer.bias.requires_grad
    assert not state.snapshot().requires_grad


@pytest.mark.parametrize("bad", ["parameter","absent","grad"])
def test_invalid_ownership(bad):
    layer = build().blocks[-1].ffn
    if bad == "parameter":
        layer.bias = torch.nn.Parameter(layer.bias)
    elif bad == "absent":
        del layer.bias
    else:
        layer.bias.requires_grad_()
    with pytest.raises(ValueError):
        RouterBiasState(layer)


@pytest.mark.parametrize("d,pair,g", [(0.,[0,1],6/11),(.08,[0,1],6/11),
                                      (.12,[2,1],4/9),(.14,[2,1],4/9)])
def test_selection_and_weighting(d,pair,g):
    s, b, ids, w = example(d)
    assert ids.tolist()==[pair]
    assert_close(w, s.new_tensor([[g,1-g]]))
    check_gates(s, ids, w)
    if d:
        wrong = (s+b).gather(1,ids)
        with pytest.raises(AssertionError):
            check_gates(s,ids,wrong/wrong.sum())


def test_fixed_ids_give_same_gradients_despite_different_biases():
    x = example(.12)[0].logit().requires_grad_()
    def gradient(d):
        _, b, pair, _ = example(d)
        ids, w = choose(x,b,2)
        assert torch.equal(ids,pair)
        return torch.autograd.grad(w[0,0], x)[0]
    a, b = gradient(.12), gradient(.14)
    assert_close(a,b,rtol=0,atol=0)
    assert a[0,0]==0 and a[0,3]==0 and a[0,2]>0 and a[0,1]<0


def test_output_and_lower_id_tie():
    assert_close(contribution(), torch.tensor([[4.,5.]],dtype=torch.double))
    logits = torch.zeros(2,4,dtype=torch.double)
    ids, w = choose(logits,logits.new_tensor([.25,.25,.25,0.]),2)
    assert ids.tolist() == [[0,1],[0,1]]
    assert_close(w, logits.new_full((2,2),.5))


@pytest.mark.parametrize("m,d", [([8,2,1,1],[-1,1,1,1]), ([1,1,1,1],[0,0,0,0]),
                                 ([3,3,2,2],[-1,-1,1,1]), ([0,4,2,2],[1,-1,0,0]),
                                 ([7],[0]), ([0,2],[1,-1]), ([2,0,1],[-1,1,0])])
def test_signs(m,d):
    counts = torch.tensor(m)
    before = counts.clone()
    assert direction(counts).tolist() == d
    assert torch.equal(counts,before)


@pytest.mark.parametrize("bad", [[],[0]*4,[-1,4,1,1],[2**62,0,0,0]])
def test_invalid_counts(bad):
    with pytest.raises(ValueError):
        direction(torch.tensor(bad,dtype=torch.long))


@pytest.mark.parametrize("bad", [torch.zeros(1,4,dtype=torch.long),torch.ones(4),
                                 torch.arange(4,dtype=torch.int32),torch.tensor(3)])
def test_invalid_type_or_rank(bad):
    with pytest.raises(ValueError):
        direction(bad)


@pytest.mark.parametrize("bad", [float("nan"),float("inf"),float("-inf"),-.01,
                                  False,torch.tensor(.01),".01"])
def test_invalid_rate_cannot_mutate_state(bad):
    layer = build().train().blocks[-1].ffn
    state = RouterBiasState(layer)
    before = state.snapshot()
    with pytest.raises(ValueError):
        update_router_bias(state,torch.tensor([0,4,2,2]),bad)
    assert torch.equal(before,state.snapshot())


def test_reject_wrong_expert_count():
    layer = build().train().blocks[-1].ffn
    with pytest.raises(ValueError):
        update_router_bias(RouterBiasState(layer),torch.tensor([0,4]),.1)


def test_feedback_disabled_for_eval():
    model = build().eval()
    state = RouterBiasState(model.blocks[-1].ffn)
    with pytest.raises(RuntimeError):
        update_router_bias(state,torch.tensor([8,2,1,1]),.02)
    assert not state.snapshot().any()


def test_zero_rate_and_balanced_counts_leave_buffer_unchanged():
    layer = build().train().blocks[-1].ffn
    b = layer.bias
    state = RouterBiasState(layer)
    update_router_bias(state,torch.tensor([8,2,1,1]),.02)
    original = state.snapshot()
    update_router_bias(state,torch.tensor([1,1,1,1]),.1)
    update_router_bias(state,torch.tensor([5,1,1,1]),0.)
    assert layer.bias is b and torch.equal(state.snapshot(),original)


def test_demand_includes_denied_requests():
    ids = torch.tensor([0]*8+[1]*2+[2,3])[:,None]
    counts = demand(ids,4)
    assert counts.tolist() == [8,2,1,1]
    served = counts.clamp_max(2)
    assert served.tolist() == [2,2,1,1]
    assert not torch.equal(direction(counts),direction(served))


def test_two_cycle():
    rows = list(cycle())
    assert len(rows) == 3
    assert [r.tolist() for _,r in rows]==[[2,0],[0,2],[2,0]]
    assert torch.equal(rows[0][0],rows[2][0])
    assert rows[1][0].tolist()==pytest.approx([-.02,.02])
    assert (rows[0][1]+rows[1][1]).tolist()==[2,2]
