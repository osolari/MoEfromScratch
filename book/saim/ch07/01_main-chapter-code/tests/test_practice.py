"""One PyTorch check per Chapter 7 exercise."""
import math
import pytest
import torch
from torch.testing import assert_close
from step_01_demand import demand, example, from_logits, plan, summarize
from step_02_auxiliary import auxiliary, shares
from step_03_objective import batches, build
from step_04_zloss import objective, z_loss
from step_05_update import snapshot
from step_06_compare import compare


def test_07_01_request_and_token_fractions():
    ids = torch.tensor([[0, 1], [0, 2], [0, 1], [0, 3]])
    m = demand(ids, 4)
    assert m.tolist() == [4, 2, 1, 1]
    assert (m.double()/ids.numel()).tolist() == [.5, .25, .125, .125]
    assert (ids == 0).any(1).double().mean() == 1
    stats = summarize(ids, plan(ids, 1, 4, 4).keep, 4)
    assert stats["peak"] == 2 and stats["empty"] == 0


def test_07_02_served_counts_hide_imbalanced_demand():
    cases = [([[0, 1]]*4, [4, 4, 0, 0], [1, 1, 0, 0], 6),
             ([[0, 1]]*3 + [[2, 3]], [3, 3, 1, 1], [1, 1, 1, 1], 4)]
    for rows, counts, served, dropped in cases:
        ids = torch.tensor(rows)
        keep = plan(ids, 1, 4, 1).keep
        assert demand(ids, 4).tolist() == counts
        assert ids[keep].bincount(minlength=4).tolist() == served
        assert summarize(ids, keep, 4)["dropped"] == dropped


def test_07_03_value_below_one():
    symmetric = torch.tensor([[.9, .1], [.2, .8]], dtype=torch.float64).log()
    assert auxiliary(symmetric, from_logits(symmetric, 1)[0]).item() == pytest.approx(1)
    x = torch.tensor([[.51, .49], [.51, .49], [.01, .99]], dtype=torch.float64).log()
    ids, _ = from_logits(x, 1)
    f, p = shares(x, ids)
    assert_close(f, x.new_tensor([2/3, 1/3]))
    assert_close(p, x.new_tensor([1.03, 1.97])/3)
    assert auxiliary(x, ids).item() == pytest.approx(2*4.03/9)


def test_07_04_wrong_denominator():
    x = example()
    ids, _ = from_logits(x)
    f, p = shares(x, ids)
    wrong = demand(ids, 4).double()/len(x)
    assert_close(wrong, 2*f)
    assert wrong.sum() == 2
    value = 4*wrong.dot(p)
    assert value.item() == pytest.approx(3.)
    assert_close(.05*value, .1*auxiliary(x, ids))


def test_07_05_unselected_logit():
    x = example().requires_grad_()
    ids, _ = from_logits(x)
    grad, = torch.autograd.grad(auxiliary(x, ids), x)
    assert grad[0, 2].item() == pytest.approx(-3/64)
    shifted = x.detach().clone()
    shifted[0, 2] = shifted[0, 1]
    assert shifted[0, 2].item() == pytest.approx(math.log(2))
    assert from_logits(shifted)[0][0].tolist() == [0, 1]
    shifted[0, 2] += 1e-6
    assert from_logits(shifted)[0][0].tolist() == [0, 2]


def test_07_06_total_loss_and_task_loss_can_disagree():
    x, y = example(), example(True)
    a = auxiliary(x, from_logits(x)[0])
    b = auxiliary(y, from_logits(y)[0])
    threshold = (.83-.80)/(a-b)
    assert threshold.item() == pytest.approx(.06)
    assert .83+.1*b < .80+.1*a
    assert .83+.05*b > .80+.05*a


def test_07_07_rejected_gate_still_has_derivative():
    x = example().requires_grad_()
    _, w = from_logits(x)
    keep = torch.tensor([False, True])
    multiple = (w[0]*keep*x.new_tensor([.5, 1.])).sum()
    grad, = torch.autograd.grad(multiple, x)
    assert multiple.item() == pytest.approx(5/11)
    assert grad[0, 0].item() == pytest.approx(-6/121)


def test_07_08_zero_penalty_sharp_choice():
    x = torch.tensor([[.97, .01, .01, .01]]*4, dtype=torch.float64).log()
    ids, _ = from_logits(x)
    assert ids.tolist() == [[0, 1]]*4
    assert z_loss(x) < 1e-24
    assert summarize(ids, plan(ids, 1, 4, 2).keep, 4)["peak"] == 2
    assert auxiliary(x, ids).item() == pytest.approx(1.96)


def test_07_09_square_first():
    offsets = torch.tensor([2., -2.], dtype=torch.float64, requires_grad=True)
    x = example()[:2].log_softmax(1) + offsets[:, None]
    penalty = z_loss(x)
    assert x.logsumexp(1).mean().square() < 1e-24
    assert penalty.item() == pytest.approx(4.)
    grad, = torch.autograd.grad(penalty, offsets)
    assert_close(grad, offsets)


def test_07_10_two_confidences():
    x = torch.zeros((2, 4), dtype=torch.float64)
    x[1, 0] = 12
    p = x.softmax(1)[:, 0]
    w = from_logits(x)[1][:, 0]
    assert_close(p, x.new_tensor([.25, 1/(1+3*math.exp(-12))]))
    assert_close(w, x.new_tensor([.5, 2/(3+math.exp(-12))]))
    assert p[1] > .9999 and w[1] < 2/3


def test_07_11_pool_unequal_batches():
    a, b = torch.tensor([[0, 1]]), torch.tensor([[2, 3]]*3)
    left, right = demand(a, 4).double(), demand(b, 4).double()
    avg = (left/a.numel()+right/b.numel())/2
    assert_close(avg, left.new_full((4,), .25))
    all_ids = torch.cat((a, b))
    f = demand(all_ids, 4).double()/all_ids.numel()
    assert_close(f, left.new_tensor([1, 1, 3, 3])/8)
    assert 4*f.max() == 1.5


def test_07_12_local_congestion():
    x = torch.cat([example(), example().roll(2, 1)])
    ids, _ = from_logits(x)
    keep = plan(ids, 2, 4, 2).keep
    assert auxiliary(x, ids).item() == pytest.approx(1.)
    assert (~keep).sum() == 8
    assert (~keep.any(1)).sum() == 4
    assert plan(ids, 1, 4, 4).keep.all()


def test_07_13_check_a_log_record():
    row = snapshot(objective(build(), batches()[0], .1, .01))
    m = torch.tensor([row[f"m{i}"] for i in range(4)])
    assert m.tolist() == [38, 90, 66, 62]
    assert m.sum() == 256 and row["peak"] == 1.40625
    minimum = (m-8*8).clamp_min(0).sum().item()
    assert 26 < minimum == 28 < row["dropped"] == 34


def test_07_14_validation_delta_after_twenty_steps():
    train, valid = batches()
    task, both = (compare(k, train, valid)[-1] for k in ("task", "both"))
    assert task["step"] == both["step"] == 20
    assert task["split"] == both["split"] == "valid"
    assert (task["dropped"], both["dropped"]) == (38, 36)
    assert both["lm"]-task["lm"] == pytest.approx(7.09574421351e-4, abs=1e-9, rel=0)


def test_07_15_common_motion_of_router_rows():
    x = torch.eye(4, dtype=torch.float64)
    weight = example().T
    movement = x.new_full((4,), -math.log(8))
    old, new = x @ weight.T, x @ (weight+movement).T
    ids, gates = from_logits(old)
    other, moved = from_logits(new)
    assert_close(ids, other)
    assert_close(new.softmax(1), old.softmax(1))
    assert_close(auxiliary(new, other), auxiliary(old, ids))
    assert_close(new.logsumexp(1)-old.logsumexp(1), x @ movement)
    def task(w):
        score = w @ x.new_tensor([.5, 1.])
        return torch.nn.functional.softplus(-score).mean()
    assert task(moved) > task(gates)
