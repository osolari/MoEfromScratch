"""Check pre-admission accounting, both smooth penalties and their gradients."""
from math import log
import pytest
import torch
from torch.testing import assert_close
from step_01_demand import demand, example, from_logits, plan, summarize
from step_02_auxiliary import auxiliary, fixed_gradient, shares
from step_04_zloss import z_loss


@pytest.mark.parametrize("balanced", [False, True])
def test_demand_and_admission_are_distinct(balanced):
    x = example(balanced)
    ids, w = from_logits(x)
    keep = plan(ids, 1, 4, 2).keep
    assert ids.shape == w.shape == keep.shape == (4, 2)
    counts = [2, 2, 2, 2] if balanced else [4, 4, 0, 0]
    served = [2, 2, 2, 2] if balanced else [2, 2, 0, 0]
    assert demand(ids, 4).tolist() == counts
    assert ids[keep].bincount(minlength=4).tolist() == served
    stats = summarize(ids, keep, 4)
    assert [stats[f"m{i}"] for i in range(4)] == counts
    assert stats["empty"] == counts.count(0)
    assert stats["peak"] == max(counts)/2
    assert stats["dropped"] == 8-sum(served)
    assert_close(w, x.new_tensor([[6/11, 5/11]]*4))


@pytest.mark.parametrize("quota", [1, 2, 3, 4])
def test_capacity_changes_work_but_not_demand(quota):
    logits = example()
    ids, _ = from_logits(logits)
    keep = plan(ids, 1, 4, quota).keep
    record = summarize(ids, keep, 4)
    assert record["dropped"] == 8-2*quota
    assert record["empty"] == 2 and record["peak"] == 2
    assert auxiliary(logits, ids).item() == pytest.approx(1.5)


def test_auxiliary_uses_full_probabilities_and_detached_counts():
    x = example().requires_grad_()
    ids, _ = from_logits(x)
    f, mass = shares(x, ids)
    assert not f.requires_grad and mass.requires_grad
    assert_close(f, x.new_tensor([.5, .5, 0., 0.]))
    assert_close(mass, x.new_tensor([.5, .25, .125, .125]))
    grad, = torch.autograd.grad(auxiliary(x, ids), x)
    expected = x.new_tensor([1/16, 1/32, -3/64, -3/64])
    assert_close(grad, expected.repeat(4, 1), atol=1e-14, rtol=0)


def test_balanced_and_tied_have_same_value_different_gradients():
    for tied in (False, True):
        x = torch.zeros_like(example()) if tied else example(True)
        x.requires_grad_()
        ids, _ = from_logits(x)
        loss = auxiliary(x, ids)
        assert loss.item() == pytest.approx(1.)
        grad, = torch.autograd.grad(loss, x)
        if tied:
            assert ids.tolist() == [[0, 1]]*4
            assert grad.abs().max() > 0
        else:
            assert grad.abs().max() < 1e-14


@pytest.mark.parametrize("n,e,k", [(1, 1, 1), (4, 3, 1), (2, 4, 3), (7, 5, 5)])
def test_fractions_and_derivatives_for_different_fanout(n, e, k):
    generator = torch.Generator().manual_seed(247)
    x = torch.randn((e, n), generator=generator, dtype=torch.float64).T
    x.requires_grad_()
    ids, _ = from_logits(x, k)
    f, mass = shares(x, ids)
    counts = [ids.flatten().tolist().count(i) for i in range(e)]
    assert_close(f, x.new_tensor(counts)/(n*k))
    assert mass.sum().item() == pytest.approx(1.)
    assert f.sum().item() == pytest.approx(1.)
    grad, = torch.autograd.grad(auxiliary(x, ids), x)
    assert_close(grad, fixed_gradient(x, ids), atol=1e-13, rtol=0)
    assert grad.sum(1).abs().max() <= 1e-13


def test_expert_relabeling_permutes_counts_and_preserves_losses():
    x = example(True)
    permutation = torch.tensor([1, 3, 2, 0])
    ids, _ = from_logits(x)
    changed = x[:, permutation]
    other, _ = from_logits(changed)
    assert_close(permutation[other], ids)
    assert_close(demand(other, 4), demand(ids, 4)[permutation])
    assert_close(auxiliary(changed, other), auxiliary(x, ids))
    assert_close(z_loss(changed), z_loss(x))


def test_batch_repetition_preserves_means_and_divides_gradients():
    x = example().requires_grad_()
    repeated = x.detach().repeat(3, 1).requires_grad_()

    def evaluate(u):
        ids, _ = from_logits(u)
        result = auxiliary(u, ids) + z_loss(u)
        grad, = torch.autograd.grad(result, u)
        return result, grad

    loss, grad = evaluate(x)
    new_loss, new_grad = evaluate(repeated)
    assert_close(loss, new_loss)
    assert_close(new_grad, grad.repeat(3, 1)/3)


def test_same_logits_different_reduction_scope():
    x = example()[:2]
    y = x.roll(2, dims=1)
    def loss(t):
        return auxiliary(t, from_logits(t)[0])
    assert (0.5*(loss(x)+loss(y))).item() == pytest.approx(1.5)
    assert loss(torch.cat((x, y))).item() == pytest.approx(1.)


@pytest.mark.parametrize("offset", [-8., -log(8), .5, 8.])
def test_common_shift_invariances_and_z_loss(offset):
    x = example()
    moved = x + offset
    first, w = from_logits(x)
    second, v = from_logits(moved)
    assert_close(first, second)
    assert_close(auxiliary(x, first), auxiliary(moved, second))
    assert_close(x.softmax(1), moved.softmax(1))
    assert not torch.allclose(w, v)
    assert z_loss(moved).item() == pytest.approx((log(8)+offset)**2)
    if offset == -log(8):
        assert_close(v, x.new_tensor([[5/8, 3/8]]*4))


def test_z_loss_uses_mean_of_squares_and_correct_gradient():
    x = example()[:2].clone() - log(8)
    x[0] += 3
    x[1] -= 3
    x.requires_grad_()
    h = x.logsumexp(1)
    assert abs(h.mean().item()) < 1e-14
    loss = z_loss(x)
    assert loss.item() == pytest.approx(9.)
    gradient, = torch.autograd.grad(loss, x)
    assert_close(gradient, h[:, None]*x.softmax(1), rtol=0, atol=1e-13)


@pytest.mark.parametrize("offset", [-1000., 1000.])
def test_extreme_logit_shifts_stay_finite(offset):
    x = (example()+offset).requires_grad_()
    ids, gates = from_logits(x)
    value = auxiliary(x, ids) + z_loss(x)
    grad, = torch.autograd.grad(value, x)
    assert gates.isfinite().all() and grad.isfinite().all()
    assert_close(gates.sum(1), x.new_ones(4))
    assert z_loss(x).item() == pytest.approx((offset+log(8))**2)


def test_central_differences_with_fixed_assignments():
    x = example().requires_grad_()
    ids, _ = from_logits(x)
    assert torch.autograd.gradcheck(lambda t: auxiliary(t, ids), (x,))
    assert torch.autograd.gradcheck(z_loss, (x,))


@pytest.mark.parametrize("bad", [torch.empty(0, 4), torch.empty(3, 0),
    torch.ones(2, 3, 4), torch.ones(3, 4, dtype=torch.int32),
    torch.tensor([[float('inf')]]), torch.tensor([[float('nan')]])])
def test_bad_logits_rejected(bad):
    with pytest.raises(ValueError):
        z_loss(bad)
    with pytest.raises(ValueError):
        auxiliary(bad, torch.tensor([[0]]))


@pytest.mark.parametrize("bad", [torch.tensor([[0]]), torch.tensor([0, 1, 2, 3]),
    torch.tensor([[0, 0]]*4), torch.tensor([[-1]]*4), torch.tensor([[4]]*4),
    torch.empty((4, 0), dtype=torch.long), torch.zeros((4, 1))])
def test_bad_ids_rejected(bad):
    with pytest.raises(ValueError):
        auxiliary(example(), bad)


@pytest.mark.parametrize("keep", [torch.ones((4, 2)), torch.ones((4, 1), dtype=torch.bool)])
def test_bad_admission_mask_rejected(keep):
    with pytest.raises(ValueError):
        summarize(from_logits(example())[0], keep, 4)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_router_statistics_use_float32(dtype):
    x = (example() + 1000.).to(dtype).requires_grad_()
    ids, _ = from_logits(x)
    for loss in (z_loss, lambda v: auxiliary(v, ids)):
        ref = x.detach().float().requires_grad_()
        actual, expected = loss(x), loss(ref)
        assert actual.dtype == torch.float32 and actual.isfinite()
        assert_close(actual, expected, rtol=0, atol=0)
        g, = torch.autograd.grad(actual, x)
        want, = torch.autograd.grad(expected, ref)
        assert g.isfinite().all()
        assert_close(g, want.to(dtype), rtol=0, atol=0)
    assert_close(fixed_gradient(x, ids), fixed_gradient(x.float(), ids), rtol=0, atol=0)

    rows = 65_536
    repeated = torch.zeros(rows, 4, dtype=dtype)
    pairs = torch.tensor([[0, 1]]).expand(rows, 2)
    f, mass = shares(repeated, pairs)
    assert_close(f, torch.tensor([.5, .5, 0., 0.]))
    assert_close(mass, torch.full((4,), .25))


def test_z_loss_rejects_out_of_range_square_even_when_coefficient_is_zero():
    with pytest.raises(ValueError, match="Nonfinite z-loss"):
        0. * z_loss(torch.tensor([[1.e30, 0.]]))
