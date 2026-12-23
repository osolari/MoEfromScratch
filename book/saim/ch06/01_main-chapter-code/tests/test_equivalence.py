"""Compare tensors, vector–Jacobian products, dispatch decisions and decoder loss."""
import pytest
import torch
from torch.testing import assert_close

from step_01_requests import (Top2MoELayer, documents, example, load_dense,
                              make_bank, previous, windows)
from step_04_combine import dispatch
from step_05_check import check, derivatives, reference
from step_06_vectorized import Branch, converted, evaluate, run_pair


def layer_and_inputs():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        layer = Top2MoELayer(3, 7, 5).double()
        z = torch.randn((4, 3, 3), dtype=torch.float64).transpose(0, 1)
    assert not z.is_contiguous()
    return layer, z


@pytest.mark.parametrize("c", [1, 2, 3, 5])
def test_worked_outputs_and_derivatives(c):
    z, ids, w = example()
    assert max(check(z, make_bank(), ids, w, c)) <= 1e-10


@pytest.mark.parametrize("k,c", [(1, 1), (2, 1), (3, 2), (5, 4), (5, 6)])
def test_variable_fanout_nonsquare_weight_matrices_and_noncontiguous_inputs(k, c):
    layer, z = layer_and_inputs()
    gen = torch.Generator().manual_seed(11)
    ids = torch.rand(12, 5, generator=gen).argsort(1)[:, :k]
    w = torch.rand(k, 12, generator=gen, dtype=z.dtype).softmax(0).T
    errors = check(z, layer.experts, ids, w, c)
    assert max(errors) <= 1e-10


@pytest.mark.parametrize("c", [1, 2, 4])
def test_router_input_and_bank_gradients(c):
    layer, z = layer_and_inputs()
    z.requires_grad_()
    ids, w = layer.router(z)
    bank = layer.experts
    slow, old = reference(z, bank, ids, w, c)
    fast, new = dispatch(z, bank, ids, w, c)
    assert_close(new, old)
    assert_close(fast, slow, atol=1e-12, rtol=0)
    # Independent router graphs allow each VJP to release its own intermediates.
    inputs = (z, layer.router.proj.weight, *bank.parameters())
    actual = derivatives(fast, inputs)
    ids, w = layer.router(z)
    expected = derivatives(reference(z, bank, ids, w, c)[0], inputs)
    assert actual[1].abs().max().item() > 1e-12
    for got, want in zip(actual, expected, strict=True):
        assert_close(got, want, rtol=0, atol=1e-11)


def test_parameter_absent_from_loop_and_zero_gradient_in_padded_bank():
    z, _, w = example()
    bank = make_bank()
    ids = torch.tensor([[1, 3]]*6)
    slow, _ = reference(z, bank, ids, w, 1)
    fast, _ = dispatch(z, bank, ids, w, 1)
    p = bank[0].down.weight
    old, = torch.autograd.grad(slow.sum(), p, allow_unused=True)
    new, = torch.autograd.grad(fast.sum(), p)
    assert old is None
    assert_close(new, torch.zeros_like(p), rtol=0, atol=0)
    assert max(check(z, bank, ids, w, 1)) <= 1e-10


def test_rows_with_no_paths_keep_only_residual_derivatives():
    z, ids, w = example()
    z.requires_grad_()
    w.requires_grad_()
    f, _ = dispatch(z, make_bank(), ids, w, 1)
    dz, dw = torch.autograd.grad((z+f)[0, 2].sum(), (z, w))
    expected = torch.zeros_like(z)
    expected[0, 2] = 1
    assert_close(dz, expected)
    assert not dw.count_nonzero()


@pytest.mark.parametrize("c", [1, 2])
def test_independent_gate_derivatives_and_rejected_paths(c):
    z, ids, w = example()
    w.requires_grad_()
    bank = make_bank()
    f, keep = dispatch(z, bank, ids, w, c)
    derivative, = torch.autograd.grad(f[..., 1].sum(), w)
    expected = (ids+1).to(w.dtype)*keep*torch.sigmoid(z.new_tensor(1.))
    assert_close(derivative, expected, rtol=0, atol=1e-13)


def test_rejected_logit_remains_in_the_gate_denominator():
    z, ids, w = example()
    logits = w.log().requires_grad_()
    f, _ = dispatch(z, make_bank(), ids, logits.softmax(1), 1)
    grad, = torch.autograd.grad(f[1, 1, 1], logits)
    expected = torch.zeros_like(logits)
    expected[4] = w.new_tensor([-.09, .09])*torch.sigmoid(z.new_tensor(1.))
    assert_close(grad, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize("c", [1, 2])
def test_centered_differences_for_fixed_ids(c):
    z, ids, w = example()
    bank = make_bank()

    def branch(x, gates):
        return dispatch(x, bank, ids, gates, c)[0]

    assert torch.autograd.gradcheck(branch, (z.requires_grad_(), w.requires_grad_()),
                                    fast_mode=True)


def test_permutation_of_batch_windows_preserves_their_individual_quotas():
    layer, z = layer_and_inputs()
    branch = Branch(layer, 1)
    order = torch.tensor([1, 2, 0, 1, 2])
    assert_close(branch(z[order]), branch(z)[order], rtol=0, atol=1e-12)


def test_replacement_keeps_every_parameter_and_key():
    dense = load_dense()
    old = previous(dense, 4)
    new = converted(dense, 4)
    assert sum(p.numel() for p in new.parameters()) == 41728
    assert not any(m.training for m in new.modules())
    assert old.state_dict().keys() == new.state_dict().keys()
    for key, p in old.named_parameters():
        q = new.get_parameter(key)
        assert p.data_ptr() != q.data_ptr()
        assert_close(p, q, rtol=0, atol=0)


@pytest.mark.parametrize("c", [None, 1, 4, 8, 16])
@torch.no_grad()
def test_prefix_consistency_and_isolation(c):
    dense = load_dense()
    model = converted(dense, c)
    x = torch.arange(48).reshape(3, 16) % dense.cfg.vocab
    full = model(x)
    assert_close(full, previous(dense, c)(x), atol=1e-10, rtol=0)
    assert_close(model(x[1:2]), full[1:2], atol=1e-10, rtol=0)
    for t in (1, 6, 11):
        altered = x.clone()
        altered[:, t:] = (x[:, t:]+1) % dense.cfg.vocab
        assert_close(model(x[:, :t]), full[:, :t], atol=1e-10, rtol=0)
        assert_close(model(altered)[:, :t], full[:, :t], atol=1e-10, rtol=0)


@pytest.mark.parametrize("c", [None, 4, 8])
@torch.no_grad()
def test_masses_predict_every_logit_after_final_normalization(c):
    dense = load_dense()
    x = torch.arange(64).reshape(4, 16) % dense.cfg.vocab
    actual, w, keep, error = run_pair(dense, x, c)
    assert error <= 1e-10
    u = dense.blocks[0](dense.embed(x))
    block = dense.blocks[-1]
    u = u + block.attn(block.norm1(u))
    mass = (w*keep).sum(1).reshape(4, 16, 1)
    predicted = u + mass*block.ffn(block.norm2(u))
    assert_close(actual, dense.head(dense.norm(predicted)), rtol=0, atol=1e-10)


@torch.no_grad()
def test_report_uses_target_occurrences_and_includes_empty_positions():
    dense = load_dense()
    _, valid = documents(seed=17)
    rows = windows(valid, dense.cfg.context)
    assert rows.shape == (643, 17)
    sample = rows[[0, 321, 642]]
    cases = evaluate(dense, sample)
    x = sample[:, :-1]
    target = sample[:, 1:]
    for key, c in [("full", None), ("8", 8), ("4", 4)]:
        data = cases[key]
        out = previous(dense, c)(x)
        chosen = out.log_softmax(-1).gather(-1, target[..., None])
        assert data["targets"] == target.numel() == 48
        assert data["nll"] == pytest.approx(-chosen.mean().item(), rel=0, abs=1e-10)
        assert data["dropped"] == data["partial"] + 2*data["empty"]
        assert data["max_abs_error"] <= 1e-10
        assert data["empty"]/48-1e-12 <= data["lost"] <= (data["dropped"]-data["empty"])/48+1e-12
    assert cases["4"]["dropped"] >= 48
    assert cases["full"]["lost"] == cases["full"]["dropped"] == 0
