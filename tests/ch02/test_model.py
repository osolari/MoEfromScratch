"""Tests for the dense LM and training utilities (Section 2.5)."""

from __future__ import annotations

import math

import pytest
import torch

from moe_from_scratch.ch02 import (
    REFERENCE_CORPUS,
    DenseDecoderBlock,
    DenseLM,
    estimate_loss,
    get_batch,
    make_split,
    measure_tokens_per_sec,
    train_step,
)


# ---------- DenseDecoderBlock ----------

def test_decoder_block_preserves_shape():
    torch.manual_seed(0)
    block = DenseDecoderBlock(d_model=16, n_heads=2, hidden=64, context_length=8)
    x = torch.randn(2, 8, 16)
    y = block(x)
    assert y.shape == x.shape


def test_decoder_block_no_future_token_leak():
    """Causality must survive the residual + FFN combo: perturbing position t
    cannot change any output at positions s < t (the FFN is per-token, the
    residual is identity, and attention is masked)."""
    torch.manual_seed(0)
    block = DenseDecoderBlock(d_model=16, n_heads=2, hidden=64, context_length=8).eval()
    x = torch.randn(2, 8, 16)
    with torch.no_grad():
        y = block(x)
    for t in range(1, 8):
        xp = x.clone()
        xp[:, t, :] = torch.randn(2, 16)
        with torch.no_grad():
            yp = block(xp)
        diff = (y[:, :t, :] - yp[:, :t, :]).abs().max().item()
        assert diff == 0.0, f"future leak at t={t}: diff={diff}"


# ---------- DenseLM ----------

def test_dense_lm_forward_shape():
    torch.manual_seed(0)
    model = DenseLM(vocab_size=19, d_model=16, n_heads=2,
                    hidden=64, n_layers=2, context_length=8)
    ids = torch.randint(0, 19, (2, 8))
    logits = model(ids)
    assert logits.shape == (2, 8, 19)


def test_dense_lm_forward_for_shorter_T():
    model = DenseLM(vocab_size=19, d_model=16, n_heads=2,
                    hidden=64, n_layers=2, context_length=8)
    ids = torch.randint(0, 19, (3, 5))
    logits = model(ids)
    assert logits.shape == (3, 5, 19)


def test_dense_lm_rejects_nonpositive_sizes():
    for bad in [
        dict(vocab_size=0, d_model=16, n_heads=2, hidden=64, n_layers=2, context_length=8),
        dict(vocab_size=19, d_model=0, n_heads=2, hidden=64, n_layers=2, context_length=8),
        dict(vocab_size=19, d_model=16, n_heads=0, hidden=64, n_layers=2, context_length=8),
        dict(vocab_size=19, d_model=16, n_heads=2, hidden=0, n_layers=2, context_length=8),
        dict(vocab_size=19, d_model=16, n_heads=2, hidden=64, n_layers=0, context_length=8),
        dict(vocab_size=19, d_model=16, n_heads=2, hidden=64, n_layers=2, context_length=0),
    ]:
        with pytest.raises(ValueError):
            DenseLM(**bad)


def test_dense_lm_loss_is_scalar_with_grad():
    model = DenseLM(vocab_size=19, d_model=16, n_heads=2,
                    hidden=64, n_layers=2, context_length=8)
    x = torch.randint(0, 19, (2, 8))
    y = torch.randint(0, 19, (2, 8))
    loss = model.loss(x, y)
    assert loss.ndim == 0
    assert loss.requires_grad


def test_dense_lm_initial_loss_near_log_vocab_size():
    """Untrained, output is near-uniform, so cross-entropy ≈ ln(V)."""
    torch.manual_seed(0)
    V = 19
    model = DenseLM(vocab_size=V, d_model=16, n_heads=2,
                    hidden=64, n_layers=2, context_length=8)
    x = torch.randint(0, V, (16, 8))      # larger batch -> tighter estimate
    y = torch.randint(0, V, (16, 8))
    loss = float(model.loss(x, y).detach())
    assert abs(loss - math.log(V)) < 0.5, \
        f"untrained loss {loss} should be near ln(V) = {math.log(V):.3f}"


def test_dense_lm_loss_rejects_mismatched_shapes():
    model = DenseLM(vocab_size=19, d_model=16, n_heads=2,
                    hidden=64, n_layers=2, context_length=8)
    x = torch.randint(0, 19, (2, 8))
    y = torch.randint(0, 19, (2, 4))
    with pytest.raises(ValueError):
        model.loss(x, y)


# ---------- Sampling ----------

@pytest.mark.parametrize("operation", ["sample", "estimate", "time"])
@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("fail", [True, False])
def test_eval_utilities_restore_all_modes(operation, training, fail):
    model = DenseLM(19, 16, 2, 64, 2, 8).train(training)
    model.blocks[0].train(not training)
    original = [m.training for m in model.modules()]
    calls = []

    def check_eval(module, args):
        calls.append(True)
        assert not any(m.training for m in module.modules())
        assert not torch.is_grad_enabled()
        if fail:
            raise RuntimeError("interrupted forward")

    model.register_forward_pre_hook(check_eval)

    def run():
        if operation == "sample":
            return model.sample(torch.tensor([[3]]), 1)
        measure = estimate_loss if operation == "estimate" else measure_tokens_per_sec
        return measure(model, torch.arange(10), batch_size=2, block_size=8, n_iters=2)

    if fail:
        with pytest.raises(RuntimeError, match="interrupted forward"):
            run()
    else:
        run()
    assert calls
    assert [m.training for m in model.modules()] == original
    assert torch.is_grad_enabled()


def test_sample_extends_prompt_by_exact_count():
    torch.manual_seed(0)
    model = DenseLM(vocab_size=19, d_model=16, n_heads=2,
                    hidden=64, n_layers=2, context_length=8)
    prompt = torch.randint(0, 19, (1, 3))
    out = model.sample(prompt, max_new_tokens=5,
                       generator=torch.Generator().manual_seed(0))
    assert out.shape == (1, 8)
    assert torch.equal(out[:, :3], prompt)


def test_sample_respects_context_window():
    """If the prompt is longer than context_length, sample must still produce
    max_new_tokens new tokens without raising; internally it crops to T_max."""
    torch.manual_seed(0)
    model = DenseLM(vocab_size=19, d_model=16, n_heads=2,
                    hidden=64, n_layers=2, context_length=8)
    long_prompt = torch.randint(0, 19, (1, 32))     # > context_length
    out = model.sample(long_prompt, max_new_tokens=4,
                       generator=torch.Generator().manual_seed(0))
    assert out.shape == (1, 36)


def test_sample_rejects_bad_prompt():
    model = DenseLM(vocab_size=19, d_model=16, n_heads=2,
                    hidden=64, n_layers=2, context_length=8)
    with pytest.raises(ValueError):
        model.sample(torch.tensor([1, 2, 3]), max_new_tokens=4)  # rank 1
    with pytest.raises(ValueError):
        model.sample(torch.randint(0, 19, (2, 3)), max_new_tokens=4)  # batch != 1
    with pytest.raises(ValueError):
        model.sample(torch.randint(0, 19, (1, 3)), max_new_tokens=0)


def test_sample_token_ids_are_in_vocabulary():
    torch.manual_seed(0)
    V = 19
    model = DenseLM(vocab_size=V, d_model=16, n_heads=2,
                    hidden=64, n_layers=2, context_length=8)
    prompt = torch.randint(0, V, (1, 3))
    out = model.sample(prompt, max_new_tokens=20,
                       generator=torch.Generator().manual_seed(0))
    assert int(out.min()) >= 0 and int(out.max()) < V


# ---------- train_step ----------

def test_train_step_returns_finite_loss():
    torch.manual_seed(0)
    model = DenseLM(vocab_size=19, d_model=16, n_heads=2,
                    hidden=64, n_layers=2, context_length=8)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x = torch.randint(0, 19, (2, 8))
    y = torch.randint(0, 19, (2, 8))
    loss = train_step(model, x, y, opt)
    assert math.isfinite(loss)


def test_train_step_overfits_single_batch():
    """The strongest convergence smoke test: a fresh model overfits one
    fixed batch within a few hundred steps."""
    torch.manual_seed(0)
    model = DenseLM(vocab_size=19, d_model=16, n_heads=2,
                    hidden=64, n_layers=2, context_length=8)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x = torch.randint(0, 19, (2, 8))
    y = torch.randint(0, 19, (2, 8))
    initial = float(model.loss(x, y).detach())
    for _ in range(300):
        train_step(model, x, y, opt, grad_clip=1.0)
    final = float(model.loss(x, y).detach())
    assert final < 0.5 * initial, \
        f"single-batch overfit failed: {initial:.4f} -> {final:.4f}"


def test_train_step_updates_parameters():
    """After one step, at least one parameter must have moved."""
    torch.manual_seed(0)
    model = DenseLM(vocab_size=19, d_model=16, n_heads=2,
                    hidden=64, n_layers=2, context_length=8)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    snapshot = [p.detach().clone() for p in model.parameters()]
    x = torch.randint(0, 19, (2, 8))
    y = torch.randint(0, 19, (2, 8))
    train_step(model, x, y, opt)
    moved = any(not torch.equal(s, p) for s, p in zip(snapshot, model.parameters()))
    assert moved


# ---------- estimate_loss ----------

def test_estimate_loss_runs_in_eval_mode_and_restores():
    torch.manual_seed(0)
    model = DenseLM(vocab_size=19, d_model=16, n_heads=2,
                    hidden=64, n_layers=2, context_length=8)
    split = make_split(REFERENCE_CORPUS)
    model.train()                       # set training mode
    loss = estimate_loss(model, split.train, batch_size=2, block_size=8,
                         n_iters=3, generator=torch.Generator().manual_seed(0))
    assert math.isfinite(loss)
    assert model.training, "estimate_loss must restore training mode if it was on"


def test_estimate_loss_is_deterministic_with_seed():
    torch.manual_seed(0)
    model = DenseLM(vocab_size=19, d_model=16, n_heads=2,
                    hidden=64, n_layers=2, context_length=8)
    split = make_split(REFERENCE_CORPUS)
    l1 = estimate_loss(model, split.train, batch_size=2, block_size=8,
                       n_iters=4, generator=torch.Generator().manual_seed(42))
    l2 = estimate_loss(model, split.train, batch_size=2, block_size=8,
                       n_iters=4, generator=torch.Generator().manual_seed(42))
    assert l1 == l2


def test_estimate_loss_rejects_nonpositive_iters():
    model = DenseLM(vocab_size=19, d_model=16, n_heads=2,
                    hidden=64, n_layers=2, context_length=8)
    split = make_split(REFERENCE_CORPUS)
    with pytest.raises(ValueError):
        estimate_loss(model, split.train, batch_size=2, block_size=8, n_iters=0)


# ---------- End-to-end smoke ----------

def test_smoke_train_drops_loss_on_reference_corpus():
    """Section 2.5's anchor diagnostic, condensed to 100 steps for the test."""
    torch.manual_seed(0)
    split = make_split(REFERENCE_CORPUS)
    V = split.tokenizer.vocab_size
    model = DenseLM(vocab_size=V, d_model=16, n_heads=2,
                    hidden=64, n_layers=2, context_length=8)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    gen = torch.Generator().manual_seed(1)
    initial = estimate_loss(model, split.train, batch_size=2, block_size=8,
                            n_iters=10, generator=torch.Generator().manual_seed(123))
    for _ in range(100):
        x, y = get_batch(split.train, batch_size=2, block_size=8, generator=gen)
        train_step(model, x, y, opt, grad_clip=1.0)
    final = estimate_loss(model, split.train, batch_size=2, block_size=8,
                          n_iters=10, generator=torch.Generator().manual_seed(123))
    assert final < initial - 0.5, f"loss did not drop: {initial:.4f} -> {final:.4f}"
