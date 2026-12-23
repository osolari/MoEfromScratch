"""Cross-check the Chapter 10 decoder against scalar differentiation."""
import pytest
import torch

from engine import Scalar
from step_01_plan import ARMS, C, SEEDS
from step_02_data import batches, shift, split
from torch_engine import Torch


def close(actual, expected):
    a = torch.as_tensor(actual, dtype=torch.double)
    b = torch.as_tensor(expected, dtype=torch.double)
    torch.testing.assert_close(a, b, atol=2e-12, rtol=2e-11)


def compare_passes(p, q):
    close([q.lm, q.penalty, q.total], [p.lm, p.penalty, p.total])
    close(q.output["logits"].detach().flatten(0, 1), p.logits)
    assert q.b == p.b
    assert q.metrics.keys() == p.metrics.keys()
    for i, ref in p.metrics.items():
        obs = q.metrics[i]
        for key in ("counts", "ids", "served"):
            assert obs[key] == ref[key]
        for row, a, b in zip(ref["ids"], obs["gates"], ref["gates"], strict=True):
            close([a[e] for e in row], [b[e] for e in row])


@pytest.mark.parametrize("arm", ARMS, ids=lambda arm: arm.name)
def test_full_gradient_and_two_steps(arm):
    a, b = Scalar(arm, SEEDS[0]), Torch(arm, SEEDS[0])
    assert a.state() == b.state()
    train, _ = split()
    stream = batches(train, 0)
    for _ in range(2):
        x, y = shift(next(stream))
        p = a.forward(x, y, train=True)
        q = b.forward(x, y, train=True)
        compare_passes(p, q)
        a.update(p)
        b.update(q)
        # Chapter 10 leaves gradients available after SGD. Empty experts
        # contribute zero even if the scalar engine never visits them.
        for key, param in b.model.named_parameters():
            assert param.grad is not None
            if key in p.grad:
                close(param.grad.view(-1, param.shape[-1]), p.grad[key])
            else:
                assert ".bank." in key and not param.grad.any()
        if arm.k == 1:
            router = b.model.blocks[1].ffn.router.weight
            assert router.grad.abs().max().item() < 2e-14
        weights, bias = b.state()
        assert bias == a.b and weights.keys() == a.w.keys()
        for key in weights:
            close(weights[key], a.w[key])


@pytest.mark.parametrize("cap", [3, 6, 9, 12])
def test_validation_keeps_trained_bias_and_default_capacity(cap):
    arm = ARMS[-1]
    a, b = Scalar(arm, SEEDS[1]), Torch(arm, SEEDS[1])
    train, valid = split()
    x, y = shift(next(batches(train, 0)))
    for model in (a, b):
        model.update(model.forward(x, y, train=True))
    before = b.state()
    assert any(b.b[1])
    p = a.forward(*shift(valid), cap=cap)
    q = b.forward(*shift(valid), cap=cap)
    compare_passes(p, q)
    assert not q.output["total_loss"].requires_grad
    with pytest.raises(RuntimeError):
        b.update(q)
    assert b.model.blocks[1].ffn.c == C
    assert b.state() == before
