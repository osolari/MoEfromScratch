"""Replace the second FFN of the saved two-block decoder without training."""
import pytest
import torch
from torch.nn import functional as F

from step_06_decoder import convert, load_dense


@pytest.fixture
def models():
    dense = load_dense()
    torch.manual_seed(31)
    sparse = convert(dense)
    return dense, sparse


def test_conversion_copies_weights_and_preserves_the_original(models):
    dense, sparse = models
    assert not dense.training and not any(m.training for m in sparse.modules())
    assert sum(p.numel() for p in dense.parameters()) == 23168
    assert sum(p.numel() for p in sparse.parameters()) == 41728
    layer = sparse.blocks[1].ffn.layer
    assert len(layer.experts) == 4 and layer.k == 2
    assert layer.router.proj.weight.shape == (4, 32)
    assert all(p.dtype == torch.float64 for p in sparse.parameters())

    for name, original in dense.blocks[1].ffn.named_parameters():
        copies = [e.get_parameter(name) for e in layer.experts]
        for weight in copies:
            torch.testing.assert_close(weight, original, rtol=0, atol=0)
        assert len({p.data_ptr() for p in [original, *copies]}) == 5


@pytest.mark.parametrize("batch,length", [(1, 1), (1, 4), (2, 7), (3, 16)])
@torch.no_grad()
def test_coincident_experts_preserve_dense_logits(models, batch, length):
    dense, sparse = models
    if (batch, length) == (1, 4):
        ids = torch.tensor([[3, 6, 3, 0]])
    else:
        ids = torch.arange(batch * length).reshape(batch, length) % dense.cfg.vocab
    logits = sparse(ids)
    assert logits.shape == (batch, length, 29)
    torch.testing.assert_close(logits, dense(ids), atol=1e-10, rtol=0)


@torch.no_grad()
def test_residual_is_added_once_at_the_block_boundary(models):
    dense, sparse = models
    ids = torch.tensor([[3, 6, 3, 0]])
    x = dense.blocks[0](dense.embed(ids))
    block = dense.blocks[1]
    u = x + block.attn(block.norm1(x))
    z = block.norm2(u)
    target = u + block.ffn(z)
    converted = sparse.blocks[1]
    torch.testing.assert_close(converted(x), target, atol=1e-10, rtol=0)

    # Deliberately let the FFN wrapper add its own input as a second skip.
    hook = converted.ffn.register_forward_hook(lambda m, args, out: out + args[0])
    try:
        wrong = converted(x)
    finally:
        hook.remove()
    assert not torch.allclose(wrong, target)
    torch.testing.assert_close(wrong - target, z, atol=1e-10, rtol=0)


def test_clone_gradients_reconstruct_the_dense_gradient(models):
    dense, sparse = models
    tokens = torch.tensor([[3, 6, 3, 0, 5], [6, 3, 15, 0, 11]])
    layer = sparse.blocks[1].ffn.layer
    routes = []
    hook = layer.register_forward_hook(
        lambda m, args, out: routes.append(out[1].ids.detach()))
    try:
        for model in (dense, sparse):
            logits = model(tokens[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].reshape(-1))
            loss.backward()
    finally:
        hook.remove()

    # At initialization the cloned outputs coincide. The gates divide each
    # token's contribution among its selected experts and sum to one.
    assert len(routes) == 1 and routes[0].shape == (8, 2)
    used = set(routes[0].flatten().tolist())
    for name, source in dense.blocks[1].ffn.named_parameters():
        combined = torch.zeros_like(source)
        for e, expert in enumerate(layer.experts):
            grad = expert.get_parameter(name).grad
            if e in used:
                assert grad is not None and torch.isfinite(grad).all()
                assert grad.count_nonzero().item() > 0
                combined += grad
            else:
                assert grad is None
        torch.testing.assert_close(combined, source.grad, atol=1e-10, rtol=1e-9)
    router_grad = layer.router.proj.weight.grad
    assert router_grad is not None and router_grad.abs().max().item() < 1e-10
