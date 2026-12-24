"""Independent worked checks for Chapter 2 exercises, in reading order."""
if __name__ == "__main__" and not __debug__:
    raise SystemExit("Run without -O so the arithmetic checks are active.")

import math
import torch
from torch.nn import functional as F
from step_01_data import ALPHABET, batch, decode, documents, encode, windows
from step_02_embeddings import Embeddings
from step_03_attention import CausalAttention
from step_04_model import Block, Config, DenseFFN, DenseLM
from step_05_train import evaluate, generate, loss_fn
from step_06_diagnostics import count_parameters, matmul_macs_per_token


def shifted_window():
    r = windows(["ada sees"], 3)[0]
    assert decode(r[:-1]) == "ada" and decode(r[1:]) == "da "


def boundary():
    r = windows(["abc", "def"], 2)
    assert [decode(x) for x in r] == ["abc", "def"]


def repeated_embedding():
    layer = Embeddings(4, 3, 2)
    layer(torch.tensor([[1, 2, 1]])).sum().backward()
    torch.testing.assert_close(layer.token.weight.grad[1], torch.full((2,), 2.))
    torch.testing.assert_close(layer.position.weight.grad, torch.ones(3, 2))


def position_difference():
    layer = Embeddings(3, 2, 4)
    x = layer(torch.tensor([[1, 1]]))
    torch.testing.assert_close(x[0, 1] - x[0, 0],
                               layer.position.weight[1] - layer.position.weight[0])


def hand_attention():
    s = torch.tensor([0., math.log(3.)], dtype=torch.float64)
    v = torch.tensor([2., 6.], dtype=s.dtype)
    torch.testing.assert_close(s.softmax(0) @ v, s.new_tensor(5.))


def mask_axis():
    a = CausalAttention(8, 2, 4)
    _, w = a(torch.randn(1, 4, 8), True)
    assert w.triu(1).count_nonzero() == 0
    torch.testing.assert_close(w.sum(-1), torch.ones(1, 2, 4))
    assert not torch.allclose(w.sum(-2), torch.ones(1, 2, 4))


def future_gradient():
    x = torch.randn(1, 4, 8, requires_grad=True)
    a = CausalAttention(8, 2, 4)
    grad = torch.autograd.grad(a(x)[:, 1].sum(), x)[0]
    assert grad[:, 2:].count_nonzero() == 0


def gated_count():
    ffn = DenseFFN(8, 16)
    assert count_parameters(ffn) == 384
    assert ffn(torch.randn(2, 3, 8)).shape == (2, 3, 8)


def residual_identity():
    block = Block(Config())
    with torch.no_grad():
        block.attn.out.weight.zero_()
        block.ffn.down.weight.zero_()
    x = torch.randn(1, 3, 32)
    torch.testing.assert_close(block(x), x)


def uniform_loss():
    logits = torch.zeros(2, 3, 29)
    y = torch.zeros(2, 3, dtype=torch.long)
    torch.testing.assert_close(loss_fn(logits, y), torch.tensor(math.log(29)))


def manual_loss():
    z = torch.tensor([[[0., math.log(3.)]]])
    y = torch.tensor([[1]])
    torch.testing.assert_close(loss_fn(z, y), torch.tensor(-math.log(.75)))


def eval_weighting():
    model = DenseLM(Config(context=2, vocab=4, width=4, heads=1,
                           hidden=8, layers=1))
    r = torch.randint(4, (65, 3))
    a = evaluate(model, r)
    b = loss_fn(model(r[:, :-1]), r[:, 1:]).item()
    assert abs(a - b) < 1e-6


def context_crop():
    model = DenseLM(Config(context=2))
    model.train()
    out = generate(model, "ada ", 5, torch.Generator().manual_seed(1))
    assert out.startswith("ada ") and len(out) == 9 and model.training


def model_count():
    c = Config()
    p = (2*c.vocab*c.width + c.context*c.width + 2*c.width
         + c.layers*(4*c.width**2 + 3*c.width*c.hidden + 4*c.width))
    assert p == count_parameters(DenseLM(c)) == 23168


def cost_context():
    c = Config()
    assert matmul_macs_per_token(c, 16) == 23456
    assert matmul_macs_per_token(c, 8) == 22432


CHECKS = [shifted_window, boundary, repeated_embedding, position_difference,
          hand_attention, mask_axis, future_gradient, gated_count,
          residual_identity, uniform_loss, manual_loss, eval_weighting,
          context_crop, model_count, cost_context]

if __name__ == "__main__":
    torch.manual_seed(31)
    torch.set_num_threads(1)
    for i, check in enumerate(CHECKS, 1):
        check()
        print(f"2.{i}: {check.__name__} PASS")
