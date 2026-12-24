import math
import torch
from step_01_demand import example, from_logits, sci
from step_02_auxiliary import auxiliary, check_logits
from step_03_objective import coefficient, forward


def z_loss(logits):
    logits = check_logits(logits)
    h = torch.logsumexp(logits, dim=1)
    result = h.square().mean()
    if not result.isfinite():
        raise ValueError("Nonfinite z-loss")
    return result


def objective(model, rows, alpha, beta):
    result = forward(model, rows, alpha)
    z = z_loss(result["logits"])
    result["z_loss"] = z
    before = result["total_loss"]
    result["total_loss"] = before + coefficient(beta)*z
    return result


if __name__ == "__main__":
    x = example()
    for logits in (x, x - math.log(8), 20*x):
        ids, gates = from_logits(logits)
        print("First pair", ids[0].tolist(), sci(gates[0], 5))
        print("Auxiliary", sci(auxiliary(logits, ids), 5),
              "z-loss", sci(z_loss(logits), 5))

    shifted = x - math.log(8)
    torch.testing.assert_close(x.softmax(1), shifted.softmax(1))
    pair, w = from_logits(x)
    changed, new_w = from_logits(shifted)
    assert torch.equal(pair, changed)
    assert not torch.allclose(w, new_w)
    assert z_loss(shifted) < 1e-24

    x.requires_grad_()
    grad, = torch.autograd.grad(z_loss(x), x)
    expected = 2*math.log(8)*x.softmax(dim=1) / len(x)
    torch.testing.assert_close(grad, expected)
    print("First row gradient", sci(grad[0], 5))
