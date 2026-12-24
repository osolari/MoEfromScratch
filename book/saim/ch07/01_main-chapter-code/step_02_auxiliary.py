import torch
from step_01_demand import demand, example, from_logits, sci


def check_logits(logits):
    if logits.ndim != 2 or not logits.numel():
        raise ValueError("Expected nonempty (N,E) logits")
    if (not logits.is_floating_point()
            or not logits.isfinite().all()):
        raise ValueError("Expected finite floating-point logits")
    if logits.dtype in (torch.float16, torch.bfloat16):
        return logits.float()
    return logits


def shares(logits, ids):
    logits = check_logits(logits)
    n, experts = logits.shape
    if ids.ndim != 2 or ids.size(0) != n:
        raise ValueError("Expected one ID row per token")
    counts = demand(ids, experts)
    f = counts.to(logits) / ids.numel()
    p = logits.softmax(dim=1)
    return f.detach(), p.mean(dim=0)


def auxiliary(logits, ids):
    f, mass = shares(logits, ids)
    result = logits.size(1) * f.dot(mass)
    if not result.isfinite():
        raise ValueError("Nonfinite auxiliary loss")
    return result


def fixed_gradient(logits, ids):
    f, _ = shares(logits, ids)
    logits = logits.to(f)
    n, experts = logits.shape
    p = logits.softmax(dim=1)
    center = (p * f).sum(dim=1, keepdim=True)
    return (experts/n) * p * (f - center)


if __name__ == "__main__":
    x = example().requires_grad_()
    for logits in (x, example(True), torch.zeros_like(x)):
        ids, w = from_logits(logits)
        f, mass = shares(logits, ids)
        print("Requests", sci(f, 3))
        print("Softmax", sci(mass, 3))
        print("Auxiliary", sci(auxiliary(logits, ids), 3))

    ids, _ = from_logits(x)
    grad, = torch.autograd.grad(auxiliary(x, ids), x)
    torch.testing.assert_close(grad, fixed_gradient(x, ids))
    row = x.new_tensor([1/16, 1/32, -3/64, -3/64])
    torch.testing.assert_close(grad, row.expand_as(x))
    print("First row gradient", sci(grad[0], 5))
