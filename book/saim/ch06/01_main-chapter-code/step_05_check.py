import torch
from torch.testing import assert_close
from step_01_requests import admit, example, make_bank, sci
from step_01_requests import token_loop
from step_04_combine import dispatch


def reference(z, bank, ids, w, c):
    parts, masks = [], []
    t = z.size(1)
    for b, window in enumerate(z.split(1)):
        rows = slice(b*t, (b+1)*t)
        keep = admit(ids[rows], len(bank), c)
        f = token_loop(window, bank, ids[rows], w[rows], keep)
        parts.append(f)
        masks.append(keep)
    return torch.cat(parts), torch.cat(masks)


def derivatives(out, inputs):
    v = torch.arange(1, out.numel()+1, device=out.device)
    v = v.to(out.dtype).reshape_as(out) / out.numel()
    grads = torch.autograd.grad(out, inputs, v, allow_unused=True)
    return [torch.zeros_like(x) if g is None else g
            for x, g in zip(inputs, grads, strict=True)]


def difference(actual, expected):
    assert_close(actual, expected, rtol=0, atol=1e-10)
    return (actual.detach()-expected.detach()).abs().max().item()


def check(z, bank, ids, w, c):
    x = z.detach().requires_grad_()
    gates = w.detach().requires_grad_()
    inputs = (x, gates, *bank.parameters())
    slow, mask = reference(x, bank, ids, gates, c)
    fast, keep = dispatch(x, bank, ids, gates, c)
    assert torch.equal(keep, mask)
    error = difference(fast, slow)

    a = derivatives(fast, inputs)
    b = derivatives(slow, inputs)
    errors = [difference(u, v) for u, v in zip(a, b, strict=True)]
    return error, errors[0], errors[1], max(errors[2:])


if __name__ == "__main__":
    z, ids, w = example()
    bank = make_bank()
    print("Maximum errors: output, input, gates, parameters")
    for c in (1, 2):
        errors = check(z, bank, ids, w, c)
        print("c", c, sci(errors, 2))
