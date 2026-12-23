import torch
from moefs_display import sci
from step_01_experts import inputs
from step_04_dispatch import fixture


def audit(k=2, identical=False):
    layer = fixture(k)
    if identical:
        for expert in layer.experts[1:]:
            expert.load_state_dict(layer.experts[0].state_dict())
    z = inputs()[:1, :1]
    f, route = layer(z)
    loss = f[0, 0, 0]
    loss.backward()

    used = set(route.ids[0].tolist())
    for e, expert in enumerate(layer.experts):
        for p in expert.parameters():
            if e in used:
                assert p.grad is not None
                assert torch.isfinite(p.grad).all()
                assert p.grad.norm() > 0
            else:
                assert p.grad is None

    grad = layer.router.proj.weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert torch.count_nonzero(grad[:, 1]) == 0
    return grad[:, 0]


def router_step():
    layer = fixture()
    z = inputs()[:1, :1]
    w = layer.router.proj.weight
    before, old = layer(z)
    j = before[0, 0, 0]
    grad, = torch.autograd.grad(j, w)
    with torch.no_grad():
        w.sub_(grad)
        after, new = layer(z)
        assert torch.equal(old.ids, new.ids)
        assert new.gates[0, 0] > old.gates[0, 0]
        assert after[0, 0, 0] < j
    return new.gates[0], after[0, 0, 0]


if __name__ == "__main__":
    grad = audit()
    print("Logit derivatives:", sci(grad, 5))
    assert grad[0] < 0 < grad[2]
    assert grad[1] == grad[3] == 0
    for control in (audit(k=1), audit(identical=True)):
        assert control.abs().max() < 1e-12
    print("Top-1 and identical-expert controls passed")
    gates, value = router_step()
    print("New gates:", sci(gates, 5), "  J:", sci(value, 5))
