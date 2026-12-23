import torch
from step_01_cost import convert, load_dense, sci


class RouterBiasState:
    def __init__(self, layer):
        buffers = dict(layer.named_buffers(recurse=False))
        if "bias" not in buffers or buffers["bias"] is None:
            raise ValueError("Missing bias buffer")
        if layer.bias.requires_grad:
            raise ValueError("Bias must be detached")
        self.layer = layer

    def snapshot(self):
        return self.layer.bias.detach().clone()


def build():
    model = convert(load_dense())
    layer = model.blocks[-1].ffn
    layer.c = 8
    layer.router.weight.requires_grad_()
    return model


def optimizer(layer):
    return torch.optim.SGD([layer.router.weight], lr=.1)


if __name__ == "__main__":
    model = build().train()
    layer = model.blocks[-1].ffn
    state = RouterBiasState(layer)
    opt = optimizer(layer)
    w = layer.router.weight
    old_w = w.detach().clone()
    old_b = state.snapshot()
    assert "bias" in layer.state_dict()
    assert all(p is not layer.bias for p in layer.parameters())

    opt.zero_grad(set_to_none=True)
    w.square().sum().backward()
    opt.step()
    assert not torch.equal(w, old_w)
    assert torch.equal(layer.bias, old_b)
    assert layer.bias.grad is None
    print("Weight change", sci((w-old_w).norm()))
    print("Bias", sci(state.snapshot(), 2))
