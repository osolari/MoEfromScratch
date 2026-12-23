from copy import deepcopy
import torch
from torch import nn
from step_01_experts import ROOT, DenseLM, encode
from step_04_dispatch import NaiveMoELayer


class Branch(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, z):
        f, _ = self.layer(z)
        return f


def load_dense():
    model = DenseLM()
    path = ROOT / "reference" / "ch02" / "weights.pt"
    weights = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    return model.double().eval()


def convert(model):
    copy = deepcopy(model)
    block = copy.blocks[-1]
    cfg = copy.cfg
    layer = NaiveMoELayer(cfg.width, cfg.hidden)
    layer.to(block.ffn.down.weight)
    for expert in layer.experts:
        expert.load_state_dict(block.ffn.state_dict())
    block.ffn = Branch(layer)
    return copy.train(model.training)


if __name__ == "__main__":
    dense = load_dense()
    torch.manual_seed(31)
    sparse = convert(dense)
    ids = encode("ada ").unsqueeze(0)
    assert ids.tolist() == [[3, 6, 3, 0]]
    with torch.no_grad():
        before, after = dense(ids), sparse(ids)
        assert after.shape == before.shape == (1, 4, 29)
        error = (after - before).abs().max()
        print(f"Maximum logit error: {error.item():.2e}")
        torch.testing.assert_close(after, before, atol=1e-10,
                                   rtol=0)
        count = sum(p.numel() for p in sparse.parameters())
        assert count == 41728
        print("Converted parameters:", count)
