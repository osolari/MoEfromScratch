import argparse
from copy import deepcopy
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from step_01_paths import (ExpertMLP, Router, documents, example,
                           load_dense, make_bank, sci, windows)
from step_03_combine import admit, combine
from step_05_stable import from_logits


class TopKRouter(Router):
    def __init__(self, width, experts, k=2):
        if any(type(v) is not int or v < 1 for v in (width, experts)):
            raise ValueError("Invalid router dimensions")
        super().__init__(width, experts)
        if type(k) is not int or not 1 <= k <= experts:
            raise ValueError("Expected 1 <= k <= experts")
        self.k = k

    def forward(self, z):
        if z.ndim != 3 or z.size(-1) != self.proj.in_features:
            raise ValueError("Expected (B,T,D) with model width D")
        return from_logits(self.proj(z.flatten(0, 1)), self.k)


class Top2MoELayer(nn.Module):
    def __init__(self, width, hidden, experts=4):
        super().__init__()
        if type(hidden) is not int or hidden < 1:
            raise ValueError("Invalid hidden width")
        self.router = TopKRouter(width, experts)
        self.experts = nn.ModuleList(
            ExpertMLP(width, hidden) for _ in range(experts))

    def forward(self, z, c=None):
        ids, w = self.router(z)
        keep = admit(ids, len(self.experts), c)
        f = combine(z, self.experts, ids, w, keep)
        return f, ids, w, keep


def fixture():
    layer = Top2MoELayer(2, 2).double()
    layer.router.set_example()
    layer.experts = make_bank()
    return layer


class Branch(nn.Module):
    def __init__(self, layer, c):
        super().__init__()
        self.layer, self.c = layer, c

    def forward(self, z):
        parts = [self.layer(row, self.c)[0] for row in z.split(1)]
        return torch.cat(parts, dim=0)


def converted(dense, c=None):
    model = deepcopy(dense)
    block, cfg = model.blocks[-1], model.cfg
    layer = Top2MoELayer(cfg.width, cfg.hidden)
    layer.to(block.ffn.down.weight)
    for expert in layer.experts:
        expert.load_state_dict(block.ffn.state_dict())
    with torch.no_grad():
        p = layer.router.proj.weight
        p.zero_()
        p[0, 0], p[1, 0] = 1, -1
        p[2, 1], p[3, 1] = 1, -1
    block.ffn = Branch(layer, c)
    return model.train(dense.training)


@torch.no_grad()
def evaluate(dense, rows):
    x, target = rows[:, :-1], rows[:, 1:]
    ref = dense(x)
    cases = {}
    for c in (None, 8, 4):
        model = converted(dense, c)
        records = []

        def record(module, args, output):
            _, ids, w, keep = output
            records.append((ids, w, keep))

        layer = model.blocks[-1].ffn.layer
        hook = layer.register_forward_hook(record)
        try:
            out = model(x)
        finally:
            hook.remove()

        assert len(records) == len(rows)
        ids, w, keep = [torch.cat(col) for col in zip(*records)]
        if c is None:
            paths = ids
            torch.testing.assert_close(out, ref, rtol=0, atol=1e-10)
        assert torch.equal(ids, paths)
        assert len(keep) == target.numel()
        loss = F.cross_entropy(out.flatten(0, 1), target.flatten())
        key = "full" if c is None else str(c)
        cases[key] = dict(nll=loss.item(), targets=len(keep),
                          dropped=(~keep).sum().item(),
                          empty=(~keep.any(1)).sum().item(),
                          lost=w[~keep].sum().item() / len(keep))
        print(key, sci(loss, 6), "empty", cases[key]["empty"])
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=Path("decoder.json"))
    dest = parser.parse_args().output
    z, _ = example()
    f, ids, w, _ = fixture()(z)
    print("Row 0", ids[0].tolist(), sci(w[0], 5), sci(f[0, 0], 5))
    dense = load_dense()
    _, valid = documents(seed=17)
    rows = windows(valid, dense.cfg.context)
    assert rows.shape == (643, 17)
    results = evaluate(dense, rows)
    with dest.open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
