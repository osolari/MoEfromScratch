import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F
from step_01_top1 import ROOT, DenseLM
from step_04_capacity import Top1MoELayer
from step_05_loads import counts

sys.path.insert(0, str(ROOT / "ch02" / "01_main-chapter-code"))
try:
    from step_01_data import documents, windows
finally:
    sys.path.pop(0)


def load_dense():
    model = DenseLM()
    path = ROOT / "reference" / "ch02" / "weights.pt"
    model.load_state_dict(torch.load(path, map_location="cpu",
                                     weights_only=True))
    return model.double().eval()


class WindowBranch(nn.Module):
    def __init__(self, layer, c, unit):
        super().__init__()
        self.layer, self.c, self.unit = layer, c, unit

    def forward(self, z):
        outputs = []
        for window in z.split(1, dim=0):
            f, _, _ = self.layer(window, self.c, self.unit)
            outputs.append(f)
        return torch.cat(outputs, dim=0)


def converted(dense, c=None, unit=False):
    model = deepcopy(dense)
    block = model.blocks[-1]
    cfg = model.cfg
    layer = Top1MoELayer(cfg.width, cfg.hidden)
    layer.to(block.ffn.down.weight)
    for expert in layer.experts:
        expert.load_state_dict(block.ffn.state_dict())
    with torch.no_grad():
        w = layer.router.proj.weight
        w.zero_()
        w[0, 0], w[1, 0] = 1, -1
        w[2, 1], w[3, 1] = 1, -1
    block.ffn = WindowBranch(layer, c, unit)
    return model.train(dense.training)


@torch.no_grad()
def evaluate(model, rows, requests=None):
    if rows.ndim != 2 or len(rows) == 0 or rows.size(1) < 2:
        raise ValueError("Need input and target positions")
    branch = model.blocks[-1].ffn
    loads = []

    def record(module, args, output):
        _, route, keep = output
        if requests is not None:
            requests.append(route.ids.tolist())
        loads.append(torch.stack(counts(route.ids, keep, 4)))

    handle = None
    if isinstance(branch, WindowBranch):
        handle = branch.layer.register_forward_hook(record)
    total, targets = 0.0, 0
    try:
        for batch in rows.split(64):
            logits = model(batch[:, :-1])
            y = batch[:, 1:].reshape(-1)
            loss = F.cross_entropy(logits.flatten(0, 1), y,
                                   reduction="sum")
            total += loss.item()
            targets += y.numel()
    finally:
        if handle is not None:
            handle.remove()

    result = dict(nll=total / targets, targets=targets,
                  attempted=None, accepted=None, dropped=None)
    if handle is not None:
        assert len(loads) == len(rows)
        a, b, d = torch.stack(loads).sum(0)
        assert a.sum().item() == targets
        result.update(attempted=a.tolist(), accepted=b.tolist(),
                      dropped=d.sum().item())
    return result


def compare():
    dense = load_dense()
    _, valid = documents(seed=17)
    rows = windows(valid, dense.cfg.context)
    assert rows.shape == (643, 17)
    models = {"dense": dense, "unit": converted(dense, unit=True),
              "retained": converted(dense),
              "capped": converted(dense, 4)}
    report = {}
    traces = {key: [] for key in models}
    for name, model in models.items():
        r = evaluate(model, rows, traces[name])
        report[name] = r
        print(name, f"NLL {r['nll']:.6e}", "drops", r["dropped"])
        if r["attempted"] is not None:
            print("Requests", r["attempted"], "kept", r["accepted"])
    assert abs(report["dense"]["nll"] - report["unit"]["nll"]) < 1e-10
    assert all(r["targets"] == 10288 for r in report.values())
    assert traces["unit"] == traces["retained"] == traces["capped"]
    assert len(traces["unit"]) == len(rows)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=Path("validation.json"))
    path = parser.parse_args().output
    result = compare()
    with path.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
