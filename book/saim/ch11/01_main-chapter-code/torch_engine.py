"""Run the seven Chapter 11 variants with the Chapter 10 PyTorch decoder."""
from dataclasses import dataclass
import sys

import torch
from torch import nn

from engine import BASE, Rates, initial
from step_01_plan import C, D, E, H, T, LR

sys.path[:0] = [str(BASE), str(BASE.parents[1] / "ch06/01_main-chapter-code")]
try:
    from step_01_config import MiniDeepSeekMoEConfig, choose
    from step_03_decoder import MiniDeepSeekMoE
    from step_04_train import train_step
    from step_03_pack import plan
finally:
    del sys.path[:2]


class NoSharedPath(nn.Module):
    """Keep the residual sum well defined when M = 0, with no parameters."""
    def forward(self, z):
        return torch.zeros_like(z)


def build(arm, seed, rates=Rates()):
    active = rates.effective(arm)
    # Chapter 10 validates positive sizes even for paths that will be absent.
    cfg = MiniDeepSeekMoEConfig(
        context=T, width=D, heads=2, hidden=H, layers=2,
        prefix=1 if arm.k else 2, experts=E, k=arm.k or 1,
        routed=arm.r or 1, shared=1, shared_width=arm.s or 1,
        capacity=C, balance=arm.mode, alpha=active.alpha, gamma=active.gamma)
    model = MiniDeepSeekMoE(cfg).double()
    if arm.k and not arm.s:
        model.blocks[1].ffn.shared = NoSharedPath()

    # Only LayerNorm vectors use an extra leading row in the scalar format.
    w, b = initial(arm, seed)
    params = dict(model.named_parameters())
    state = {name: torch.tensor(rows[0] if params[name].ndim == 1 else rows,
                                dtype=torch.double)
             for name, rows in w.items()}
    for i, values in b.items():
        state[f"blocks.{i}.ffn.bias"] = torch.tensor(values, dtype=torch.double)
    model.load_state_dict(state, strict=True)
    return model


@dataclass
class Result:
    lm: float
    penalty: float
    total: float
    metrics: dict
    b: dict
    output: dict


@torch.no_grad()
def trace(logits, layer, batch, summary):
    # Reconstruct the masks from the very logits used by the decoder.
    ids, gates = choose(logits, layer.bias, layer.cfg.k)
    keep = plan(ids, batch, E, layer.c).keep
    counts = ids.flatten().bincount(minlength=E)
    if (not torch.equal(counts, summary["counts"]) or
            (~keep).sum().item() != summary["dropped"]):
        raise RuntimeError("Trace and decoder disagree")
    rows = ids.tolist()
    return dict(
        ids=rows, counts=counts.tolist(),
        gates=[dict(zip(row, w, strict=True))
               for row, w in zip(rows, gates.tolist(), strict=True)],
        served=[[e for e, ok in zip(row, mask, strict=True) if ok]
                for row, mask in zip(rows, keep.tolist(), strict=True)])


class Torch:
    def __init__(self, arm, seed, rates=Rates()):
        torch.set_num_threads(1)
        self.a = arm
        self.model = build(arm, seed, rates)
        self.opt = torch.optim.SGD(self.model.parameters(), lr=LR)
        self.pending = None

    @property
    def b(self):
        return {1: self.model.blocks[1].ffn.bias.tolist()} if self.a.k else {}

    def forward(self, x, y, train=False, cap=C):
        self.pending = None
        ids = torch.tensor([list(row) for row in x], dtype=torch.long)
        targets = torch.tensor([list(row) for row in y], dtype=torch.long)
        self.model.train(train)
        metrics = {}
        with torch.set_grad_enabled(train):
            if self.a.k:
                layer = self.model.blocks[1].ffn
                captured = []

                def capture(module, inputs, output):
                    captured.append(output.detach())

                old = layer.c
                try:
                    layer.c = cap
                    with layer.router.register_forward_hook(capture):
                        out = self.model(ids, targets)
                    metrics[1] = trace(captured[0], layer, len(x),
                                       out["router_metrics"][1])
                finally:
                    layer.c = old
            else:
                out = self.model(ids, targets)
        aux = out["aux_loss"].item() if "aux_loss" in out else 0.
        result = Result(out["lm_loss"].item(), aux, out["total_loss"].item(),
                        metrics, self.b, out)
        if train:
            self.pending = result
        return result

    def update(self, p):
        if p is None or p is not self.pending:
            raise RuntimeError("Expected the latest unused training result")
        self.pending = None
        train_step(self.model, self.opt, p.output)

    def state(self):
        w = {key: v.detach().view(-1, v.shape[-1]).tolist()
             for key, v in self.model.named_parameters()}
        return w, self.b
