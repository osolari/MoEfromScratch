from typing import NamedTuple
import torch
from torch import nn
from step_01_shared import SharedExpertMLP, dispatch, sci
from step_02_bank import DEFAULT, SMOKE, ExpertBank, budget


def choose(logits, bias, k):
    if logits.ndim != 2 or not logits.numel():
        raise ValueError("Expected nonempty (N,E) logits")
    _, e = logits.shape
    if bias.shape != (e,) or type(k) is not int or not 1 <= k <= e:
        raise ValueError("Check bias shape and selection count")
    for v in (logits, bias):
        if not v.is_floating_point() or not v.isfinite().all():
            raise ValueError("Expected finite floats")

    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    score = logits.sigmoid()
    rank = score + bias
    ids = rank.argsort(dim=1, descending=True, stable=True)[:, :k]
    selected = score.gather(1, ids)
    total = selected.sum(1, keepdim=True)
    if not (torch.isfinite(total) & (total > 0)).all():
        raise ValueError("Invalid selected sum")
    limit = torch.finfo(score.dtype).tiny ** 0.5
    small = (selected < limit).any(dim=1)
    if not small.any():
        return ids, selected / total

    chosen = logits[small].gather(1, ids[small])
    logs = torch.nn.functional.logsigmoid(chosen)
    gates = selected / total.masked_fill(small[:, None], 1)
    gates[small] = logs.softmax(dim=1)
    return ids, gates


class Parts(NamedTuple):
    shared: torch.Tensor
    routed: torch.Tensor
    ids: torch.Tensor
    gates: torch.Tensor
    keep: torch.Tensor


class MiniDeepSeekMoELayer(nn.Module):
    def __init__(self, cfg, c=None):
        super().__init__()
        self.cfg, self.c = cfg, c
        self.shared = SharedExpertMLP(cfg.d, cfg.s, cfg.m)
        self.bank = ExpertBank(cfg)
        self.router = nn.Linear(cfg.d, cfg.e, bias=False)
        self.register_buffer("bias", torch.zeros(cfg.e))

    def parts(self, z):
        if z.ndim != 3 or z.size(-1) != self.cfg.d:
            raise ValueError("Expected (B,T,D) states")
        logits = self.router(z.flatten(0, 1))
        ids, gates = choose(logits, self.bias, self.cfg.k)
        c = z.size(1) if self.c is None else self.c
        routed, keep = dispatch(z, self.bank, ids, gates, c)
        return Parts(self.shared(z), routed, ids, gates, keep)

    def forward(self, z):
        p = self.parts(z)
        return p.shared + p.routed


if __name__ == "__main__":
    for cfg in (SMOKE, DEFAULT):
        layer = MiniDeepSeekMoELayer(cfg)
        z = torch.ones(2, 3, cfg.d)
        f = layer(z)
        assert f.shape == z.shape
        stored, active, router = budget(cfg)
        size = sum(p.numel() for p in layer.parameters())
        assert size == stored + router
        print(tuple(f.shape), "parameters", size)

    s = torch.tensor([[.6, .3, .2, .1]], dtype=torch.float64)
    b = s.new_tensor([0, 0, .2, 0])
    for adjustment in (b*0, b):
        ids, w = choose(s.logit(), adjustment, 2)
        print("IDs", ids.tolist(), "gates", sci(w, 5))
