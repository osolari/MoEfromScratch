from dataclasses import dataclass
import torch
from torch import nn
from step_01_shared import ExpertMLP


@dataclass(frozen=True)
class Spec:
    d: int
    e: int
    k: int
    h: int
    m: int
    s: int

    def __post_init__(self):
        values = (self.d, self.e, self.k, self.h, self.m, self.s)
        if any(type(v) is not int or v < 1 for v in values):
            raise ValueError("Expected positive integer sizes")
        if self.k > self.e:
            raise ValueError("More choices than experts")


def budget(cfg):
    shared = 3 * cfg.d * cfg.m * cfg.s
    one = 3 * cfg.d * cfg.h
    stored = shared + cfg.e * one
    active = shared + cfg.k * one
    return stored, active, cfg.d * cfg.e


class ExpertBank(nn.ModuleList):
    def __init__(self, cfg):
        super().__init__(ExpertMLP(cfg.d, cfg.h)
                         for _ in range(cfg.e))


SMOKE = Spec(128, 4, 2, 128, 1, 256)
DEFAULT = Spec(512, 16, 2, 512, 2, 1024)
FINE = Spec(32, 4, 2, 16, 1, 32)


@torch.no_grad()
def copy_slice(target, source, start, scale=1.):
    if target.up.in_features != source.up.in_features:
        raise ValueError("Input widths disagree")
    stop = start + target.up.out_features
    cut = slice(start, stop)
    if start < 0 or stop > source.up.out_features:
        raise ValueError("Slice outside source")
    target.gate.weight.copy_(source.gate.weight[cut])
    target.up.weight.copy_(source.up.weight[cut])
    target.down.weight.copy_(scale * source.down.weight[:, cut])


if __name__ == "__main__":
    for k in (1, 2, 4):
        cfg = Spec(32, 2*k, k, 32//k, 1, 32)
        bank = ExpertBank(cfg)
        size = sum(p.numel() for p in bank.parameters())
        assert size == 3 * cfg.d * cfg.e * cfg.h
        print("K", k, "stored, active, router", budget(cfg))
