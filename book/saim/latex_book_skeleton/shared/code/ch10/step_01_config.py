from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / ch / "01_main-chapter-code")
                for ch in ("ch02", "ch08", "ch09")]
try:
    from step_01_data import encode, decode, ALPHABET
    from step_04_model import DenseFFN, Embeddings
    from step_03_attention import CausalAttention
    from step_02_bank import Spec, budget
    from step_03_layer import MiniDeepSeekMoELayer
    from step_01_cost import auxiliary, demand, sci
    from step_01_cost import choose, dispatch, update
    from step_04_feedback import RouterBiasState
    from step_04_feedback import update_router_bias
finally:
    del sys.path[:3]


@dataclass(frozen=True)
class MiniDeepSeekMoEConfig:
    vocab: int = len(ALPHABET)
    context: int = 64
    width: int = 128
    heads: int = 4
    hidden: int = 512
    layers: int = 2
    prefix: int = 1
    experts: int = 4
    k: int = 2
    routed: int = 128
    shared: int = 1
    shared_width: int = 256
    capacity: int = 32
    balance: str = "bias"
    alpha: float = .1
    gamma: float = .01

    def __post_init__(self):
        for key, v in vars(self).items():
            if key in ("alpha", "gamma"):
                if (type(v) not in (int, float) or
                        not isfinite(v) or v < 0):
                    raise ValueError(key)
            elif key != "balance":
                minimum = 0 if key == "prefix" else 1
                if type(v) is not int or v < minimum:
                    raise ValueError(key)
        if self.width % self.heads or self.prefix > self.layers:
            raise ValueError("Check heads and dense prefix")
        if self.k > self.experts:
            raise ValueError("Too many routed choices")
        if self.balance not in ("none", "aux", "bias", "both"):
            raise ValueError("Unknown balancing method")
        if self.prefix == self.layers and self.balance != "none":
            raise ValueError("No routers to balance")


def DenseBaselineConfig():
    return MiniDeepSeekMoEConfig(prefix=2, balance="none")


def MiniDeepSeekMoESmokeConfig():
    return MiniDeepSeekMoEConfig()


def MiniDeepSeekMoE16x2Config():
    return MiniDeepSeekMoEConfig(
        layers=6, context=256, width=512, heads=8,
        hidden=3072, experts=16, routed=512,
        shared=2, shared_width=1024)


if __name__ == "__main__":
    for make in (DenseBaselineConfig, MiniDeepSeekMoESmokeConfig,
                 MiniDeepSeekMoE16x2Config):
        c = make()
        assert c.hidden == c.shared*c.shared_width+c.k*c.routed
        print(make.__name__, c.layers, c.prefix, c.width,
              c.context, c.balance)
