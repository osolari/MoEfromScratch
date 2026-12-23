from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from step_01_data import ALPHABET
from step_02_embeddings import Embeddings
from step_03_attention import CausalAttention


@dataclass(frozen=True)
class Config:
    vocab: int = len(ALPHABET)
    context: int = 16
    width: int = 32
    heads: int = 4
    hidden: int = 64
    layers: int = 2


class DenseFFN(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.width)
        self.attn = CausalAttention(cfg.width, cfg.heads, cfg.context)
        self.norm2 = nn.LayerNorm(cfg.width)
        self.ffn = DenseFFN(cfg.width, cfg.hidden)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class DenseLM(nn.Module):
    def __init__(self, cfg=Config()):
        super().__init__()
        self.cfg = cfg
        self.embed = Embeddings(cfg.vocab, cfg.context, cfg.width)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.layers)])
        self.norm = nn.LayerNorm(cfg.width)
        self.head = nn.Linear(cfg.width, cfg.vocab, bias=False)

    def forward(self, ids):
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


if __name__ == "__main__":
    torch.manual_seed(9)
    model = DenseLM()
    ids = torch.zeros(2, 8, dtype=torch.long)
    logits = model(ids)
    print("Logits:", tuple(logits.shape))
    print("FFN projection weights:",
          sum(p.numel() for p in model.blocks[0].ffn.parameters()))
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    logits.square().mean().backward()
    assert all(p.grad is not None for p in model.parameters())
    print("Every parameter tensor receives a gradient")
