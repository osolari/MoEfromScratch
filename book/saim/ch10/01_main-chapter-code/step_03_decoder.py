from math import sqrt
from random import Random
import torch
from torch import nn
from torch.nn.functional import cross_entropy
from step_01_config import Embeddings, encode, sci
from step_01_config import MiniDeepSeekMoESmokeConfig
from step_02_block import DecoderBlock


class MiniDeepSeekMoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = c = cfg
        self.embed = Embeddings(c.vocab, c.context, c.width)
        self.blocks = nn.ModuleList(
            DecoderBlock(c, i) for i in range(c.layers))
        self.norm = nn.LayerNorm(c.width)
        self.head = nn.Linear(c.width, c.vocab, bias=False)

    def forward(self, ids, targets=None):
        if ids.ndim != 2 or not ids.numel():
            raise ValueError("Expected a nonempty ID matrix")
        x = self.embed(ids)
        metrics, terms = {}, []
        for i, block in enumerate(self.blocks):
            x, row, a = block(x, report=targets is not None)
            if row is not None:
                metrics[i] = row
            if a is not None:
                terms.append(a)

        logits = self.head(self.norm(x))
        if targets is None:
            return logits
        if targets.shape != ids.shape or (targets < 0).any():
            raise ValueError("Need one target per position")
        lm = cross_entropy(logits.flatten(0, 1),
                           targets.reshape(-1))
        out = dict(logits=logits, lm_loss=lm, total_loss=lm,
                   router_metrics=metrics)
        if terms:
            aux = torch.stack(terms).mean()
            out.update(aux_loss=aux,
                       total_loss=lm + self.cfg.alpha*aux)
        return out


@torch.no_grad()
def initialize(cfg):
    model = MiniDeepSeekMoE(cfg).double()
    rng = Random(17)
    for name, p in sorted(model.named_parameters()):
        if p.ndim == 2:
            scale = sqrt(p.size(1))
            values = [(2*rng.random()-1)/scale
                      for _ in range(p.numel())]
            p.copy_(p.new_tensor(values).view_as(p))
    return model


def example():
    texts = ("ada sees ", "ben sees ")
    rows = torch.stack([encode(s) for s in texts])
    return rows[:, :-1], rows[:, 1:]


if __name__ == "__main__":
    model = initialize(MiniDeepSeekMoESmokeConfig())
    x, y = example()
    out = model(x, y)
    torch.testing.assert_close(model(x), out["logits"])
    print("Logits", tuple(out["logits"].shape))
    print("Blocks", list(out["router_metrics"]))
    print("LM", sci(out["lm_loss"], 6))
