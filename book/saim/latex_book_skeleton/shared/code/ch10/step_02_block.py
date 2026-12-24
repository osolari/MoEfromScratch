import torch
from torch import nn
from step_01_config import CausalAttention, DenseFFN, Spec
from step_01_config import MiniDeepSeekMoELayer, replace
from step_01_config import MiniDeepSeekMoESmokeConfig
from step_01_config import auxiliary, demand, choose, dispatch


def spec(c):
    return Spec(c.width, c.experts, c.k, c.routed,
                c.shared, c.shared_width)


class DecoderBlock(nn.Module):
    def __init__(self, c, index):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.width)
        self.attn = CausalAttention(c.width, c.heads, c.context)
        self.norm2 = nn.LayerNorm(c.width)
        self.sparse = index >= c.prefix
        self.use_aux = c.balance in ("aux", "both")
        if self.sparse:
            self.ffn = MiniDeepSeekMoELayer(spec(c), c.capacity)
        else:
            self.ffn = DenseFFN(c.width, c.hidden)

    def forward(self, x, report=False):
        u = x + self.attn(self.norm1(x))
        z = self.norm2(u)
        if not self.sparse or not report:
            return u + self.ffn(z), None, None

        f = self.ffn
        logits = f.router(z.flatten(0, 1))
        ids, gates = choose(logits, f.bias, f.cfg.k)
        m = demand(ids, f.cfg.e)
        r, keep = dispatch(z, f.bank, ids, gates, f.c)
        y = u + (f.shared(z) + r)

        peak = m.max().item() / (ids.numel()/f.cfg.e)
        row = dict(counts=m, peak=peak,
                   dropped=(~keep).sum().item())
        a = auxiliary(logits, ids) if self.use_aux else None
        return y, row, a


if __name__ == "__main__":
    c = replace(MiniDeepSeekMoESmokeConfig(), capacity=4)
    x = torch.zeros(2, 8, c.width)
    for i in range(c.layers):
        block = DecoderBlock(c, i)
        print(i, type(block.ffn).__name__)
        x, row, _ = block(x, report=True)
        if row is not None:
            print("Requests", row["counts"].tolist())
            assert row["counts"].sum() == 2*8*c.k
