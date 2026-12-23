import math
import torch
from moefs_display import sci
from torch import nn
from step_02_embeddings import Embeddings


class CausalAttention(nn.Module):
    def __init__(self, width, heads, context):
        super().__init__()
        if heads < 1 or width % heads:
            raise ValueError("width must be divisible by heads")
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        mask = torch.ones(context, context, dtype=torch.bool).tril()
        self.register_buffer("allowed", mask, persistent=False)

    def forward(self, x, return_weights=False):
        b, t, d = x.shape
        if not 1 <= t <= self.allowed.size(0):
            raise ValueError("sequence outside context length")
        h = self.heads
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = [a.reshape(b, t, h, d // h).transpose(1, 2)
                   for a in (q, k, v)]
        scores = q @ k.transpose(-2, -1) / math.sqrt(d // h)
        scores = scores.masked_fill(~self.allowed[:t, :t], -torch.inf)
        weights = scores.softmax(dim=-1)
        joined = (weights @ v).transpose(1, 2).reshape(b, t, d)
        out = self.out(joined)
        return (out, weights) if return_weights else out


if __name__ == "__main__":
    torch.manual_seed(8)
    embed = Embeddings(5, 4, 8)
    x = embed(torch.tensor([[0, 1, 2, 3]]))
    attention = CausalAttention(8, 2, 4)
    out, w = attention(x, return_weights=True)
    changed = x.detach().clone()
    changed[:, 3] += 10
    print("Attention weights:", tuple(w.shape))
    print("Output:", tuple(out.shape))
    print("Max future weight:", sci(w.triu(1).abs().max(), 2))
    print("Row sums:", sci(w[0, 0].sum(-1), 4))
    torch.testing.assert_close(out[:, :3], attention(changed)[:, :3])
    print("Prefix unchanged after altering future input")
