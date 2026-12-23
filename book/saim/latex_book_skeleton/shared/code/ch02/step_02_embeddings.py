import torch
from moefs_display import sci
from torch import nn
from step_01_data import ALPHABET, encode


class Embeddings(nn.Module):
    def __init__(self, vocab, context, width):
        super().__init__()
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(context, width)

    def forward(self, ids):
        t = ids.size(1)
        if not 1 <= t <= self.position.num_embeddings:
            raise ValueError("sequence outside context length")
        positions = torch.arange(t, device=ids.device)
        return self.token(ids) + self.position(positions)


if __name__ == "__main__":
    torch.manual_seed(7)
    ids = encode("ada ada.").reshape(1, 8)
    layer = Embeddings(len(ALPHABET), 8, 4)
    x = layer(ids)
    x.sum().backward()
    a = ids[0, 0]
    print("IDs:", ids[0].tolist())
    print("Embedding shape:", tuple(x.shape))
    print("Token a gradient:", sci(layer.token.weight.grad[a], 1))
    print("Position 0 gradient:", sci(layer.position.weight.grad[0], 1))
    print("Same token, different position:",
          not torch.equal(x[0, 0], x[0, 2]))
