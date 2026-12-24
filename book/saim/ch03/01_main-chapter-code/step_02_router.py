import torch
from torch import nn
from moefs_display import sci
from step_01_experts import inputs


class Router(nn.Module):
    def __init__(self, width, experts):
        super().__init__()
        self.proj = nn.Linear(width, experts, bias=False)

    def forward(self, z):
        if z.ndim != 3 or z.numel() == 0:
            raise ValueError("Expected nonempty (B,T,D)")
        b, t, d = z.shape
        if d != self.proj.in_features:
            raise ValueError("Wrong feature width")
        logits = self.proj(z.reshape(b*t, d))
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite router logits")
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        return logits, logits.sigmoid()

    @torch.no_grad()
    def set_example(self):
        w = self.proj.weight
        w.copy_(w.new_tensor([[2, -1], [-1, 2], [1, 1], [-2, -4]]))


def example_scores():
    router = Router(2, 4).double()
    router.set_example()
    return router(inputs())


if __name__ == "__main__":
    logits, scores = example_scores()
    assert scores.shape == logits.shape == (4, 4)
    print("Row  Affinities in expert order")
    for n, row in enumerate(scores):
        print(f" {n}   {sci(row)}")
    assert logits[3, 0] == -3 and logits[0, 3] == -2
    torch.testing.assert_close(scores, logits.sigmoid())
    torch.testing.assert_close(scores[0].sum(), scores.new_tensor(2.))

    for shift in (0, 1):
        pair = logits[0, [0, 2]] + shift
        a = pair.sigmoid()
        p = a[0] / a.sum()
        q = pair.softmax(dim=0)[0]
        print(f"Shift {shift}  sigmoid {sci(p, 5)}  softmax {sci(q, 5)}")
