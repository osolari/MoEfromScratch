"""Section 1.1: implement and inspect a dense FFN."""
import torch
from moefs_display import show_row
from torch import nn


def width8_inputs():
    generator = torch.Generator().manual_seed(2026)
    return torch.randn(1, 4, 8, generator=generator)


def make_ffn(d_model, hidden_dim):
    return nn.Sequential(
        nn.Linear(d_model, hidden_dim, bias=False),
        nn.ReLU(),
        nn.Linear(hidden_dim, d_model, bias=False),
    )


def dense_ffn_cost(d_model, hidden_dim, n_tokens):
    if min(d_model, hidden_dim, n_tokens) <= 0:
        raise ValueError("Dimensions must be positive.")
    p = 2 * d_model * hidden_dim
    return dict(params=p, macs_per_token=p,
                macs_batch=n_tokens * p)


def main():
    x = width8_inputs()
    torch.manual_seed(2026)
    ffn = make_ffn(8, 32)
    flat = x.reshape(-1, 8)
    z = ffn[0](flat)
    a = ffn[1](z)
    f = ffn[2](a).reshape_as(x)
    torch.testing.assert_close(f, ffn(x))

    show_row("Input row 0", x[0, 0])
    print("Z, A, F:", z.shape, a.shape, f.shape)
    show_row("Output row 0", f[0, 0])
    p = sum(w.numel() for w in ffn.parameters())
    counts = dense_ffn_cost(8, 32, flat.shape[0])
    assert p == counts["params"] == 512
    assert counts["macs_batch"] == 2048
    print(counts)
    perturbed = x.clone()
    perturbed[0, 0, 0] += 1
    delta = ffn(perturbed) - f
    torch.testing.assert_close(delta[:, 1:],
                               torch.zeros_like(delta[:, 1:]))
    error = delta[:, 1:].abs().max().item()
    print(f"Max change in other rows: {error:.2e}")


if __name__ == "__main__":
    main()
