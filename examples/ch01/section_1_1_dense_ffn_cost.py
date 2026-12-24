"""Section 1.1 diagnostic: the dense FFN cost grows linearly with H.

Run from the repo root:

    python examples/ch01/section_1_1_dense_ffn_cost.py

The lab uses GELU. The reader program in
book/saim/ch01/01_main-chapter-code/step_01_dense.py uses ReLU. Both
count the two linear projections at N=4, D=8, H=32. Increase H to see
how the multiply-add count changes.
"""

from __future__ import annotations

import torch

from moe_from_scratch.ch01 import DenseFFN, dense_ffn_cost


def print_cost_row(cost) -> None:
    print(
        f"  N={cost.n_tokens:>4}  D={cost.d_model:>3}  H={cost.hidden:>4}  "
        f"params={cost.params:>7}  MADs/token={cost.mads_per_token:>7}  "
        f"total MADs={cost.total_mads:>10}"
    )


def main() -> None:
    print("GELU lab: N=4 tokens, D=8, expansion factor 4 (so H=32)")
    cost = dense_ffn_cost(n_tokens=4, d_model=8, hidden=32)
    print_cost_row(cost)

    # Compare the two projection matrices with the count, then check the output shape.
    torch.manual_seed(0)
    block = DenseFFN(d_model=8, hidden=32)
    assert sum(p.numel() for p in block.parameters()) == cost.params == 512
    x = torch.randn(1, 4, 8)
    y = block(x)
    assert y.shape == (1, 4, 8), f"shape drift: {y.shape}"
    print(f"  forward(x).shape = {tuple(y.shape)}  (matches input shape)")

    print()
    print("Sweep H to show the bottleneck:")
    for hidden in (16, 32, 64, 128, 256):
        print_cost_row(dense_ffn_cost(n_tokens=4, d_model=8, hidden=hidden))

    # Falsifiable diagnostic.
    print()
    print("Diagnostic: total MADs is strictly increasing in H.")
    costs = [dense_ffn_cost(n_tokens=4, d_model=8, hidden=h).total_mads
             for h in (16, 32, 64, 128, 256)]
    assert all(b > a for a, b in zip(costs, costs[1:])), \
        "MADs must increase with H; got " + repr(costs)
    print("  OK: " + " < ".join(str(c) for c in costs))


if __name__ == "__main__":
    main()
