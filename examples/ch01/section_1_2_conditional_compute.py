"""Section 1.2 diagnostic: active fraction = K / E.

Run from the repo root:

    python examples/ch01/section_1_2_conditional_compute.py

This lab compares two hypothetical banks with four and sixteen experts.
At K=2 the two selected experts have the same projection cost in either
bank. The count excludes the router. The lab selects IDs for E=4 using
random scores. For actual expert calls with fixed scores, see
book/saim/ch01/01_main-chapter-code/step_02_experts.py.
"""

from __future__ import annotations

import torch

from moe_from_scratch.ch01 import expert_bank_cost, topk_expert_ids


def print_row(c) -> None:
    print(
        f"  N={c.n_tokens:>2}  D={c.d_model:>2}  H={c.hidden:>3}  "
        f"E={c.n_experts:>3}  K={c.top_k:>2}  "
        f"bank_params={c.bank_params:>6}  "
        f"active/token={c.active_params_per_token:>5}  "
        f"K/E={c.active_fraction:.4f}  "
        f"active_MADs={c.active_mads:>6}"
    )


def main() -> None:
    print("Mini-example: 4 tokens, D=8, H=32, route top-2 of E=4 experts.")
    small = expert_bank_cost(n_tokens=4, d_model=8, hidden=32, n_experts=4, top_k=2)
    print_row(small)

    print()
    print("Same selected projection cost with a bigger expert bank (E=16, K=2):")
    big = expert_bank_cost(n_tokens=4, d_model=8, hidden=32, n_experts=16, top_k=2)
    print_row(big)

    # Falsifiable diagnostic: active fraction is K/E.
    assert abs(small.active_fraction - 0.5) < 1e-9, small.active_fraction
    assert abs(big.active_fraction - 0.125) < 1e-9, big.active_fraction

    # Per-token activated compute is independent of E.
    assert small.active_params_per_token == big.active_params_per_token, (
        "active params per token must depend only on K, not on E"
    )
    assert small.active_mads == big.active_mads, "active MADs must not depend on E"

    print()
    print("Concrete router preview: random scores -> top-k expert IDs per token.")
    torch.manual_seed(0)
    n_tokens, n_experts, top_k = 4, 4, 2
    scores = torch.randn(n_tokens, n_experts)
    chosen = topk_expert_ids(scores, top_k=top_k)
    print(f"  scores ({n_tokens}x{n_experts}):")
    for i, row in enumerate(scores):
        print(f"    token {i}: " + ", ".join(f"{v:+.3f}" for v in row.tolist()))
    print(f"  top-{top_k} expert IDs per token: {chosen.tolist()}")
    assert chosen.shape == (n_tokens, top_k)


if __name__ == "__main__":
    main()
