"""Section 1.5 diagnostic: the MiniDeepSeekMoE build ladder.

Run from the repo root:

    python examples/ch01/section_1_5_build_ladder.py

This lab counts two projection matrices per expert for two hypothetical
configurations. The twelve milestones are suggested checks for the book.
See book/saim/ch01/01_main-chapter-code/step_05_config.py for the printed
configurations and book/saim/ch10 for the gated decoder.
"""

from __future__ import annotations

from moe_from_scratch.ch01 import (
    MAIN_CONFIG_16X2,
    SMOKE_CONFIG,
    chapter_milestones,
)


def fmt_cfg(c) -> None:
    print(f"  {c.name}")
    print(f"    D={c.d_model:<4} H={c.hidden:<5} heads={c.n_heads:<3} "
          f"layers={c.n_layers:<2}  context={c.context_length}")
    print(f"    routed E={c.n_routed_experts:<3} top-K={c.top_k:<2}  "
          f"shared S={c.n_shared_experts}  vocab={c.vocab_size}")
    print(f"    K/E = {c.active_fraction:.4f}   "
          f"expert params / layer = {c.expert_params_one_layer:,}   "
          f"active expert params / token = {c.active_expert_params_per_token:,}")


def main() -> None:
    print("== Lab configurations with two projections per expert ==")
    fmt_cfg(SMOKE_CONFIG)
    print()
    fmt_cfg(MAIN_CONFIG_16X2)

    # Check the smaller lab configuration.
    assert SMOKE_CONFIG.n_layers == 2
    assert SMOKE_CONFIG.n_routed_experts == 4
    assert SMOKE_CONFIG.top_k == 2
    assert SMOKE_CONFIG.n_shared_experts == 1
    assert SMOKE_CONFIG.active_fraction == 0.5

    # The 16x2 name encodes the routing pattern.
    assert MAIN_CONFIG_16X2.n_routed_experts == 16
    assert MAIN_CONFIG_16X2.top_k == 2

    # The active expert params per token are independent of E.
    smoke_active = SMOKE_CONFIG.active_expert_params_per_token
    main_active  = MAIN_CONFIG_16X2.active_expert_params_per_token
    # Cross-check: (K + S) * 2 * D * H.
    assert smoke_active == (SMOKE_CONFIG.top_k + SMOKE_CONFIG.n_shared_experts) \
                          * 2 * SMOKE_CONFIG.d_model * SMOKE_CONFIG.hidden
    assert main_active == (MAIN_CONFIG_16X2.top_k + MAIN_CONFIG_16X2.n_shared_experts) \
                         * 2 * MAIN_CONFIG_16X2.d_model * MAIN_CONFIG_16X2.hidden

    print()
    print("== Suggested checks for the twelve book chapters ==")
    milestones = chapter_milestones()
    assert len(milestones) == 12, f"expected 12 milestones; got {len(milestones)}"
    for m in milestones:
        print(f"  Ch.{m.chapter:>2}  {m.title}")
        print(f"         diagnostic: {m.diagnostic}")

    # Chapter numbers are 1..12 in order with no gaps.
    assert [m.chapter for m in milestones] == list(range(1, 13))

    print()
    print("OK: 2 configs validated; 12 milestones in order.")


if __name__ == "__main__":
    main()
