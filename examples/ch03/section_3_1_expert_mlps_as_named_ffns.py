"""Section 3.1 diagnostic: run every expert on the same token and check shapes.

Run from the repo root:

    python examples/ch03/section_3_1_expert_mlps_as_named_ffns.py

Builds a bank of E=4 ExpertMLPs at the chapter-2 anchor shape (D=16, H=64),
runs a single (B=2, T=8, D=16) batch through every expert, and verifies:

  1. every expert preserves the (B, T, D) shape;
  2. the bank total parameter count is exactly E * 2 * D * H = 4096;
  3. each ExpertMLP has the locked Chapter-1 constructor signature
     (positional: d_model, hidden) and isinstance the Ch.1 skeleton;
  4. different experts produce different outputs on the same input
     (sanity that random init actually distinguished them).
"""

from __future__ import annotations

import inspect

import torch

from moe_from_scratch import ch01
from moe_from_scratch.ch03 import ExpertBank, ExpertMLP


def main() -> None:
    torch.manual_seed(0)
    B, T, D, H, E = 2, 8, 16, 64, 4

    bank = ExpertBank(n_experts=E, d_model=D, hidden=H)
    print(f"E={E}  D={D}  H={H}  T={T}  B={B}")
    print(f"bank parameters: counted = {sum(p.numel() for p in bank.parameters())}    "
          f"formula = E * 2 * D * H = {E * 2 * D * H}")
    assert bank.num_parameters == E * 2 * D * H == 8192
    assert sum(p.numel() for p in bank.parameters()) == bank.num_parameters

    # The Chapter-1 skeleton signature is locked at (d_model, hidden).
    sig = tuple(inspect.signature(ExpertMLP.__init__).parameters.keys())
    print(f"ExpertMLP.__init__ signature: {sig}")
    assert sig == ("self", "d_model", "hidden")
    for expert in bank.experts:
        assert isinstance(expert, ch01.ExpertMLP), \
            "ch03.ExpertMLP must subclass the locked Chapter-1 skeleton"

    # Run every expert on the same input.
    x = torch.randn(B, T, D)
    slabs = bank.forward_all(x)                                  # (E, B, T, D)
    print(f"forward_all(x).shape = {tuple(slabs.shape)}    "
          f"expected = ({E}, {B}, {T}, {D})")
    assert slabs.shape == (E, B, T, D)
    for i, slab in enumerate(slabs):
        assert slab.shape == (B, T, D), f"expert {i} drifted: {slab.shape}"

    # Different experts must not collapse to identical outputs (random init
    # has to actually distinguish them; if it doesn't, dispatch is moot).
    distinct = sum(
        not torch.allclose(slabs[i], slabs[j])
        for i in range(E) for j in range(i + 1, E)
    )
    total_pairs = E * (E - 1) // 2
    print(f"distinct expert outputs on x: {distinct} / {total_pairs} pairs differ")
    assert distinct == total_pairs, "every expert pair must produce different outputs"

    print()
    print("OK: bank holds E independent experts; each preserves (B, T, D); "
          "no two collapse onto the same function.")


if __name__ == "__main__":
    main()
