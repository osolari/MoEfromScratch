"""Lab 3.1 runs every expert on the same input and checks the output shapes.

Run from the repo root:

    python examples/ch03/section_3_1_expert_mlps_as_named_ffns.py

The book uses gated experts in book/saim/ch03/01_main-chapter-code/step_01_experts.py.
This lab builds four two-projection GELU experts at the lab 2.4 dimensions
(D=16, H=64). It gives each expert the same batch (B=2, T=8) and checks:

  1. Every expert preserves the (B, T, D) shape.
  2. The bank holds E * 2 * D * H = 8192 parameters.
  3. Each ExpertMLP extends the lab 1.4 stub with the same constructor.
  4. Different experts produce different outputs on this batch.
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
    print(f"GELU bank: E={E}  D={D}  H={H}  T={T}  B={B}")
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

    # Compare the initialized experts on the same batch.
    distinct = sum(
        not torch.allclose(slabs[i], slabs[j])
        for i in range(E) for j in range(i + 1, E)
    )
    total_pairs = E * (E - 1) // 2
    print(f"distinct expert outputs on x: {distinct} / {total_pairs} pairs differ")
    assert distinct == total_pairs, "every expert pair must produce different outputs"

    print()
    print("OK: every expert preserves (B, T, D) and the outputs differ on this batch.")


if __name__ == "__main__":
    main()
