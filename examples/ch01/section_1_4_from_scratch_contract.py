"""Section 1.4 diagnostic: the from-scratch contract.

Run from the repo root:

    python examples/ch01/section_1_4_from_scratch_contract.py

Two demonstrations:

  1. The skeleton classes (Router, ExpertMLP, MoELayer, MiniDeepSeekMoE)
     instantiate cleanly and refuse to run forward(). The MoELayer base
     enforces the (B, T, D) -> (B, T, D) decoder interface as a runtime
     assertion, not just a comment.
  2. The section checklist confirms that Section 1.1 ships everything a
     finished section in this book must ship: .tex, .md, four artifact
     wrappers, code, example, and test.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from moe_from_scratch.ch01 import (
    ExpertMLP,
    MiniDeepSeekMoE,
    MoEInterface,
    MoELayer,
    Router,
    checklist_from_index,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
SECTION_INDEX = REPO_ROOT / "book" / "section_data" / "section_brief_index.csv"


class IdentityMoE(MoEInterface):
    """A minimal concrete subclass: returns the input unchanged.

    Exists only to show that MoEInterface enforces the shape contract at the
    base-class level. Real subclasses (Chapters 3-10) replace _forward.
    """

    def _forward(self, x):
        return x


def demo_skeleton() -> None:
    print("== Skeleton classes ==")
    d, h, e, k, s = 8, 32, 4, 2, 1

    router = Router(d_model=d, n_experts=e)
    expert = ExpertMLP(d_model=d, hidden=h)
    moe    = MoELayer(d_model=d, hidden=h, n_experts=e, top_k=k)
    mini   = MiniDeepSeekMoE(d_model=d, hidden=h, n_experts=e, top_k=k, n_shared=s)
    for obj in (router, expert, moe, mini):
        assert isinstance(obj, nn.Module)
        print(f"  {type(obj).__name__:<16} d_model={getattr(obj, 'd_model', '-')}  "
              f"hidden={getattr(obj, 'hidden', '-')}  "
              f"E={getattr(obj, 'n_experts', '-')}  K={getattr(obj, 'top_k', '-')}")

    print("  -> forward() raises NotImplementedError on the stubs (good).")
    for stub_name, stub in (("Router", router), ("ExpertMLP", expert),
                            ("MoELayer", moe), ("MiniDeepSeekMoE", mini)):
        try:
            stub(torch.zeros(1, 1, d))
        except NotImplementedError:
            pass
        except Exception as e:
            raise AssertionError(f"{stub_name} raised wrong type: {type(e).__name__}: {e}")

    # The interface assertion catches shape violations on subclasses.
    identity = IdentityMoE(d_model=d)
    x = torch.randn(2, 3, d)
    y = identity(x)
    assert y.shape == x.shape, f"identity must preserve shape, got {y.shape}"
    print("  IdentityMoE(x).shape == x.shape  (interface invariant holds)")

    # Bad input shape is rejected by the base class.
    try:
        identity(torch.zeros(2, 3, d + 1))
    except ValueError as e:
        print(f"  bad input  -> ValueError: {e}")


def demo_checklist() -> None:
    print()
    print("== Section checklist for 1.1 (must be complete) ==")
    cl = checklist_from_index(REPO_ROOT, SECTION_INDEX, "1.1")
    for item, present in cl.items().items():
        mark = "OK" if present else "MISSING"
        print(f"  [{mark:>7}] {item}")
    missing = cl.missing()
    assert not missing, f"section 1.1 is supposed to be complete; missing: {missing}"

    print()
    print("== Section checklist for 4.1 (not drafted yet -> incomplete) ==")
    cl_next = checklist_from_index(REPO_ROOT, SECTION_INDEX, "4.1")
    missing_next = cl_next.missing()
    print(f"  is_complete = {cl_next.is_complete()}")
    print(f"  missing     = {missing_next}")
    assert not cl_next.is_complete(), "4.1 should still be missing its .md"


if __name__ == "__main__":
    demo_skeleton()
    demo_checklist()
