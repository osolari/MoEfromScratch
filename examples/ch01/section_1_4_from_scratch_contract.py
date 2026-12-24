"""Supplementary lab on the decoder interface and the SAIM section files.

Run from the repository root with the supplementary package installed.

    python examples/ch01/section_1_4_from_scratch_contract.py

The lab uses deliberately abstract model classes to test tensor shapes.
The checklist then traces a reader program and its printed copy through
the actual manuscript files for Sections 1.1 and 4.1. A test entry
confirms a chapter contains test files. Run the tests to check behavior.
The book's trace is in book/saim/ch01/01_main-chapter-code/step_04_trace.py.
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
SECTION_INDEX = REPO_ROOT / "book/saim/section_data/section_brief_index.csv"


class IdentityMoE(MoEInterface):
    """A minimal concrete subclass: returns the input unchanged.

    Exists only to show that MoEInterface enforces the shape contract at the
    base-class level. Subclasses implement _forward.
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

    for stub_name, stub in (("Router", router), ("ExpertMLP", expert),
                            ("MoELayer", moe), ("MiniDeepSeekMoE", mini)):
        try:
            stub(torch.zeros(1, 1, d))
        except NotImplementedError:
            pass
        except Exception as e:
            raise AssertionError(f"{stub_name} raised wrong type: {type(e).__name__}: {e}")
        else:
            raise AssertionError(f"{stub_name} unexpectedly produced a result")
    print("  Each stub raised NotImplementedError.")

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
    else:
        raise AssertionError("identity accepted the wrong feature width")


def demo_checklist() -> None:
    for section in ("1.1", "4.1"):
        print(f"\n== SAIM section {section} ==")
        checklist = checklist_from_index(REPO_ROOT, SECTION_INDEX, section)
        for item, present in checklist.items().items():
            mark = "OK" if present else "MISSING"
            label = "chapter has test files" if item == "test" else item
            print(f"  [{mark:>7}] {label}")
        assert checklist.is_complete(), checklist.missing()


if __name__ == "__main__":
    demo_skeleton()
    demo_checklist()
