"""Section 1.3 diagnostic: gates sum to one after top-k normalization.

Run from the repo root:

    python examples/ch01/section_1_3_a_tiny_routing_story.py

This lab uses a softmax over the selected logits and basis-vector experts.
Each output displays the two gate values in the selected columns. The
reader program in book/saim/ch01/01_main-chapter-code/step_03_weighted.py
normalizes positive affinities by their sum and runs two-dimensional FFNs.
"""

from __future__ import annotations

import torch

from moe_from_scratch.ch01 import tiny_routing_story


def fmt_row(values, width=7, prec=3):
    return "  ".join(f"{v:+{width}.{prec}f}" for v in values)


def main() -> None:
    story = tiny_routing_story()
    print("Lab gates use selected logits. The book's first pair is 9/17 and 8/17.")
    print("Tokens:                ", story.tokens)
    print("Router scores (N x E):")
    for tok, row in zip(story.tokens, story.scores):
        print(f"  {tok:>5}: {fmt_row(row.tolist())}")

    print()
    print("Top-2 expert indices (N x K):")
    for tok, idx in zip(story.tokens, story.indices):
        print(f"  {tok:>5}: {idx.tolist()}")

    print()
    print("Gates after softmax over selected scores (N x K):")
    for tok, g in zip(story.tokens, story.gates):
        print(f"  {tok:>5}: " + fmt_row(g.tolist()))

    # Falsifiable diagnostic: gates sum to 1 per token.
    sums = story.gates.sum(dim=-1)
    print()
    print(f"Row sums of gates: {sums.tolist()}")
    assert torch.allclose(sums, torch.ones_like(sums)), \
        f"top-k gates must sum to 1 per row; got {sums.tolist()}"

    # The combined output with one-hot expert outputs reads out the gates.
    # combined[t, indices[t, k]] should equal gates[t, k].
    print()
    print("Combined output (N x D), with expert i emitting one-hot e_i:")
    for tok, row in zip(story.tokens, story.combined):
        print(f"  {tok:>5}: {fmt_row(row.tolist())}")

    # Second falsifiable check: the combine equation evaluates correctly.
    for t in range(story.combined.shape[0]):
        for k in range(story.indices.shape[1]):
            i = int(story.indices[t, k])
            assert torch.isclose(story.combined[t, i], story.gates[t, k]), (
                f"combine mismatch at (t={t}, k={k}): "
                f"combined[t, {i}]={story.combined[t, i]:.4f} vs "
                f"gates[t, {k}]={story.gates[t, k]:.4f}"
            )
    print()
    print("OK: gates sum to 1 per token, and combine = sum_k gate_{t,k} * expert_{indices[t,k]}.")


if __name__ == "__main__":
    main()
