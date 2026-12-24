"""Lab 2.6 measures the supplementary dense model after 200 training steps.

Run from the repo root:

    python examples/ch02/section_2_6_baseline_diagnostics.py

The table separates all stored parameters from the logical count for
a one-token input. The CPU timer covers only the forward loop. For the
published model's counts and losses, see
book/saim/ch02/01_main-chapter-code/step_06_diagnostics.py.
"""

from __future__ import annotations

import torch

from moe_from_scratch.ch02 import (
    REFERENCE_CORPUS,
    BaselineMetrics,
    DenseLM,
    count_parameters,
    estimate_active_parameters,
    estimate_loss,
    format_metrics_table,
    get_batch,
    make_split,
    measure_tokens_per_sec,
    train_step,
)


def main() -> None:
    torch.manual_seed(0)

    # Lab configuration
    B, T, D, H, n_heads, n_layers = 2, 8, 16, 64, 2, 2
    split = make_split(REFERENCE_CORPUS, val_fraction=0.1)
    V = split.tokenizer.vocab_size

    model = DenseLM(
        vocab_size=V, d_model=D, n_heads=n_heads,
        hidden=H, n_layers=n_layers, context_length=T,
    )

    # Same 200-step recipe as lab 2.5.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    gen = torch.Generator().manual_seed(1)
    for _ in range(200):
        x, y = get_batch(split.train, batch_size=B, block_size=T, generator=gen)
        train_step(model, x, y, optimizer, grad_clip=1.0)

    total = count_parameters(model)
    active = estimate_active_parameters(model)
    train_loss = estimate_loss(model, split.train, batch_size=B, block_size=T,
                               n_iters=20, generator=torch.Generator().manual_seed(123))
    val_loss = estimate_loss(model, split.val, batch_size=B, block_size=T,
                             n_iters=5, generator=torch.Generator().manual_seed(123))
    tps = measure_tokens_per_sec(model, split.train, batch_size=B, block_size=T,
                                 n_iters=30, generator=torch.Generator().manual_seed(2))
    sample_ids = model.sample(
        split.tokenizer.encode("the ").unsqueeze(0),
        max_new_tokens=32,
        generator=torch.Generator().manual_seed(7),
    )
    sample = split.tokenizer.decode(sample_ids[0])

    row = BaselineMetrics(
        name="DenseLM-anchor",
        total_params=total,
        active_params_per_token=active,
        train_loss=train_loss,
        val_loss=val_loss,
        tokens_per_sec=tps,
        sample_prefix=sample,
    )

    # Falsifiable diagnostics on the deterministic fields.
    assert row.total_params == 7040
    assert row.active_params_per_token == total - ((V - 1) + (T - 1)) * D == 6640
    assert abs(row.train_loss - 1.0076) < 0.02, f"train_loss drifted: {row.train_loss:.4f}"
    assert abs(row.val_loss   - 1.0547) < 0.02, f"val_loss drifted:   {row.val_loss:.4f}"
    assert row.sample_prefix.startswith("the the"), f"sample drifted: {row.sample_prefix!r}"

    # tokens/sec is wall-clock-dependent; just check it is finite and positive.
    assert row.tokens_per_sec > 0 and row.tokens_per_sec < float("inf")

    print(format_metrics_table([row]))
    print()
    print("One token uses all dense parameters and one row from each embedding table.")
    print("The CPU timer covers 30 forward passes after batch preparation and one warmup.")


if __name__ == "__main__":
    main()
