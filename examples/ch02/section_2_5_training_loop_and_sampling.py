"""Section 2.5 diagnostic: train loss drops on the chapter-2 reference corpus,
and the model samples a continuation that uses only characters from the
training vocabulary.

Run from the repo root:

    python examples/ch02/section_2_5_training_loop_and_sampling.py

Wires the chapter-2 stack (embeddings, attention, dense FFN) into a small
DenseLM, trains it for 200 steps with AdamW on the reference corpus, and
verifies:

  1. initial cross-entropy loss is close to ln(V) (uniform-random output);
  2. final train loss is substantially below the initial loss;
  3. validation loss is finite and not catastrophically diverged;
  4. sampling from prompt "the " produces a string of length 32 made of
     characters that all live in the training vocabulary.
"""

from __future__ import annotations

import math

import torch

from moe_from_scratch.ch02 import (
    REFERENCE_CORPUS,
    DenseLM,
    estimate_loss,
    get_batch,
    make_split,
    train_step,
)


def main() -> None:
    torch.manual_seed(0)

    # Chapter-2 anchor: B=2, T=8, D=16, H=64, n_heads=2, n_layers=2
    B, T, D, H, n_heads, n_layers = 2, 8, 16, 64, 2, 2
    split = make_split(REFERENCE_CORPUS, val_fraction=0.1)
    V = split.tokenizer.vocab_size

    model = DenseLM(
        vocab_size=V, d_model=D, n_heads=n_heads,
        hidden=H, n_layers=n_layers, context_length=T,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"V={V}  D={D}  H={H}  n_heads={n_heads}  n_layers={n_layers}  T={T}  B={B}")
    print(f"model parameters: {n_params}")

    # Initial loss ~ ln(V) (uniform-random softmax over V classes).
    eval_gen = torch.Generator().manual_seed(123)
    init_train = estimate_loss(model, split.train, batch_size=B, block_size=T,
                                n_iters=20, generator=eval_gen)
    init_val   = estimate_loss(model, split.val,   batch_size=B, block_size=T,
                                n_iters=5,  generator=eval_gen)
    print(f"step    0:  train_loss = {init_train:.4f}    val_loss = {init_val:.4f}    "
          f"(ln(V) = {math.log(V):.4f})")
    assert abs(init_train - math.log(V)) < 0.5, \
        f"initial loss {init_train} should be near ln(V)={math.log(V)}"

    # Train for 200 steps with AdamW.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    train_gen = torch.Generator().manual_seed(1)
    n_steps = 200
    for step in range(1, n_steps + 1):
        x, y = get_batch(split.train, batch_size=B, block_size=T, generator=train_gen)
        loss = train_step(model, x, y, optimizer, grad_clip=1.0)
        if step % 50 == 0 or step == 1:
            print(f"step  {step:>3}:  train_step_loss = {loss:.4f}")

    final_train = estimate_loss(model, split.train, batch_size=B, block_size=T,
                                 n_iters=20, generator=torch.Generator().manual_seed(123))
    final_val   = estimate_loss(model, split.val,   batch_size=B, block_size=T,
                                 n_iters=5,  generator=torch.Generator().manual_seed(123))
    print(f"step  {n_steps}:  train_loss = {final_train:.4f}    val_loss = {final_val:.4f}")
    assert final_train < init_train - 0.5, \
        f"training did not reduce loss: {init_train:.4f} -> {final_train:.4f}"
    assert math.isfinite(final_val), f"val loss diverged: {final_val}"

    # Sample 32 tokens from the prompt "the ".
    prompt = "the "
    prompt_ids = split.tokenizer.encode(prompt).unsqueeze(0)              # (1, len)
    sample_gen = torch.Generator().manual_seed(7)
    generated = model.sample(prompt_ids, max_new_tokens=32, generator=sample_gen)
    decoded = split.tokenizer.decode(generated[0])
    print(f"sample from {prompt!r}: {decoded!r}")
    assert len(decoded) == len(prompt) + 32
    # Every character must be in the training vocabulary.
    assert set(decoded) <= set(split.tokenizer.vocab), \
        f"sampled chars outside vocab: {set(decoded) - set(split.tokenizer.vocab)}"

    print()
    print(f"OK: loss dropped {init_train - final_train:.3f} nats; "
          f"sampling stays in the {V}-char vocabulary.")


if __name__ == "__main__":
    main()
