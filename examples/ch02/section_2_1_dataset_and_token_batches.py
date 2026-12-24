"""Section 2.1 diagnostic: print the first input/target pair and verify the shift.

Run from the repo root:

    python examples/ch02/section_2_1_dataset_and_token_batches.py

Tokenizes the supplementary lab corpus and splits it
90/10 into train and val, samples a (B=2, T=8) batch with a fixed seed,
decodes the first row, and asserts target[t] == input[t+1] for every t
in [0, T-2]. For the book's separate document split, see
book/saim/ch02/01_main-chapter-code/step_01_data.py.
"""

from __future__ import annotations

import torch

from moe_from_scratch.ch02 import REFERENCE_CORPUS, get_batch, make_split


def main() -> None:
    split = make_split(REFERENCE_CORPUS, val_fraction=0.1)
    tok = split.tokenizer
    print(f"vocab ({tok.vocab_size} chars): {''.join(tok.vocab)!r}")
    print(f"train tokens: {split.train.numel()}    val tokens: {split.val.numel()}")

    gen = torch.Generator().manual_seed(0)
    input_ids, target_ids = get_batch(
        split.train, batch_size=2, block_size=8, generator=gen,
    )
    assert input_ids.shape == (2, 8), f"input shape drift: {input_ids.shape}"
    assert target_ids.shape == (2, 8), f"target shape drift: {target_ids.shape}"

    print()
    print(f"input_ids  (B=2, T=8): {input_ids.tolist()}")
    print(f"target_ids (B=2, T=8): {target_ids.tolist()}")

    print()
    print("Decoded first row:")
    print(f"  input  [0]: {tok.decode(input_ids[0])!r}")
    print(f"  target [0]: {tok.decode(target_ids[0])!r}")

    # Falsifiable diagnostic: target[t] == input[t+1] for t = 0..T-2.
    shift_ok = torch.equal(target_ids[:, :-1], input_ids[:, 1:])
    assert shift_ok, (
        f"shift broken: target[:, :T-1] = {target_ids[:, :-1].tolist()} "
        f"!= input[:, 1:] = {input_ids[:, 1:].tolist()}"
    )
    print()
    print("OK: target[:, t] == input[:, t+1] for every t in [0, T-2] and every row.")


if __name__ == "__main__":
    main()
