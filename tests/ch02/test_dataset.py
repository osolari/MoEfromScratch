"""Tests for the character-level dataset and token batches (Section 2.1)."""

from __future__ import annotations

import pytest
import torch

from moe_from_scratch.ch02 import (
    REFERENCE_CORPUS,
    CharTokenizer,
    get_batch,
    make_split,
)


# ---------- CharTokenizer ----------

def test_lab_corpus_size_and_split():
    split = make_split(REFERENCE_CORPUS)
    assert split.tokenizer.vocab_size == 19
    assert (split.train.numel(), split.val.numel()) == (162, 18)


def test_tokenizer_round_trips():
    tok = CharTokenizer.from_text(REFERENCE_CORPUS)
    sample = "the cat sat"
    assert tok.decode(tok.encode(sample)) == sample


def test_tokenizer_vocab_is_sorted_and_unique():
    tok = CharTokenizer.from_text(REFERENCE_CORPUS)
    assert list(tok.vocab) == sorted(set(REFERENCE_CORPUS))
    assert len(tok.vocab) == len(set(tok.vocab))


def test_tokenizer_encode_dtype_and_shape():
    tok = CharTokenizer.from_text(REFERENCE_CORPUS)
    ids = tok.encode("cat sat")
    assert ids.dtype == torch.long
    assert ids.shape == (7,)


def test_tokenizer_decode_accepts_list_or_tensor():
    tok = CharTokenizer.from_text(REFERENCE_CORPUS)
    ids = tok.encode("code runs")
    assert tok.decode(ids.tolist()) == tok.decode(ids)


# ---------- make_split ----------

def test_make_split_reference_corpus_shapes():
    split = make_split(REFERENCE_CORPUS, val_fraction=0.1)
    total = split.train.numel() + split.val.numel()
    assert total == len(REFERENCE_CORPUS)
    # val_fraction = 0.1 of ~200 chars; both sides positive.
    assert split.val.numel() >= 1
    assert split.train.numel() > split.val.numel()


def test_make_split_rejects_bad_fraction():
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            make_split(REFERENCE_CORPUS, val_fraction=bad)


def test_make_split_rejects_too_short_text():
    with pytest.raises(ValueError):
        # Only one unique char and val_fraction=0.9 -> train side becomes 0.
        make_split("a", val_fraction=0.9)


# ---------- get_batch ----------

def test_get_batch_shapes_and_dtypes():
    split = make_split(REFERENCE_CORPUS)
    gen = torch.Generator().manual_seed(0)
    x, y = get_batch(split.train, batch_size=2, block_size=8, generator=gen)
    assert x.shape == (2, 8)
    assert y.shape == (2, 8)
    assert x.dtype == torch.long
    assert y.dtype == torch.long


def test_get_batch_next_token_shift_is_exact():
    """Section 2.1's falsifiable diagnostic: target[t] == input[t+1]."""
    split = make_split(REFERENCE_CORPUS)
    gen = torch.Generator().manual_seed(0)
    x, y = get_batch(split.train, batch_size=4, block_size=12, generator=gen)
    assert torch.equal(y[:, :-1], x[:, 1:])


def test_get_batch_seed_is_deterministic():
    split = make_split(REFERENCE_CORPUS)
    g1 = torch.Generator().manual_seed(42)
    g2 = torch.Generator().manual_seed(42)
    x1, y1 = get_batch(split.train, batch_size=2, block_size=8, generator=g1)
    x2, y2 = get_batch(split.train, batch_size=2, block_size=8, generator=g2)
    assert torch.equal(x1, x2)
    assert torch.equal(y1, y2)


def test_get_batch_indices_are_valid_vocab_ids():
    split = make_split(REFERENCE_CORPUS)
    gen = torch.Generator().manual_seed(0)
    x, y = get_batch(split.train, batch_size=2, block_size=8, generator=gen)
    V = split.tokenizer.vocab_size
    assert int(x.min()) >= 0 and int(x.max()) < V
    assert int(y.min()) >= 0 and int(y.max()) < V


def test_get_batch_decoded_row_is_readable_substring():
    """The decoded first row should be a contiguous slice of the source text."""
    split = make_split(REFERENCE_CORPUS)
    gen = torch.Generator().manual_seed(0)
    x, _ = get_batch(split.train, batch_size=1, block_size=16, generator=gen)
    decoded = split.tokenizer.decode(x[0])
    # The training half is the first 90% of the corpus.
    train_text = REFERENCE_CORPUS[: split.train.numel()]
    assert decoded in train_text, f"{decoded!r} not in train_text"


@pytest.mark.parametrize("bad", [
    dict(batch_size=0, block_size=8),
    dict(batch_size=2, block_size=0),
    dict(batch_size=-1, block_size=8),
])
def test_get_batch_rejects_nonpositive(bad):
    split = make_split(REFERENCE_CORPUS)
    with pytest.raises(ValueError):
        get_batch(split.train, **bad)


def test_get_batch_rejects_too_long_block():
    split = make_split(REFERENCE_CORPUS)
    too_long = split.train.numel() + 5
    with pytest.raises(ValueError):
        get_batch(split.train, batch_size=2, block_size=too_long)


def test_get_batch_rejects_2d_tokens():
    split = make_split(REFERENCE_CORPUS)
    with pytest.raises(ValueError):
        get_batch(split.train.unsqueeze(0), batch_size=2, block_size=8)
