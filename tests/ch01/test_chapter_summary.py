"""Tests for the chapter-1 summary deliverables (Section 1.6)."""

from __future__ import annotations

import inspect

import pytest

from moe_from_scratch.ch01 import (
    DecoderPathReplacement,
    ExpertMLP,
    GlossaryEntry,
    MiniDeepSeekMoE,
    MoELayer,
    Router,
    chapter1_glossary,
    check_signatures,
    decoder_replacement_plan,
    moe_replaces_only_ffn,
    required_signatures,
)


# ---------- Glossary ----------

def test_glossary_covers_chapter1_vocabulary():
    symbols = {g.symbol for g in chapter1_glossary()}
    required = {"B", "T", "D", "H", "N", "E", "K", "S",
                "alpha", "x", "s", "T_t", "g", "b", "y"}
    assert required.issubset(symbols), f"missing symbols: {required - symbols}"


def test_glossary_entries_are_well_formed():
    for g in chapter1_glossary():
        assert isinstance(g, GlossaryEntry)
        assert g.symbol.strip()
        assert g.name.strip()
        assert g.shape.strip()
        assert g.code_object.strip()
        assert g.introduced_in in {"1.1", "1.2", "1.3", "1.4", "1.5"}


def test_glossary_is_immutable():
    glossary = chapter1_glossary()
    with pytest.raises(Exception):
        glossary[0].symbol = "zzz"     # type: ignore[misc]


def test_glossary_has_no_duplicate_symbols():
    syms = [g.symbol for g in chapter1_glossary()]
    assert len(set(syms)) == len(syms)


# ---------- Signature sanity-check ----------

def test_required_signatures_match_skeletons():
    """If a Router/Expert/MoE constructor adds or removes a kwarg, this fails."""
    expected = required_signatures()
    for cls, sig in expected.items():
        actual = tuple(inspect.signature(cls.__init__).parameters.keys())
        assert actual == sig, f"{cls.__name__} drifted: {actual} != {sig}"


def test_check_signatures_passes_currently():
    check_signatures()       # raises if anything has drifted


def test_required_signatures_lists_all_four_skeletons():
    classes = set(required_signatures().keys())
    assert classes == {Router, ExpertMLP, MoELayer, MiniDeepSeekMoE}


# ---------- Reader checkpoint ----------

def test_three_decoder_paths_named():
    plan = decoder_replacement_plan()
    assert {p.path for p in plan} == {"residual", "self-attention", "FFN"}


def test_only_ffn_is_replaced():
    plan = decoder_replacement_plan()
    replaced = [p for p in plan if p.replaced_by_moe]
    assert len(replaced) == 1
    assert replaced[0].path == "FFN"


def test_moe_replaces_only_ffn_predicate():
    assert moe_replaces_only_ffn() is True


def test_replacement_entries_have_rationale():
    for p in decoder_replacement_plan():
        assert isinstance(p, DecoderPathReplacement)
        assert p.rationale.strip()
