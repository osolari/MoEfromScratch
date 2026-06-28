"""Chapter 1 vocabulary, signature sanity-check, and reader checkpoint (1.6).

This module closes Chapter 1 with three deliverables every later chapter
relies on:

  1. ``chapter1_glossary()``: the first-use vocabulary the rest of the book
     will reuse without re-defining (B, T, D, N, E, K, S, scores, gates,
     active fraction, MoE invariant).
  2. ``required_signatures()`` + ``check_signatures()``: assertions that
     the skeleton classes still expose the constructor signatures the rest
     of the book is allowed to assume.
  3. ``decoder_replacement_plan()``: the reader-checkpoint table that
     identifies which path of a dense decoder block is replaced by MoE.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Mapping, Sequence

from .from_scratch_skeleton import ExpertMLP, MiniDeepSeekMoE, MoELayer, Router


# --------------------------------------------------------------------------- #
# Glossary                                                                    #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class GlossaryEntry:
    symbol: str           # "B", "K", "alpha"
    name: str             # "batch size", "experts per token"
    shape: str            # "(B, T, D)" or "scalar"
    code_object: str      # "x: Tensor", "cost.active_fraction"
    introduced_in: str    # "1.1", "1.2", ...


def chapter1_glossary() -> Sequence[GlossaryEntry]:
    """The vocabulary Chapter 1 leaves on the table for the rest of the book."""
    return (
        GlossaryEntry("B",     "batch size",           "scalar",     "x.shape[0]",                "1.1"),
        GlossaryEntry("T",     "sequence length",      "scalar",     "x.shape[1]",                "1.1"),
        GlossaryEntry("D",     "model width",          "scalar",     "config.d_model",            "1.1"),
        GlossaryEntry("H",     "FFN hidden width",     "scalar",     "config.hidden",             "1.1"),
        GlossaryEntry("N",     "flattened tokens",     "scalar",     "B*T",                       "1.1"),
        GlossaryEntry("E",     "routed expert count",  "scalar",     "config.n_routed_experts",   "1.2"),
        GlossaryEntry("K",     "experts per token",    "scalar",     "config.top_k",              "1.2"),
        GlossaryEntry("S",     "shared expert count",  "scalar",     "config.n_shared_experts",   "1.5"),
        GlossaryEntry("alpha", "active fraction K/E",  "scalar",     "config.active_fraction",    "1.2"),
        GlossaryEntry("x",     "block input",          "(B, T, D)",  "x: Tensor",                 "1.1"),
        GlossaryEntry("s",     "router scores",        "(N, E)",     "story.scores",              "1.3"),
        GlossaryEntry("T_t",   "top-K index set",      "(N, K)",     "story.indices",             "1.3"),
        GlossaryEntry("g",     "selected gates",       "(N, K)",     "story.gates",               "1.3"),
        GlossaryEntry("b",     "router bias buffer",   "(E,)",       "Ch.9 router state",         "1.5"),
        GlossaryEntry("y",     "block output",         "(B, T, D)",  "MoELayer(x)",               "1.4"),
    )


# --------------------------------------------------------------------------- #
# Signature sanity-check                                                      #
# --------------------------------------------------------------------------- #

def required_signatures() -> Mapping[type, tuple[str, ...]]:
    """The constructor signature each skeleton class must keep."""
    return {
        Router:          ("self", "d_model", "n_experts"),
        ExpertMLP:       ("self", "d_model", "hidden"),
        MoELayer:        ("self", "d_model", "hidden", "n_experts", "top_k"),
        MiniDeepSeekMoE: ("self", "d_model", "hidden", "n_experts", "top_k", "n_shared"),
    }


def check_signatures() -> None:
    """Raise ``AssertionError`` if any skeleton constructor has drifted."""
    for cls, expected in required_signatures().items():
        actual = tuple(inspect.signature(cls.__init__).parameters.keys())
        if actual != expected:
            raise AssertionError(
                f"{cls.__name__}.__init__ signature drifted:\n"
                f"  expected {expected}\n"
                f"  actual   {actual}"
            )


# --------------------------------------------------------------------------- #
# Reader checkpoint: what does MoE replace in a dense decoder?                #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class DecoderPathReplacement:
    path: str             # "self-attention", "FFN", "residual"
    replaced_by_moe: bool
    rationale: str


def decoder_replacement_plan() -> Sequence[DecoderPathReplacement]:
    """The reader checkpoint: which part of the dense decoder is swapped for MoE.

    Only the FFN sub-layer is replaced. Attention and the residual stay
    untouched throughout the build, so the (B, T, D) interface is preserved.
    """
    return (
        DecoderPathReplacement(
            path="residual",
            replaced_by_moe=False,
            rationale="The residual carries the unmodified token through every block.",
        ),
        DecoderPathReplacement(
            path="self-attention",
            replaced_by_moe=False,
            rationale="Attention mixes context across positions; nothing token-conditional "
                      "happens here. MoE only changes how each token is transformed locally.",
        ),
        DecoderPathReplacement(
            path="FFN",
            replaced_by_moe=True,
            rationale="The dense FFN is the always-on token-local block. Section 1.1 "
                      "showed its cost scales with 2*N*D*H. Replacing it with a top-K "
                      "routed expert bank turns that into N*K*2*D*H activated compute.",
        ),
    )


def moe_replaces_only_ffn() -> bool:
    """Diagnostic predicate: exactly one path is replaced, and it is the FFN."""
    plan = decoder_replacement_plan()
    replaced = [p for p in plan if p.replaced_by_moe]
    return len(replaced) == 1 and replaced[0].path == "FFN"
