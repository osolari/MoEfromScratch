"""Supplementary lab 1.6 reviews the lab's vocabulary and constructor signatures.

The replacement plan identifies the path a mixture of experts can replace
inside a dense decoder block. The book's programs have their own interfaces.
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
    """Symbols and code objects used in the supplementary labs."""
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
            rationale="The residual adds the branch input back to its output.",
        ),
        DecoderPathReplacement(
            path="self-attention",
            replaced_by_moe=False,
            rationale="Attention still mixes information across positions.",
        ),
        DecoderPathReplacement(
            path="FFN",
            replaced_by_moe=True,
            rationale="The lab's dense block uses 2*N*D*H projection multiply-adds. "
                      "Running K such experts per token multiplies this count by K.",
        ),
    )


def moe_replaces_only_ffn() -> bool:
    """Diagnostic predicate: exactly one path is replaced, and it is the FFN."""
    plan = decoder_replacement_plan()
    replaced = [p for p in plan if p.replaced_by_moe]
    return len(replaced) == 1 and replaced[0].path == "FFN"
