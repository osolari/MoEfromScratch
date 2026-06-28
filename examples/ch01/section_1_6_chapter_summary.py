"""Section 1.6 diagnostic: chapter-1 vocabulary, signature sanity, reader checkpoint.

Run from the repo root:

    python examples/ch01/section_1_6_chapter_summary.py

The script revisits the four-token routing story from Section 1.3 and tags
every object with its future tensor name from the chapter-1 glossary. It then
verifies the four skeleton classes still expose the constructors the rest of
the book is allowed to assume, and runs the reader checkpoint that confirms
MoE replaces only the FFN path of a dense decoder block.
"""

from __future__ import annotations

from moe_from_scratch.ch01 import (
    chapter1_glossary,
    check_signatures,
    decoder_replacement_plan,
    moe_replaces_only_ffn,
    tiny_routing_story,
)


def main() -> None:
    print("== Chapter-1 glossary (first-use vocabulary) ==")
    glossary = chapter1_glossary()
    print(f"  {'sym':<7}{'name':<26}{'shape':<14}{'code object':<32}{'intro'}")
    for g in glossary:
        print(f"  {g.symbol:<7}{g.name:<26}{g.shape:<14}{g.code_object:<32}{g.introduced_in}")
    assert {g.symbol for g in glossary} >= {"B", "T", "D", "N", "E", "K", "S",
                                            "alpha", "x", "s", "T_t", "g", "y"}

    print()
    print("== Revisit the four-token routing story with every object labelled ==")
    story = tiny_routing_story()
    print(f"  tokens             : {story.tokens}                        (N = {len(story.tokens)})")
    print(f"  s  : router scores : shape = {tuple(story.scores.shape)}  (N x E)")
    print(f"  T_t: top-K indices : shape = {tuple(story.indices.shape)}  (N x K)")
    print(f"  g  : gates         : shape = {tuple(story.gates.shape)}  (N x K, rows sum to 1)")
    print(f"  y  : combined out  : shape = {tuple(story.combined.shape)}  (N x D)")

    print()
    print("== Skeleton signature sanity-check ==")
    check_signatures()
    print("  Router.__init__, ExpertMLP.__init__, MoELayer.__init__,")
    print("  MiniDeepSeekMoE.__init__ all match the locked-in chapter-1 signatures.")

    print()
    print("== Reader checkpoint: which dense-decoder path does MoE replace? ==")
    plan = decoder_replacement_plan()
    for p in plan:
        marker = "REPLACED" if p.replaced_by_moe else "kept    "
        print(f"  [{marker}] {p.path:<14}  {p.rationale}")
    assert moe_replaces_only_ffn(), \
        "MoE must replace exactly the FFN path; not attention, not the residual."
    print()
    print("OK: MoE replaces exactly the FFN sub-layer; attention and residual stay intact.")


if __name__ == "__main__":
    main()
