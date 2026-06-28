# Cohesion rules (distilled from Chapter 1)

The artifact contract (`theme-and-artifact-contract.md`), the Markdown companion contract, and the codebase contract say *what each section must contain*. This file says *how sections, chapters, and code stay coherent with each other*. Every rule below was a thing that, if left alone, would have hurt the book the moment a later chapter touched the same surface area.

Apply these rules whether you are drafting a fresh section, doing a chapter integration pass, or reviewing.

## Within-section flow

**C1. Back-reference in the opening.** Every section after the first in a chapter opens with a one-sentence back-reference that names what the previous section *concluded with* (not just its title). Match the cliffhanger:

> Section 1.1 ended on an uncomfortable number: every token in the batch pays $2DH$ multiply-adds...

This is the single biggest lever for chapter cohesion. If a section's opening could be dropped at the front of any chapter, it isn't doing its job.

**C2. Figure / table prose pairing.** When `\input{figures/...}` or `\input{tables/...}` appears, the prose immediately after must name a specific visible feature of that artifact — a colour, a panel, a row, a callout — not transition straight into new content. Example:

> Figure~\ref{fig:...} draws self-attention in muted gray and the FFN in saturated purple precisely because that is where the always-on compute lives.

A figure that the prose never points at is a figure the reader cannot use.

**C3. Listing teaches exactly one new idea.** Even if the chapter's code module exports multiple functions, the section's listing shows ONE function — the one this section builds. Example scripts and tests can use the full module; the listing must not.

**C4. Identifier identity.** When the prose refers to code, it uses the bare exported name in `\texttt{}` (`expert_bank_cost`, `topk_expert_ids`, `tiny_routing_story`). Never "the cost helper" or "this function". The reader must be able to grep.

**C5. Specific-number diagnostic.** Every section's checkpointbox names a specific numerical comparison — $1024 < 2048 < 4096 < 8192 < 16384$; $\alpha = 0.5$ vs $0.125$; "row sums all equal 1" — not a generic "shape passes" or "loss decreases". The number is what makes the diagnostic falsifiable in one glance.

**C6. The example script *is* the diagnostic.** `examples/chXX/section_X_Y_*.py` exists to assert the section's diagnostic. It may print intermediate values for the reader, but the file's exit code is the verdict: it returns 0 iff the diagnostic holds. Print-only "tour" scripts do not satisfy the contract.

## Within-chapter flow

**C7. Notation inheritance — don't redefine.** Once a symbol is introduced anywhere in the chapter, later sections inherit it through a single cross-reference, never by re-stating the definition. The pattern is:

> We keep $B, T, D, N, E, K$ from earlier sections. Chapter 8 introduces $S$, the number of shared experts.

Repeated definitions are the single most common drift the integration pass catches.

**C8. Mini-example continuity.** Pick a single numerical anchor for the chapter (e.g. $N=4$ tokens, $D=8$, $H=32$, $E=4$, $K=2$ for Chapter 1) and carry it across every section that touches the same mechanism. Reuse the same intermediate numbers (`2048` MADs; gate `0.622, 0.378`; total `4096` active MADs) so a reader who runs the diagnostic for one section can already predict the next.

**C9. Stable symbols across the chapter.** Once introduced, a symbol is used unchanged in every later section. No alternative letters, no implicit rebinding. If a section needs a new variant (e.g. routed vs shared expert count), it MUST introduce a new symbol — never reuse the existing one.

**C10. Cumulative test count in the checkpointbox.** Each section's checkpointbox states "at least N new tests" (the section's contribution) and the running chapter total (`ch01 25/25`). New count proves the section added value; cumulative count proves the chapter still hangs together.

**C11. Bridge / opening symmetry.** A section's bridge sentence is free to point at the *next chapter*'s content (skipping the chapter-summary section) — but the chapter-summary section MUST then open with an explicit back-reference to the previous section. The reader following bridges should never feel a hole between the last build step and the chapter wrap.

## Cross-chapter cohesion

**C12. Forward references explain why, not just where.** A forward reference must briefly say WHY the topic is not yet built:

> ...comes online in Chapter 8 when shared experts arrive.
> Chapter 9 introduces a router-bias buffer that nudges expert selection without entering the gate-weighted combine.

Bare "see Ch. X" footnotes are not allowed; they break the reader's flow.

**C13. Constructor signatures declared in Chapter 1 are frozen.** Every class declared in Chapter 1 (the skeletons: `Router`, `ExpertMLP`, `MoELayer`, `MiniDeepSeekMoE`) has a constructor signature that later chapters MUST keep. Adding or removing positional arguments in Chapter 3+ is a breaking change. If a later chapter genuinely needs a new constructor argument, it goes in as a keyword argument with a default that preserves the Chapter-1 behaviour, and a glossary entry is added to that chapter's summary section.

**C14. Chapter summary ships a new-symbol glossary.** Every chapter's `-summary-and-handoff` section MUST include a glossary table of every symbol that chapter *newly introduced* (not the symbols it merely used). Each glossary entry pairs the symbol with its shape and its code-object pointer (`config.top_k`, `story.gates`). This is the contract the next chapter inherits.

**C15. Chapter integration pass before starting the next chapter.** Do not begin section X.1 until the previous chapter's integration pass commit has landed. The integration pass enforces C1, C2, C7, C9, C11 across the just-finished chapter; running it after the next chapter has started will surface drift that is then harder to fix.

## Quick self-check before committing a section

- [ ] Opening sentence references the previous section by result, not title.
- [ ] Figure / table inserts are followed by prose that names a visible feature.
- [ ] No symbol is redefined; inherited symbols are cited by section number.
- [ ] Mini-example reuses the chapter anchor; intermediate numbers reappear.
- [ ] Listing shows one new function; prose uses the bare exported identifier.
- [ ] Checkpointbox states a specific number AND a cumulative test count.
- [ ] Bridge sentence points either at the next section in the chapter or, if it jumps ahead, the chapter-summary section opens with the back-reference.
- [ ] Forward references explain why the topic is not yet built.
- [ ] Any constructor change to a Chapter 1 skeleton class adds kwargs only.
