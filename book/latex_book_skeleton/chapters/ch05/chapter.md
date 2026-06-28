# Chapter 5 — Top-2 routing and weighted expert combination

**This chapter covers**

- How top-2 routing keeps sparse compute while reducing one-expert brittleness.
- How selected scores become normalized gates for weighted expert outputs.
- How to compare top-1 and top-2 layers with the same diagnostics.

Generalize sparse routing so each token can combine two expert transformations.

## Sections

- [5.1 Why top-2 changes the routing story](sections/01-why-top-2-changes-the-routing-story.md)
- [5.2 Normalizing selected router scores](sections/02-normalizing-selected-router-scores.md)
- [5.3 Dispatch for two expert paths per token](sections/03-dispatch-for-two-expert-paths-per-token.md)
- [5.4 Comparing top-1 and top-2 diagnostics](sections/04-comparing-top-1-and-top-2-diagnostics.md)
- [5.5 Numerical stability in top-k gates](sections/05-numerical-stability-in-top-k-gates.md)
- [5.6 Chapter summary and handoff](sections/06-chapter-summary-and-handoff.md)
