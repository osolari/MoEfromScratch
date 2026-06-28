# Chapter 4 — Top-1 routing and Switch-style dispatch

**This chapter covers**

- How top-1 routing sends each token to exactly one expert.
- How capacity and dropped tokens appear when experts are overloaded.
- How expert-load diagnostics make routing failures visible.

Build the simplest sparse router and expose the expert-load problem.

## Sections

- [4.1 Why top-1 routing is the simplest sparse case](sections/01-why-top-1-routing-is-the-simplest-sparse-case.md)
- [4.2 Assignment masks and expert buckets](sections/02-assignment-masks-and-expert-buckets.md)
- [4.3 Dispatching tokens to selected experts](sections/03-dispatching-tokens-to-selected-experts.md)
- [4.4 Capacity and dropped tokens](sections/04-capacity-and-dropped-tokens.md)
- [4.5 Load histograms and failure modes](sections/05-load-histograms-and-failure-modes.md)
- [4.6 Chapter summary and handoff](sections/06-chapter-summary-and-handoff.md)
