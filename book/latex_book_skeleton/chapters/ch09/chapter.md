# Chapter 9 — Auxiliary-loss-free load balancing

**This chapter covers**

- Why it is useful to separate load-balancing control from the language-model objective.
- How dynamic router bias changes expert selection without becoming a trainable parameter.
- How to compare auxiliary-loss and bias-balancing behavior with identical diagnostics.

Replace auxiliary balancing with a router-bias mechanism that affects selection but not combine weights.

## Sections

- [9.1 The limitation of auxiliary balancing](sections/01-the-limitation-of-auxiliary-balancing.md)
- [9.2 Router bias as non-trainable state](sections/02-router-bias-as-non-trainable-state.md)
- [9.3 Biased selection and unbiased combine](sections/03-biased-selection-and-unbiased-combine.md)
- [9.4 Dynamic bias update from expert load](sections/04-dynamic-bias-update-from-expert-load.md)
- [9.5 Comparing balancing methods](sections/05-comparing-balancing-methods.md)
- [9.6 Chapter summary and handoff](sections/06-chapter-summary-and-handoff.md)
