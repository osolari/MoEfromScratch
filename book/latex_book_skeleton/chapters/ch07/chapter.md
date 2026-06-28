# Chapter 7 — Router training and load-balancing losses

**This chapter covers**

- Why next-token loss alone may not balance expert use.
- How auxiliary load-balancing losses and router regularizers are implemented.
- How routing diagnostics become part of the training loop.

Teach the router to avoid expert collapse before moving to auxiliary-loss-free balancing.

## Sections

- [7.1 Expert imbalance as a training problem](sections/01-expert-imbalance-as-a-training-problem.md)
- [7.2 Auxiliary load-balancing loss](sections/02-auxiliary-load-balancing-loss.md)
- [7.3 Integrating auxiliary loss into training](sections/03-integrating-auxiliary-loss-into-training.md)
- [7.4 Router score scale and z-loss](sections/04-router-score-scale-and-z-loss.md)
- [7.5 Routing dashboards and training logs](sections/05-routing-dashboards-and-training-logs.md)
- [7.6 Chapter summary and handoff](sections/06-chapter-summary-and-handoff.md)
