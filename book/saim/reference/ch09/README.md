# Chapter 9 · Reading the balancing experiment

These three CSVs come from `ch09/01_main-chapter-code/experiments.py`, a Python 3.12+ calculation using explicit derivatives. The [chapter guide](../../ch09/README.md) explains how to regenerate the records, run the separate PyTorch implementation and compare its results.

## What is held fixed?

Use the saved Chapter 2 decoder in double precision and the Chapter 8 split into one shared expert of width 32 and four routed experts of width 16. The two selected routed IDs are distinct. Initially the router gives logits [z₀, −z₀, z₁, −z₁] from the normalized input to the last feedforward block. The selection bias starts at zero. Each expert now has eight places per 16-position window. A rejected request contributes zero. Its original gate remains in the normalization.

The data split uses seed 17. Each panel uses windows 0, 11, 22, 33, 44, 55, 66 and 77 from its own pool. Each window contributes 16 next-character targets, including targets whose routed requests failed. This gives 128 per panel and 256 requests per panel. Reuse the training panel for 20 steps of plain SGD with learning rate 0.1. Only the final router matrix of shape [4, 32] receives optimizer updates.

## Read `runs.csv`

The three methods start from identical weights and data. Each records the training panel and the validation panel at states 0 through 20, giving 126 rows. State t is the state after t updates. The adjustment recorded in that row applies to its decisions. Only training counts from state t can change the bias used at state t+1. The final state gets no further update.

| `run` | Coefficient of the auxiliary term | Bias step |
|---|---:|---:|
| `task` | 0 | 0 |
| `aux` | 0.1 | 0 |
| `bias` | 0 | 0.01 |

| Fields | Meaning |
|---|---|
| `step`, `split` | State number and panel, either `train` or `valid`. |
| `lm` | Mean negative log likelihood in nats per target. |
| `aux` | Four times the dot product of the pre-admission request shares and the mean full softmax probabilities. Logged for every method. |
| `total` | Task loss plus the chosen coefficient times `aux`. Compare `lm` across methods. |
| `peak` | Maximum request count divided by the mean of 64 requests per expert. |
| `entropy` | Mean entropy of the full four-way softmax in nats. The two normalized sigmoid gates form a different distribution. |
| `dropped` | Requests left unserved across the eight local queues per expert. Divide by 256 to get the rejection fraction. |
| `m0`–`m3` | Requested counts before truncation. They sum to 256. |
| `b0`–`b3` | Biases added to sigmoid affinities for ranking. Weight each selected output using its original affinity divided by the sum of the two original selected affinities. |

For the bias method, add 0.01 below the target of 64 requests, subtract 0.01 above it and leave a tie unchanged. The training and validation rows at a given state must have identical biases. At state 1 the last two experts each receive 64 training requests. Their biases therefore stay fixed at the next state even though the validation counts differ from 64.

At state 20, the task-only and bias methods respectively reject 38 and 22 validation requests. The latter has a larger mean loss by approximately 2.558374e−03 nats per target. Resetting only the final bias changes the selected set on 22 of 128 targets and returns the rejection count to 38. This comparison uses one checkpoint and a small synthetic corpus. Seven validation windows occur in the dense training pool. It cannot identify a best update rate for new data.

The comparator checks the ordered fields and exact counts, tests the bias recurrence from the previous training row, and compares floating measurements to absolute tolerance 1e−9. The Chapter 9 experiment does not apply a z-loss.

## Read `rates.csv` and `thresholds.csv`

The rate sweep uses the same 21 states and two panels for each of six bias steps, with zero auxiliary coefficient. `rate` replaces `run`. The 252 rows include the task-only case at 0 and the main bias case at 0.01. These runs measure sensitivity to the update size.

The threshold sweep is an independent one-row example. Its 21 rows move d from 0 to 0.20 by 0.01. Start with raw affinities [0.60, 0.50, 0.40, 0.20] and add [−d, 0, d, 0] only for ranking. Smaller IDs win exact ties. `first` and `second` record the selected IDs. ID 1 always occupies the second slot. `true1` is its gate from the raw scores and `wrong1` is the result of normalizing the adjusted scores. The exact calculation uses rational numbers at the three-way tie.
