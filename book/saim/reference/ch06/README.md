# Chapter 6 · Dispatch and decoder records

All three CSV files come from independent Python standard-library calculations. The [chapter guide](../../ch06/README.md) gives the commands for generating fresh copies. To redraw the two figures from these records alone, run `python tools/plot_ch06.py reference/ch06 runs/figures` at the companion root. Choose a new destination.

## How much work does padding add?

`slots.csv` uses one window of twelve tokens, two requests per token and expert loads of 10, 6, 5 and 3. Each row gives one per-expert capacity `c` from 1 to 12.

- `admitted` sums the four loads after clipping each to `c`.
- `rejected` equals `24 - admitted`. The unused slot count is `4*c - admitted`.
- `useful_macs` counts three 4-by-4 projections per admitted request. `padded_macs` counts the same 48 multiply–accumulate operations for every allocated slot.

At ten places all requests fit, but sixteen places remain empty. The padded projections cost 1,920 MACs, of which 1,152 process admitted requests. These counts exclude routing, sorting, data movement, nonlinearities and weighted addition.

## Can a shared quota change the answers?

`windows.csv` compares two separate quotas of one place per expert against a shared quota of two. Each three-token window has six possible unordered expert pairs at each position. The program visits all `6**6 = 46,656` ordered pairs of windows. Swapping the two distinct experts within one position leaves admission unchanged.

Each row counts `cases` with a given `gain` in total admissions and a given number of `displaced` requests. A displaced request belongs to the second window, succeeds with local quotas and fails under the shared quota. In 28,302 cases the total stays constant and the admitted set changes. Checking only the total would miss every one of those changes.

## How does capacity affect decoder loss?

`decoder.csv` contains the dense baseline and sixteen routed evaluations. The audit verifies the supplied Chapter 2 checkpoint by its SHA-256 digest, reads its specific array layout and evaluates it in double precision. It regenerates the seed-17 validation split and scores 643 overlapping windows of 16 targets each. The four copied experts have identical weights. The audit multiplies the final dense FFN output by the surviving gate mass before adding the residual, applying the final normalization and computing logits.

| Column | Meaning |
|---|---|
| `case` | `dense` uses the original FFN. An integer specifies places per expert per window. At 16 places every request fits because each token can select an expert at most once. |
| `targets` | 10,288 scored target occurrences in every row. Overlapping windows contribute repeated occurrences. |
| `dropped` | Rejected requests out of 20,576 in each routed case. |
| `partial`, `empty` | Positions with exactly one accepted request and with none, respectively. In a routed row, `dropped = partial + 2*empty`. |
| `lost` | Sum of rejected gate weights divided by the target count. |
| `nll` | Mean negative log likelihood in nats per target, including empty positions. |
| `packed_max_error` | Largest absolute logit difference between the surviving-mass calculation and a second calculation that packs and evaluates accepted requests separately. Blank cells indicate that the second calculation was skipped. |

The audit repeats the packed calculation at capacities 4, 8 and 16. The largest difference across the three is `4.44e-15`. Chapter 5 uses these three rows in Table 5.6. Chapter 6 subtracts the dense NLL from all sixteen routed losses. From capacities 14 to 15 the rejected count falls from six to one while the loss rises slightly. Admission is monotone here. The loss need not be.

## Compare with a PyTorch run

The Chapter 6 program writes a separate `decoder.json`. Its `max_abs_error` compares the batched PyTorch implementation with the Chapter 5 window loop. The two error columns therefore describe different pairs of computations.

The comparison tool matches CSV case 16 with JSON key `full` and compares cases 8 and 4 directly. It requires identical target and routing counts, absolute differences at most `1e-9` for the two means and logit errors at most `1e-10` within each implementation pair. It reads the Chapter 6 JSON format, which includes `partial` and `max_abs_error`.
