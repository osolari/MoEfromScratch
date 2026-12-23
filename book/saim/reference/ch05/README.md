# Chapter 5 · Routing comparisons and figure data

The three records in this directory come from Python standard-library calculations. The [chapter guide](../../ch05/README.md) gives commands to reproduce them. The decoder program writes its measurements separately to `decoder.json` when run with PyTorch.

## Top-1 and top-2 comparisons

`check_math.py --json` generates `comparison.json`. The `worked` set contains the four supplied rows of scores, represented in hundredths. The `sampled` set uses `random.Random(17)` to draw 16 rows of four integers uniformly from 1 through 99. Both routing modes use the same rows in the same order. Each set has four records, one for each combination of K equal to 1 or 2 and capacity equal to N/4 or N/2. N denotes the number of rows. To hold total capacity constant, compare records with the same `c`. To hold slots per request constant, compare top-1 at N/4 with top-2 at N/2.

| Field | Definition |
|---|---|
| `k` | Requested experts per token. |
| `c` | Available slots per expert in the group. |
| `loads` | Requests before capacity, in expert ID order. Their sum is N times K. |
| `dropped` | Requests in excess of capacity, summed over experts. |
| `partial` | Tokens with at least one accepted request and at least one rejection. |
| `empty` | Tokens with no accepted request. |
| `entropy` | Entropy of the request fractions over the four experts in nats, using natural logarithms and omitting zero fractions. |
| `lost` | Sum of rejected gate weights divided by N. Each token starts with total gate weight one. |
| `peak` | Mean over tokens of the largest selected weight before applying capacity. |

For K equal to 2, `dropped` must equal `partial + 2 * empty`. One rejected request can remove a small or a large weight. For instance, at two slots the worked example loses a gate of 0.70, so `lost` is 0.70/4 = 0.175.

## Arrival order

`experiments.py` writes `orders.csv` with all 24 permutations at each capacity `c` equal to 1 or 2. The `order` column is a four-character string of original token IDs. Keep the leading zero when reading it. The remaining columns `dropped`, `partial`, `empty` and `lost` use the definitions above. Reordering keeps the expert counts fixed and changes which requests arrive first.

The left panel of `orders.pdf` counts how many orders leave one or two tokens empty at capacity one. The right panel counts orders by lost gate mass at capacity two. All 24 orders in that panel reject one request. Depending on which row arrives last at expert 1, the loss of gate mass is 12.75%, 17.5% or 20%.

## Common shift of two logits

`shift.csv` contains 97 values of `t` from −12 to 12 in increments of 0.25. The two logits are `t` and `t − 1`. The `sigmoid_gate` column gives the first sigmoid divided by the sum of both sigmoids. The `softmax_gate` column gives the first softmax probability of the raw logit pair. The gap stays at one, so the softmax gate is constant while the normalized sigmoid gate changes.

The `slope` column gives the derivative of the normalized sigmoid gate with respect to the common shift. The program checks it using centered differences at step 1e−4 with absolute error below 1e−9. The two panels of `shift.pdf` show the gate and its derivative. Run `python tools/plot_ch05.py reference/ch05 plots` from the companion root to draw both PDFs from the archived CSV files.
