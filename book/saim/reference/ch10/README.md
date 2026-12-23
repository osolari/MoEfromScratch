# Chapter 10 · Reading the full-model checks

The four files in this directory come from `ch10/01_main-chapter-code/experiments.py`. Its companion `reference_model.py` calculates each operation and its derivative in Python 3.12 or later using the standard library. Follow the [chapter guide](../../ch10/README.md) to regenerate them and compare the PyTorch model.

## What is fixed?

The two strings are `"ada sees "` and `"ben sees "`, each ending in a space. Each input consists of the first eight characters and each target sequence consists of the last eight. All 16 targets contribute to every mean loss, including those at positions whose routed requests both fail.

The two blocks use width 128, four heads, 64 learned positions and the Chapter 2 alphabet of 29 characters. The first feedforward layer has hidden width 512. The second is either another dense layer of that width or one shared expert of width 256 and four routed experts of width 128 with two choices per token. Each routed expert admits up to four positions from each window in chronological order. Gates use the original sigmoid affinities, normalized over both choices before quota checks.

Initialization starts with a fresh `random.Random(17)` for each run. Visit parameter names in sorted order. Fill each matrix in row-major order with `(2 * random() - 1) / sqrt(columns)`. Layer normalization starts with scale one and shift zero. This makes the two routed runs start from identical weights. The dense model has a different list of matrices. Use double precision and two steps of plain SGD with learning rate 0.02 on the same batch.

## Read `runs.csv`

The nine rows group three states under each of three variants. State 0 precedes optimization. State 2 follows both updates. The row at state 1 describes the model that produces the second gradient.

| Field | Interpretation |
|---|---|
| `run` | `dense` has no router. `aux` adds a load penalty. `bias` adjusts only the scores used for choosing experts, after each optimizer step. |
| `step` | Completed updates. Each record precedes any further update. |
| `lm` | Mean next-character negative log likelihood in nats per target. |
| `aux` | In `aux`, four times the dot product of request fractions and mean full-router softmax probabilities. Zero in the other runs. |
| `total` | `lm` plus 0.1 times the recorded `aux`. |
| `dropped` | Rejected requests among the 32 submitted to the routed block. Zero for the dense control. |
| `m0`–`m3` | Per-expert request counts before admission, pooled over the two windows. The dense control has four zeros. |
| `b0`–`b3` | Ranking adjustments used for this row. Only `bias` changes these values. |

In the bias run, the first request counts are [10, 14, 3, 5]. The target is eight per expert. Decrease the first two adjustments by 0.01 and increase the other two by 0.01. At state 1, two counts equal eight, so only the other two adjustments move. The three final task losses all come from the training batch. They cannot establish which method generalizes best.

## Read `checks.json`

For each update, `norms` contains a gradient norm per named parameter. The record also gives the token and target IDs, the final selected pairs, and the admitted IDs per token. `final_ids` follows selection order. `final_served` lists surviving IDs in increasing order. Compare membership when checking admissions.

The standard-library calculation saves a temporary checkpoint and rebuilds the model. `exact_reload` records exact agreement of its states, logits and routing records. The greedy continuation of `"ada "` gives `"ada ssss"` after four more characters. The PyTorch example uses its own checkpoint format and its own reload check.

## Read `causality.csv` and `work.csv`

Both sweeps use the final bias model. In the causality check, increase every input ID from position four onward by one modulo 29. The `maximum` at each position is the largest absolute logit change over both windows and all vocabulary entries. The correct implementation has zero change at positions 0 through 3. The negative controls remove the attention mask (`lookahead`) or reverse admission order (`last_first`). Each lets later tokens change earlier predictions.

The capacity check changes one quota at a time while keeping parameters and biases fixed. Only the final block is routed, so all ten configurations have the same selected IDs. At capacity four the dispatch buffer has 32 slots, 24 admitted requests and eight empty slots. At capacity seven all 32 requests succeed. The training loss need not decrease as more requests succeed. Slot counts describe the padded implementation and do not measure elapsed time.
