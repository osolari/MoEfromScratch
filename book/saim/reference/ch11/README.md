# How to read the Chapter 11 records

These are scalar evaluations in double precision. Reproduce them using the [Chapter 11 guide](../../ch11/README.md). Each JSONL file contains one JSON object per line. Counts and IDs are integers. Never round a number before comparing it or computing a paired difference.

| File | Contents |
|---|---|
| `manifest.json` | All model variants, width, seeds, quota, step sizes and shuffle settings |
| `train.bin`, `valid.bin` | 48 and 16 consecutive 13-byte rows. Each byte indexes the alphabet in `step_02_data.py`. |
| `runs.jsonl` | 1,680 pre-update training rows and 175 validation rows. The key is `(seed, arm, split, step)`. |
| `probes.jsonl` | 60 validation traces for six routed models at steps 0 and 48. The key is `(seed, arm, step)`. |
| `capacity.jsonl` | 20 validation evaluations at step 48 using the five frozen Bias models and quotas 3, 6, 9 and 12 |
| `states/*.json.gz` | 35 final states with configuration, seed, update count, all named weights and selection biases |

## Timing and units

A training row at step `a` uses the parameters after `a` updates. Its gradient and request counts produce update `a+1`. The largest training step index is 47. Score validation at 0, 12, 24, 36 and 48. Evaluation never changes a parameter or bias. At a shared step, the validation row precedes training. The extra sweep is stored separately.

`targets` counts 48 training or 192 validation positions. `lm` is the mean negative log probability in nats. `aux` holds the unscaled balancing term for Aux and zero elsewhere. `total` is `lm + 0.1*aux`. Restrict cross-model predictions to `lm`.

For a routed model, `counts` and `peak` describe requests before admission. `entropy` is Shannon entropy of request shares divided by log(4). Divide `rejected` by requests to get `drop` and `empty` by positions to get `uncovered`. Sum rejected gates and divide by positions to get `lost`. The `bias` vector is the one the model used on this pass. Dense records omit these fields.

Probe `ids` and `gates` have the same request order. `served` contains admitted expert IDs. Flat index `12*i+t` selects position `t` of validation row `i`. Reset expert slots at each row. At `t=8` the input is a space and the target is the first noun letter. At `t=9` that letter is already visible.

## Replaying a state

`positions.py` restores the parameter matrices, converts integer keys serialized as JSON strings back to block indices, and scores the same validation rows. The compressed file bytes can depend on the system compression library. Compare the decoded values using `tools/compare_study.py`.
