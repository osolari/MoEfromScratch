# How to read the Chapter 12 records

Each file holds one JSON object. Use the [Chapter 12 guide](../../ch12/README.md) to reproduce the run. All models start from the [Chapter 11 Bias checkpoints](../ch11/README.md) except the separate training replay, which starts at initialization.

| File | Contents |
|---|---|
| `study.json` | Seed 17 prompts, prediction traces, deliberate cache errors, group sizes, parameter counts, memory estimates and simulated placements |
| `replay.json` | Five checks against full Chapter 11 windows and one replay of all 48 training updates |
| `timings.json` | Runtime metadata, 66 paired clock readings and six summaries |

## Read one prediction in `study.json`

Each prompt has nine characters including the final space. Index `events` by emission step, starting at zero. Each event stores the final input row’s results for all 16 sequences in validation order. Its `n` is the current window length, so the last input position is `n - 1`. Its `work` counts input rows processed per sequence for that emission. The six values are `[9, 1, 1, 1, 12, 12]`. A full window shifts before each of the last two emissions.

At step 2, read `events[2].routes[0]`. Sequence 0 has just processed `o`. It requests `ids = [2, 0]` in that order. The two `gates` follow the same order and sum to one before admission. Only expert 2 appears in `served`. Its gate stays near 0.517. The four `used` counts after admission are `[6, 6, 5, 4]` in expert order. In the same event, `chosen[0]` indexes the first maximum among the 29 values in `logits[0]`. Decode the ID with `ABC` in Chapter 11’s `step_02_data.py`.

The `bias` key `"1"` identifies the routed block. The offsets modify selection only. The `faults` entries replay the same input characters after clearing counters at steps 1, 2 or 3 or evicting just the oldest cache row at step 4. Each starts from the correct history for that step. Counts beginning with `changed_` count sequences. In particular, `changed_logits` counts rows with maximum absolute error above `1e-12`. At step 3, resetting the counters changes 11 logit rows and leaves every greedy character unchanged.

## Recover the size and placement figures

- `profiles` covers the first 1, 4 or 16 prompts and the first four emissions. Here `served` is a table of admitted row counts by step and expert. Entry `histogram[k]` counts groups of size `k`, including empty groups. Each histogram sums to 16.
- `weights` gives `[stored, selected, touched]` counts and matrix multiply–accumulates at length 11 for `m` admitted experts. `designs` gives `[stored, selected]` for three model configurations.
- `memory` gives `[weight bytes, cache bytes]` at length 12 for batch sizes 1 through 32. The plot scales the second count by `9/12` for the shorter window. The estimate assumes two bytes per scalar and excludes counters, selection offsets and runtime buffers.
- `placements` assigns the two IDs in `local` to device A and the other two to B. Even sequence indices start on A. Case `four` uses the first four prompts at position 10. Case `sixteen` sums the first four emissions for 16 prompts. The dispatch `matrix` has source rows and destination columns. Its column totals give `work`. The larger total is `peak`. Multiply the off-diagonal sum by 64 for `bytes`, allowing a 32-byte vector each way and excluding metadata.

## Verify the replay and clock readings

In `replay.json`, each `crosscheck` compares 96 decisions and 2,784 logits at one seed. The saved `texts` include each nine-character prompt and six emitted characters. The separate `train` record checks weights and selection offsets after 48 updates and gives the first prompt’s four-character completion with its prefix.

In `timings.json`, each case fixes the batch size and the number of characters emitted per sequence. Two warmup pairs precede 11 recorded pairs. The measured order alternates, beginning with replay first. Each `replay` and `cache` value measures a complete call to `generate` in nanoseconds. The four `summary` entries are, in order, the median replay time in milliseconds, median cache time in milliseconds, median of the eleven within-pair ratios `replay / cache`, and aggregate cached characters per second.

For the last entry, divide `batch × steps × 1e9` by the median cache time in nanoseconds. Compute each pair’s ratio before taking its median. The two individual medians cannot recover that statistic in general. The released readings describe one scalar CPU run. A new run can verify the arithmetic while producing different times.
