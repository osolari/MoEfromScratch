# C032 Study D · Last feedforward layer on one CPU thread

Frozen before the pilot on 24 December 2026 UTC. The design follows [report 06](../../C030/C030_06_EXPERIMENTAL_REVIEW_AND_PLAN.md) and [the master plan](../../C030/C030_10_MASTER_IMPROVEMENT_PLAN.md).

## Primary comparison

At Shared, batch 4, quota 6, during inference, compare grouped time divided by padded time within each timed block. Report the median of these ratios per launch and the median of the three launch medians. A ratio below one favors grouping. Report every other cell descriptively, including slower methods. No timing outliers are removed. Quantiles at 10%, 50% and 90% use linear interpolation within each launch. Process launches characterize timing variation on this machine. No interval over data or hardware is intended.

## Inputs and boundaries

Load the original seed 17, update 48 checkpoints retained by C031. Use Dense, One, Two, Thin and Shared. Aux and Bias repeat Shared's shape. Check the split files against the 48/16 document split. Compute normalized inputs once per arm from its own 16 validation rows and reuse the leading 1, 4 or 16 in file order, 12 positions each. Reuse one fixed float64 upstream tensor for all methods of a cell, generated with a CPU generator seeded 303 for each shape. Quotas 3, 6 and 12 apply independently to each sequence and expert. No weights or biases change.

Time one complete last feedforward call including routing, quota decisions, packing, expert projections, weighting, combination and the shared branch where present. Exclude earlier layers, residual add, loss, gradient reset, optimizer, input generation and validation. Inference disables autograd. The separate forward and backward measurement includes graph construction and a vector-Jacobian product through the input and all last-layer parameters. Clear gradients to None outside the timer before each call.

- Padded uses the book's capacity slots and batched expert products.
- Grouped gathers only admitted rows by expert across sequences after per-sequence admission. Skip experts with no accepted rows.
- All evaluates each routed expert on every row, then retains only admitted outputs with their original gates.
- Dense runs once per batch size and mode in each block.

Check IDs and gates against the archived scalar trace and admissions against independent chronological counters. At quota six require the archived admissions too. Compare every implementation with the book layer, including all input and parameter derivatives, at absolute tolerance 1e-10. Permit missing gradients only in unused expert branches. Verify the full 39 cells again in each fresh process, covering a random cell drawn with seed 307. Stop on any mismatch, missing or repeated key, nonfinite value, failed check or process peak RSS reaching 2 GB.

## Timing and records

Use one thread for PyTorch and its numerical libraries. After equivalence passes, run a separate pilot with order seed 300, two warmups and three measured blocks per cell and mode. If it passes, launch three fresh processes in succession with order seeds 304, 305 and 306. Shuffle the cell and mode order once in each process and shuffle implementations within each block. Run 10 warmup blocks then 51 timed blocks per cell and mode. Record individual elapsed nanoseconds via perf_counter_ns, including warmups tagged separately. The 222 calls per block yield 11,322 measured calls per launch. The pilot and warmups never enter the estimates.

Record total forward projection MACs per call, including router and shared projections. Useful MACs count accepted rows. Issued MACs count actual projected rows including padding or evaluation of all experts. Cold weight bytes count distinct trainable weights read in the forward call assuming no reuse across calls. Packed activation bytes count written routed input and output buffers at width 16. All reuses the input and stacks four expert outputs. Exclude indices, gather scratch, hidden intermediates, stacked weights, backward state and allocator overhead. These counts model logical payloads. They do not measure memory traffic. Plot time against accepted requests divided by total requests, separated by batch size, method, shape and mode.

The measured scope is these eager PyTorch implementations on this CPU. Shared service levels, accepted work and issued work can disagree about speed. No distributed or accelerator measurement is planned.
