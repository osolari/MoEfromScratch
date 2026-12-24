# Chapter 4 · Top-1 routing and Switch-style dispatch

Start in the [companion root](../README_COMPANION_CODE.md). Keep the Chapter 2 and 3 directories alongside this one. The examples import their decoder, expert and router definitions. The final comparison loads `reference/ch02/weights.pt` and requires no new training.

```bash
bash setup_env.sh
conda activate moefs
python tools/run_chapter.py 4
```

The runner checks the environment and source files, runs the independent arithmetic and enumeration, executes the reader programs in separate processes, checks the exercise answers and invokes pytest. It writes `summary.json` and a log for each completed stage to `runs/ch04/<timestamp>/`. If a stage fails, read its log before interpreting any other output. For a custom location, pass a fresh directory with `--output-dir`.

## Follow one sequence through the layer

The six-row example uses the four Chapter 3 feature rows followed by `[2, 0]` and `[0, 2]` in one unpadded sequence. Row and expert IDs start at zero. The router picks the largest logit, favoring the smaller ID on ties. It multiplies the expert output by the winner’s probability from the full softmax. Dividing this probability by itself gives a separate unit-gate control with a zero local derivative through the gate.

Run the following commands from `ch04/01_main-chapter-code/`. Steps 5 and 6 require new output names on each run.

| Section | Command | What to inspect |
|---|---|---|
| 4.1 | `python step_01_top1.py` | Requests are `[0, 1, 2, 1, 0, 1]`. A losing logit can still change the winning probability. |
| 4.2 | `python step_02_buckets.py` | Expert 1 gets rows 1, 3 and 5 in that order. Expert 3 has an empty bucket. The inverse permutation restores all six original positions. |
| 4.3 | `python step_03_dispatch.py` | Three batched expert calls evaluate six rows. Compare the scattered outputs with the token loop, including the gate gathered for each row. |
| 4.4 | `python step_04_capacity.py` | At two slots per expert the first two requests for expert 1 win. Row 5 has a larger gate than row 1 and still arrives too late. |
| 4.5 | `python step_05_loads.py --output loads` | Check `loads/loads.csv` and `loads/loads.pdf`. The warning triggers only when the busiest expert receives more than twice the mean demand. Overflow can occur below that threshold. |
| 4.6 | `python step_06_decoder.py --output validation.json` | Compare the four losses, target counts and per-expert demand and admissions described below. |

The layer treats a flattened input as one routing group. Capacity is the ceiling of the capacity factor times the number of rows divided by the number of experts. Earlier requests have priority. A rejected request gets a zero FFN contribution and no retry. The decoder adds the residual once and still scores the next-character target. The adapter resets admission counts for every sequence, even when many sequences share an evaluation batch.

## Interpret the decoder comparison

Step 6 copies the last trained FFN into four independent experts. For input features `z`, the router logits are `[z[0], -z[0], z[1], -z[1]]`. The program compares all four configurations at initialization on the CPU in double precision.

| JSON key | Last branch | Purpose |
|---|---|---|
| `dense` | Original Chapter 2 FFN | Establish the reference loss. Routing counts are null. |
| `unit` | One copy with a gate of one and unlimited capacity | Check that the copied decoder recovers the dense loss within 1e-10 nats per target. |
| `retained` | One copy scaled by its full-softmax probability, unlimited capacity | Isolate the effect of changing the gate. |
| `capped` | Same probability, four places per expert per window | Isolate the effect of rejecting excess requests. |

The Chapter 2 split uses seed 17. Its 643 validation windows supply 16 predictions each. The evaluator sums cross-entropy over all 10,288 target occurrences and divides once, including the last partial batch. Overlapping windows count repeated occurrences. Each record includes `nll`, `targets`, `attempted`, `accepted` and `dropped`. For each routed configuration the attempted counts must sum to 10,288, and the accepted counts plus the number dropped must recover that same total. The three routed configurations should make the same requests because they receive the same inputs. These are implementation checks on copied weights. No optimizer step occurs.

## Reproduce the calculations and figures

From the companion root, the first three commands need only the Python standard library. The last two use Matplotlib. Choose new filenames to preserve previous results.

```bash
python ch04/01_main-chapter-code/check_math.py --csv my-loads.csv
python ch04/01_main-chapter-code/occupancy.py --csv my-occupancy.csv
python ch04/01_main-chapter-code/exercise_solutions.py
python tools/plot_ch04.py my-loads.csv my-loads.pdf
python tools/plot_occupancy.py my-occupancy.csv my-occupancy.pdf
```

To reproduce just one section, use e.g. `python ch04/01_main-chapter-code/check_math.py 4`. The [archived data](../reference/ch04/README.md) explain the synthetic logits and the uniform assignment experiment. The full runner saves `scalar.csv` and `occupancy.csv` from the independent calculations, then `plots/loads.csv` and `plots/loads.pdf` from the PyTorch load experiment.

From `ch04/01_main-chapter-code/`, run `python -m pytest -q tests` to check the tensor programs or `python -m pytest -q tests/test_practice.py -k test_04_09` for Exercise 4.9. The tests cover gradient agreement with a token loop, empty buckets, admission order, fixed-capacity prefix behavior, per-window quotas and full-target evaluation. Appendix A contains the worked answers.

## Validation status

The C019 build executed the scalar checks, exhaustive assignment enumeration and exercise calculations. Conda, PyTorch and pytest were unavailable on the build host. For current PyTorch checks, run `python tools/run_chapter.py 4` from `book/saim/` and inspect the new run summary. The C019 record covers the earlier arithmetic checks only. The arithmetic output of Section 4.6 describes the six-row example and the saved model dimensions. It contains no measured decoder loss.
