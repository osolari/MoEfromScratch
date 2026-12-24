# Chapter 5 · Top-2 routing and weighted expert combination

Start in the [companion root](../README_COMPANION_CODE.md). Keep the earlier chapters, the shared tools and `reference/ch02/weights.pt` in place. The examples import the existing model definitions and the final program reads the saved dense weights. You can run Chapter 5 directly after installation.

```bash
bash setup_env.sh
conda activate moefs
python tools/run_chapter.py 5
```

The runner checks the environment and printed source, executes the independent calculations, draws both plots and runs the six reader programs, exercise checks and PyTorch tests. It writes a separate log for each stage and a `summary.json` under `runs/ch05/<timestamp>/`. To choose the destination, pass `--output-dir` with a new or empty directory. If a stage fails, its log records where the run stopped.

## Follow a pair of requests

The first four programs use supplied scores. Row and expert IDs begin at zero. Each row selects distinct expert IDs in descending score order, breaking ties by smaller ID. Each gate is the expert’s score divided by the sum over the selected IDs. A request that exceeds capacity loses its contribution. Its partner keeps its original gate. If both requests fail, the FFN branch returns zero for that row and the decoder retains the residual.

Run the following commands from `ch05/01_main-chapter-code/`. Use new output filenames for steps 4 and 6 each time.

| Section | Command | What to check |
|---|---|---|
| 5.1 | `python step_01_paths.py` | Row 0 selects experts 1 and 3. Moving from one request to two per row changes the load vector from `[1, 3, 0, 0]` to `[1, 3, 2, 2]`. |
| 5.2 | `python step_02_gates.py` | The two gates for row 0 are 0.8 and 0.2. Multiplying both selected scores by the same positive factor leaves the mixture unchanged. |
| 5.3 | `python step_03_combine.py` | Compare grouped addition against the token loop. With two slots per expert, row 3 loses expert 1 and keeps expert 3 at weight 0.30. With one slot, rows 2 and 3 lose both paths. |
| 5.4 | `python step_04_compare.py --output comparison.json` | Compare both choices of K at each capacity. For the worked top-2 case, two slots per expert give one rejected request, one partially served token and no empty tokens. |
| 5.5 | `python step_05_stable.py` | Select on logits and apply softmax to their log-sigmoids. The logits −1000 and −1001 retain a meaningful ratio even when both direct sigmoid values round to zero. |
| 5.6 | `python step_06_layer.py --output decoder.json` | The small projection from Chapter 3 routes row 0 to experts 0 and 2. The decoder experiment then uses a separate projection and copied FFNs. |

The top-1 control in step 4 uses the same normalization as top-2. Its single selected gate equals one. This differs from the full-bank probability retained in Chapter 4.

## Interpret the decoder comparison

At initialization, the last dense FFN has four independent copies with identical weights. For branch input `z` the fixed router logits are `[z[0], -z[0], z[1], -z[1]]`. A separate quota applies to every length-16 window. Each expert admits requests in increasing position order. The original Chapter 2 checkpoint remains unchanged.

| Key in `decoder.json` | Per-expert capacity | Interpretation |
|---|---:|---|
| `full` | Unlimited | With both paths admitted, the two weights sum to one. The program checks every output logit against the dense decoder with absolute tolerance 1e−10. |
| `8` | 8 | The four experts offer 32 slots for 32 requests per window. Concentrated demand can still cause overflow. |
| `4` | 4 | There are 16 slots for 32 requests. At least half the requests must fail. The number of tokens losing both paths depends on their order and expert choices. |

The program verifies that all three cases request the same expert IDs. The `nll` field is the mean negative log likelihood in nats per target. All 643 validation windows contribute 16 targets each, including targets for rows with no accepted path. The `targets` field therefore counts 10,288 occurrences. The `dropped` field counts rejected requests, `empty` counts positions with neither path and `lost` averages rejected gate mass over positions. Overlapping windows count repeated occurrences.

## Reproduce the independent calculations

From the companion root, choose fresh output names and run the following commands. Only the final command requires Matplotlib.

```bash
python ch05/01_main-chapter-code/check_math.py --json scalar.json
python ch05/01_main-chapter-code/experiments.py --output experiments
python ch05/01_main-chapter-code/exercise_solutions.py
python tools/plot_ch05.py experiments plots
```

To repeat one section, use a number from 1 to 6, for example `python ch05/01_main-chapter-code/check_math.py 4`. The [reference data guide](../reference/ch05/README.md) explains the denominators and files. In a complete run, `scalar.json` holds the arithmetic comparison and `comparison.json` holds the PyTorch comparison. The runner saves `orders.csv` and `shift.csv` under `experiments/` and renders `orders.pdf` and `shift.pdf` under `plots/`.

For focused PyTorch checks, run `python -m pytest -q tests` from `ch05/01_main-chapter-code/`. To isolate Exercise 5.8, use `python -m pytest -q tests/test_practice.py -k test_05_08`. The tests check derivatives, grouped execution, rejected paths, numerical stability, capacity boundaries, decoder causality and the evaluation denominator.

## Check the loss values in Table 5.6

The runner checks all eight routing records in the two fresh JSON files. It also compares all three cases in `decoder.json` against `reference/ch06/decoder.csv`. Open `compare_paths.log` for the absolute errors. Counts must agree exactly, with tolerances of 1e−13 for routing metrics and 1e−9 for mean loss and lost mass. To repeat this check, run `python tools/compare_paths.py runs/ch05/NAME` from the companion root, replacing `NAME` with your run directory. Use `--oracle runs/ch06/NAME/experiments/decoder.csv` to compare with a fresh Chapter 6 calculation.

The original C020 records cover the scalar examples, exercises and plots. C021 adds an independent double-precision evaluation of the saved decoder. Run `python tools/audit_frozen.py` from the companion root with Python 3.12 or later. This calculation uses the standard library and evaluates copied FFNs by scaling the dense branch with the surviving gate mass. It also evaluates the accepted requests separately at the three capacities in Table 5.6.

The [complete sweep](../reference/ch06/README.md) uses case 16 for unlimited admission. At most one request per position can reach a particular expert in a 16-position window. The audit prints mean losses of `3.0195930e-01`, `3.1611757e-01` and `3.7200206e-01` for capacities 16, 8 and 4. To compare your PyTorch run, read the corresponding `nll` values under `full`, `8` and `4` in your Chapter 5 `decoder.json`. Chapter 6 adds a direct test of the batched implementation against this window loop.
