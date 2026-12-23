# Chapter 8 · Shared experts and fine-grained routed experts

A token can lose both routed requests and still receive a feedforward update. Build a shared expert, trace what reaches each token and then split the saved decoder’s final feedforward network into narrower pieces. One setting recovers the dense decoder. A second changes its predictions while leaving the request counts fixed.

## Run the whole chapter

Keep the other chapter folders and the saved weights beside this directory. In a Conda shell at the [companion root](../README_COMPANION_CODE.md), run

```bash
bash setup_env.sh
conda activate moefs
python tools/run_chapter.py 8 --output-dir runs/split
```

Choose an empty or new destination. Omitting `--output-dir` gives a timestamped folder under `runs/ch08/`. Look at `summary.json` and the first failed log if execution stops. A successful run produces the following files.

| Inside the run | What to inspect |
|---|---|
| `explicit_bank.log` | A second arithmetic calculation constructs all four expert matrices and scatters their answers by request ID. |
| `experiments/decoder.csv` | Independent calculation on 128 predictions, with a separate row for each position. |
| `experiments/sweep.csv` and `experiments/shuffle.csv` | Seventeen gate settings and a control that shuffles input categories within each window. |
| `compare_reference.log` | Fresh arithmetic checked against the saved per-target record. |
| `decoder.csv` | PyTorch measurements from the split decoder. |
| `pytest.log` and `compare_split.log` | Model tests and the comparison of the arithmetic and PyTorch records. |
| `plots/` and `pytorch_plots/` | Two sets of vector figures. Both reuse the arithmetic sweep and shuffle controls. They take the decoder rows from their respective runs. |

## Follow the six programs

Change to `ch08/01_main-chapter-code/` for the commands below. Run each with Python.

| Section | Program | Check |
|---|---|---|
| 8.1 | `step_01_shared.py` | Inspect the gradient of the sum of one row’s two outputs with respect to the shared down projection. All three rows contribute, including the row that could lose both routed requests. |
| 8.2 | `step_02_bank.py` | Double the number of experts and the fanout while halving each routed width. The router grows even when the number of expert weights stays fixed. |
| 8.3 | `step_03_layer.py` | Check the smoke and default branch sizes. Raising expert 2’s adjustment changes the IDs to [0, 2]. The gate for expert 0 is still computed from the original affinities. |
| 8.4 | `step_04_combine_paths.py` | Compare the state with both paths, either path and neither path. When both paths are removed, only the residual [2, 3] remains. |
| 8.5 | `step_05_usage.py` | Compare two assignment tables with the same four loads. The weighted total variation changes from 0.5 to zero. |
| 8.6 | `step_06_split_decoder.py --output decoder.csv` | For each target, compare the baseline, equal weighting, ordinary gates, three ablations and the exchanged expert functions. Use a fresh filename. |

Run `python -m pytest -q tests` from the same directory to check the model in isolation. Use `python check_math.py 4` to repeat the hand calculation for Section 8.4. Omit the section number to run all six arithmetic checks.

## Recreate the numerical evidence

Return to the companion root. The following commands use only the standard library in Python 3.12 or later. Choose fresh output paths.

```bash
python ch08/01_main-chapter-code/check_math.py
python ch08/01_main-chapter-code/exercise_solutions.py
python ch08/01_main-chapter-code/tests/check_explicit_bank.py
python ch08/01_main-chapter-code/experiments.py --output runs/split-arithmetic
python tools/compare_split.py reference/ch08/decoder.csv runs/split-arithmetic/decoder.csv
python -m unittest discover -s tools -p test_split.py -v
```

The last command includes simulations of runner success and failure. The PyTorch implementation is checked separately by the full chapter run. With Matplotlib installed, reproduce the figures with `python tools/plot_ch08.py runs/split-arithmetic runs/split-figures`.

If you ran Section 8.6 by hand, compare and plot the PyTorch data from the companion root with

```bash
python tools/compare_split.py reference/ch08/decoder.csv ch08/01_main-chapter-code/decoder.csv
python tools/plot_ch08.py reference/ch08 runs/split-tensor-figures --decoder ch08/01_main-chapter-code/decoder.csv
```

The [measurement guide](../reference/ch08/README.md) explains how to read the two gates, why equality holds in the reconstruction control and why a change in the sign of the loss gap matters.
