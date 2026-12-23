# Chapter 7 · Router training and load-balancing losses

A router can send requests to every expert and still overload one of them. Start with eight requests you can count by hand, then train only the router of the saved decoder. Record the task loss separately so that a lower penalty cannot hide a worse prediction.

## Run the complete chapter

Keep the earlier chapter folders and their saved files in place. From the [companion root](../README_COMPANION_CODE.md) in a Conda shell, run

```bash
bash setup_env.sh
conda activate moefs
python tools/run_chapter.py 7 --output-dir runs/router-study
```

Choose an unused destination or omit `--output-dir` to create a timestamped directory under `runs/ch07/`. Open `summary.json` first. Each stage has a separate log. If a stage fails, later stages do not run.

| File or folder inside the run | What it contains |
|---|---|
| `experiments/training.csv` | The independent router calculation with explicit derivatives. The audit checks all 128 trainable coordinates with centered differences at the initial state. |
| `experiments/shift.csv` and `experiments/switch.csv` | A 65-point common-shift sweep and the per-target trace for the balancing run's eleventh update. |
| `training.csv` | The PyTorch run with packed experts and automatic differentiation. |
| `compare_reference.log` | The fresh arithmetic history compared with the saved arithmetic history. |
| `compare_training.log` | The arithmetic and PyTorch histories compared across all 126 records. |
| `plots/` and `pytorch_plots/` | Vector PDFs from the two histories. Both use the same independent shift sweep. |

## Work through the six programs

From `ch07/01_main-chapter-code/`, run each program with Python. The final script needs a fresh output filename.

| Section | Command | What to check |
|---|---|---|
| 7.1 | `python step_01_demand.py` | One pair repeated four times yields counts 4, 4, 0, 0. Rotating the same row gives two requests per expert. Count before admission, then inspect the rejected requests. |
| 7.2 | `python step_02_auxiliary.py` | The repeated pair gives 1.5. The rotating and all-tied examples both give 1. Compare their counts and the gradients. |
| 7.3 | `python step_03_objective.py` | Only 128 router parameters are trainable. The training wrapper obtains the actual projection logits in the same call that makes the predictions. Calling the decoder directly still returns vocabulary logits. |
| 7.4 | `python step_04_zloss.py` | Subtracting the logarithm of eight from every example logit leaves the full softmax unchanged and moves the first selected gate from 6/11 to 5/8. |
| 7.5 | `python step_05_update.py` | Check both snapshots and the router's change after one step of plain SGD. All recorded metrics are ordinary numbers. |
| 7.6 | `python step_06_compare.py --output training.csv` | Each objective starts at the same weights. Each split contributes a row at initialization and after each of 20 updates. |

Run `python -m pytest -q tests` in the same directory for the tensor and training checks. To isolate Exercise 7.7, run `python -m pytest -q tests/test_practice.py -k test_07_07`. That exercise follows a rejected score through the surviving gate's denominator.

## Reproduce the calculations and figures separately

Return to the companion root. The following commands use the standard library in Python 3.12 or later. The experiments program creates its destination. Choose new paths for each run.

```bash
python ch07/01_main-chapter-code/check_math.py
python ch07/01_main-chapter-code/exercise_solutions.py
python ch07/01_main-chapter-code/experiments.py --output runs/arithmetic
python tools/audit_training.py --check --output runs/arithmetic/training.csv
python tools/compare_training.py reference/ch07/training.csv runs/arithmetic/training.csv
```

Append a section number from 1 to 6 to `check_math.py` to run one calculation. To draw the figures with Matplotlib, use `python tools/plot_ch07.py runs/arithmetic runs/charts`.

If you ran Section 7.6 manually and used `training.csv` in the code directory above, compare that result with the saved calculation and plot it from the companion root.

```bash
python tools/compare_training.py reference/ch07/training.csv ch07/01_main-chapter-code/training.csv
python tools/plot_ch07.py reference/ch07 runs/tensor-charts --training ch07/01_main-chapter-code/training.csv
```

Read the [measurement guide](../reference/ch07/README.md) before changing a coefficient, quota or input batch. Those changes define a different experiment. A numerical comparison against the original trajectory then no longer tests implementation agreement.
