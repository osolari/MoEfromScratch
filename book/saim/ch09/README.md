# Chapter 9 · Auxiliary-loss-free load balancing

If a router repeatedly sends too much work to one expert, when should it change its choices? Read one bias vector throughout a training batch. Finish the optimizer step and then adjust the vector using all requested IDs. Check whether fewer rejections improve predictions.

## Run the chapter

Extract the complete companion archive. Keep the Chapter 2 checkpoint and earlier programs in place. In a Conda shell at the [companion root](../README_COMPANION_CODE.md), run

```bash
bash setup_env.sh
conda activate moefs
python tools/run_chapter.py 9 --output-dir runs/feedback
```

Choose a fresh or empty directory. Without `--output-dir`, the runner chooses a new folder under `runs/ch09/`. The runner uses separate processes and one CPU thread. Look at `summary.json` and the log for the first failed step if it stops.

| Output inside the run | What to check |
|---|---|
| `experiments/runs.csv` | Independent scalar calculation, including validation after each training update. |
| `experiments/rates.csv` and `experiments/thresholds.csv` | Six feedback rates and a small exact-arithmetic example of changing expert selection. |
| `compare_reference.log` | Agreement between the regenerated scalar trajectory and the saved one. |
| `runs.csv` | All 126 PyTorch measurements on the same two panels. |
| `step_06_resume.log` | A two-part training run must reproduce the uninterrupted one. Resetting only the final bias must change the predictions. |
| `pytest.log` and `compare_balance.log` | Tests and comparison of the scalar and PyTorch trajectories. |
| `plots/` and `pytorch_plots/` | Two sets of vector plots. The comparison and feedback plots use their respective trajectories. Both sets reuse the scalar threshold and rate sweeps. |

## Run one section at a time

Change to `ch09/01_main-chapter-code/`. Prefix each command below with `python`.

| Section | Program | Check |
|---|---|---|
| 9.1 | `step_01_cost.py` | One shared scalar gives two competing gradients. The local task slope is supplied for this example. |
| 9.2 | `step_02_state.py` | A step on the squared norm of the router matrix changes its weights. The bias keeps its values and receives no gradient. |
| 9.3 | `step_03_ranking.py` | For adjustments of 0.12 and 0.14 the selected IDs stay [2, 1] and the gates stay [4/9, 5/9]. |
| 9.4 | `step_04_feedback.py` | A twelve-row example tests the sign of each update. Two identical rows illustrate a cycle hidden by pooled counts. |
| 9.5 | `step_05_compare.py --output runs.csv` | Train a fresh copy of the same router under each policy. Save the full record in a new file. |
| 9.6 | `step_06_resume.py` | Save the state after 10 updates in memory. Restore it in a fresh model and compare the records, model tensors and validation logits through step 20. |

Run `python -m pytest -q tests` in the same folder for model tests, including 15 exercises. The restart example uses deterministic CPU operations, plain SGD without momentum, and two fixed batches. Other optimizers, sampled data or stochastic layers can require additional saved state.

## Reconstruct the numerical examples separately

From the companion root, run the following with Python 3.12 or later. The arithmetic uses only the standard library. Choose a new output directory.

```bash
python ch09/01_main-chapter-code/check_math.py
python ch09/01_main-chapter-code/exercise_solutions.py
python ch09/01_main-chapter-code/experiments.py --output runs/feedback-arithmetic
python tools/compare_balance.py reference/ch09/runs.csv runs/feedback-arithmetic/runs.csv
```

Pass an integer from 1 to 6 to `check_math.py` to select one section. Use `python tools/plot_ch09.py runs/feedback-arithmetic runs/feedback-plots` with Matplotlib to rebuild the four charts. To compare the PyTorch file from Section 9.5, run

```bash
python tools/compare_balance.py reference/ch09/runs.csv ch09/01_main-chapter-code/runs.csv
python tools/plot_ch09.py reference/ch09 runs/feedback-tensor-plots --runs ch09/01_main-chapter-code/runs.csv
```

The [measurement guide](../reference/ch09/README.md) explains the timing of the two updates and what can be concluded from the comparison.
