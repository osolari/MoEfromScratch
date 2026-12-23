# Chapter 6 · Vectorized dispatch, capacity, and routing efficiency

Trace request 9 from a token to an expert and back. Then check whether grouping requests changes the predictions of the Chapter 5 decoder. You can start here with the supplied weights. Keep the earlier chapters and `reference/` alongside this directory.

## Run the whole chapter

From the [companion root](../README_COMPANION_CODE.md), set up the CPU environment once, then run Chapter 6.

```bash
bash setup_env.sh
conda activate moefs
python tools/run_chapter.py 6
```

The runner creates `runs/ch06/<timestamp>/`. Use `--output-dir runs/dispatch` to choose a new or empty directory. Check `summary.json` first. If a stage fails, open the corresponding log. On a successful run, `compare_dispatch.log` reports agreement between the independent calculations in `experiments/decoder.csv` and the PyTorch measurements in `decoder.json`.

## Follow one request

Run these commands in `ch06/01_main-chapter-code/`. Indices start at zero. Each of the two windows has three token positions. Each token requests two distinct experts.

| Section | Command | Checkpoint |
|---|---|---|
| 6.1 | `python step_01_requests.py` | Request 9 belongs to row 4, the middle position of window 1. Its second choice is expert 0 with weight 0.1. The window and expert together identify group 4. |
| 6.2 | `python step_02_groups.py` | Stable sorting places request 9 at position 6. It is first in its group, so its rank is 0. The inverse permutation maps 9 back to position 6. |
| 6.3 | `python step_03_pack.py` | At one place per expert per window, request 9 occupies flat slot 4. Request 8 loses its place to request 6. Eight requests fit into a tensor of shape `(2, 4, 1, 4)`. |
| 6.4 | `python step_04_combine.py` | Only request 9 contributes to row 4. Feature 1 is `7.31059e-02`. At two places, both requests fit and the feature rises to `1.38901e+00`. |
| 6.5 | `python step_05_check.py` | Compare the mask, outputs and derivatives for the token loop and packed computation. An asymmetric upstream vector gives different output coordinates different weights. |
| 6.6 | `python step_06_vectorized.py --output decoder.json` | Compare the Chapter 5 window loop with one batched call on 643 windows. Check all selected IDs, weights, admissions and output logits. Choose a fresh filename each time. |

Run `python -m pytest -q tests` in the same directory for the complete tensor suite. Use `python -m pytest -q tests/test_practice.py -k test_06_11` to isolate the effect of a rejected score on a surviving gate. The final two practice tests use the saved decoder and [reference records](../reference/ch06/README.md).

## Reproduce the figures and arithmetic

Return to the companion root. With Python 3.12 or later, the first four commands use only the standard library. Choose new output directories. The plot command uses Matplotlib.

```bash
python ch06/01_main-chapter-code/check_math.py
python ch06/01_main-chapter-code/exercise_solutions.py
python ch06/01_main-chapter-code/experiments.py --output runs/sweep
python tools/audit_frozen.py --csv runs/sweep/decoder.csv
python tools/plot_ch06.py runs/sweep runs/figures
```

For a single section, append its number to `check_math.py`. Section 6.5 checks 40 coordinates at each of two capacities with centered differences. Section 6.6 counts slots and multiply–accumulate operations. The separate decoder audit computes actual losses from the saved weights. The two plots are `capacity.pdf` and `decoder.pdf`.

If you ran step 6.6 separately with the filename above, compare its results with the new sweep from the companion root.

```bash
python tools/compare_dispatch.py runs/sweep/decoder.csv ch06/01_main-chapter-code/decoder.json
```

## What the checks establish

The decoder comparison is a forward evaluation of the saved Chapter 2 model with a fixed router and four identical copies of its last feedforward network. All 10,288 target occurrences count, including positions that receive only the residual. After the experts learn different functions, scaling one dense output by the surviving gate mass no longer reproduces their mixture.

Step 6.5 checks derivatives at fixed routing decisions. A zero gradient and an absent gradient can have different effects under weight decay. Exercise 6.12 demonstrates that distinction. No routed model is trained in this chapter. The operation counts describe projection work. To determine elapsed time, benchmark both implementations on the same hardware and inputs.
