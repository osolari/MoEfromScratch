# Chapter 1 — From dense compute to conditional compute

Complete the [setup recipe](../README_COMPANION_CODE.md) first. The six `step_*.py` files are the main reading path. They are complete runnable source files, not code fragments that require reconstructing omitted functions. Read, type or inspect them in order. The manuscript shows consecutive source ranges with matching line numbers; `tools/sync_listings.py` verifies the copies used in LaTeX. All files run on CPU without datasets or checkpoints.

Run the following commands from the companion root (`book/saim/`). Keep the supplied `moefs_display.py` beside the six main files. It formats console values only.

```bash
cd ch01/01_main-chapter-code
python step_01_dense.py
python step_02_experts.py
python step_03_weighted.py
python step_04_trace.py
python step_05_config.py
python step_06_verify.py
python -m pytest -q tests
```

| Section | File | Builds on | Expected reference result |
|---|---|---|---|
| 1.1 | `step_01_dense.py` | PyTorch `Linear`, `ReLU`, `Sequential` | Four width-8 rows; hidden width 32; 512 weights; 2,048 projection MACs per batch; other rows unchanged after perturbation. |
| 1.2 | `step_02_experts.py` | Dense FFN, input fixture and cost function | IDs `[[0,2],[1,3],[0,1],[2,3]]`; E=4 and E=16 store 2,048 and 8,192 weights; 4,096 expert MACs per batch; identical output when only unused experts are added. |
| 1.3 | `step_03_weighted.py` | Expert constructor, fixed scores, selected-output tensor | New width-2 hand fixture; first output `[66/17,26/17]`; wrong broadcast `[72/17,24/17]`. |
| 1.4 | `step_04_trace.py` | Selection, gates, combination, fixture | IDs/gates `(4,2)`, branch `(1,4,2)`; residual first row `[100/17,43/17]`; reversed gate order rejected. |
| 1.5 | `step_05_config.py` | Static dimensions, no model allocation | Smoke: 1 MoE layer; default: 5 MoE layers; invalid K>E rejected. |
| 1.6 | `step_06_verify.py` | Trace and numerical reference | All four rows checked, error below 1e-12 in float64. |

The first two scripts use the same width-8 input fixture and weight initialization seed (2026). The third deliberately reduces the width and initializes the experts by hand; it keeps the score rows and reuses the *implementation*, not the previous weights. These examples use supplied scores, not a learned router. No training, hardware profiling or full language model is implemented here.

## Exercises

Modify a local copy of the code. For width scaling, change hidden width and corresponding expected counts in step 1. For the three summary exercises, compute the bank counts using `dense_ffn_cost`, run `trace_moe(..., k=1)` with an appropriate top-1 reference assertion, and pass `x.reshape(2,2,2)` into the local trace. Attempt the exercises before running:

```bash
python exercise_solutions.py
```

Twelve additional exercises are distributed through Sections 1.1–1.5. They cover width scaling, hand arithmetic, local gradients, router costs, expert loads, gate normalization, score rescaling, joint permutations, residuals, shared-expert accounting and selection-only bias. The `extended_exercises.py` functions contain their executable checks. All fifteen solutions are explained in the manuscript appendix. The reference console logs are included under `latex_book_skeleton/shared/outputs/ch01/` relative to the companion root (`book/saim/`). Restore the reference code before the next chapter.

## Supporting diagnostics and tests

The C001–C010 modules `cost_estimate.py`, `conditional_compute.py`, `tiny_routing_story.py`, and `chapter_contract.py` are retained as independent regression implementations; their `diagnose_*.py` scripts record observed tensor shapes and calls. They are not dependencies of the new six-step reader path. The tests compare the reader implementation with these modules, hand calculations and independent all-expert references, and verify exact expert call counts. Run the complete suite from the companion root (`book/saim/`) with `python tools/run_chapter.py 1`. It writes diagnostic JSON and logs to a fresh `runs/ch01/` directory. The C013 CPU reference passes 89 tests; see the cumulative checkpoint's `validation/C013/` for recorded evidence. The final audit adds checks for the Introduction's gradient identities and the inclusive bank-size accounting.
