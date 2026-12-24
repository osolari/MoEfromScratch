# MoE Models from Scratch · Companion code for Chapters 1–12

Start with four tokens and a weighted sum. By Chapter 6 you can route two requests per token, pack many windows into a single batch and check every prediction against a simpler implementation. In Chapter 7 you train the router and track the effect on prediction loss and expert demand. In Chapter 8 you split the saved decoder’s final feedforward network into a shared path and a bank of narrower routed experts. In Chapter 9 you let demand from the last training batch influence the next selection. Compare the resulting predictions and queue lengths with those from task-only training and training with an auxiliary loss. In Chapter 10 you assemble the complete decoder, update all trainable weights and reload a saved model to generate text. Chapter 11 compares seven variants at five initializations on held-out sentences. Chapter 12 uses the saved weights to generate text, batch routed rows and measure the effect of reusing attention keys and values. The examples run on CPU. All data generation and model evaluation work offline after setup. The archive includes the dense checkpoint.

## Set up once

In a Conda shell on Linux or macOS, change to the directory containing `setup_env.sh`, `requirements.txt` and `tools/`. From the repository root, use `cd book/saim`. Keep this folder inside the repository so its installer can call the root setup script. Initial setup needs access to the package repositories.

```bash
bash setup_env.sh
conda activate moefs
python tools/run_chapter.py 1
```

The installer creates `moefs` with Python 3.12 and pip. It installs PyTorch 2.12.0, pytest 9.0.3, NumPy 2.4.4 and the plotting dependencies. Linux uses the PyTorch CPU wheel index. On macOS pip selects the default wheel. The tensor examples use PyTorch. The scalar studies in Chapters 11 and 12 use only the Python standard library. NumPy is installed automatically for plotting. You can leave your other environments unchanged.

On a second run the installer can update packages in an existing `moefs` with Python 3.12. It checks for a valid Conda environment and a compatible interpreter first. A successful setup ends with `pip check` and a small CPU forward and backward pass. To run a chapter without activating the environment in your shell, use `conda run -n moefs python tools/run_chapter.py 10`.

## Choose a chapter

Run the command for the chapter you want from the companion root. Chapters 3–9 use the supplied Chapter 2 weights and can run directly after installation. Chapters 10 and 11 start from new weights. Chapter 12 reads five saved Chapter 11 checkpoints. Keep the earlier chapter directories in place because later programs import their definitions.

| Guide | Command | What to follow |
|---|---|---|
| [1 · Conditional compute](ch01/README.md) | `python tools/run_chapter.py 1` | Trace four tokens through selection, expert evaluation and a weighted sum. |
| [2 · Dense decoder](ch02/README.md) | `python tools/run_chapter.py 2` | Train a 23,168-parameter character decoder on a locally generated corpus. |
| [3 · First MoE layer](ch03/README.md) | `python tools/run_chapter.py 3` | Replace the final feedforward network with expert copies and inspect router gradients. |
| [4 · Top-1 routing](ch04/README.md) | `python tools/run_chapter.py 4` | Keep the winning expert’s full-bank softmax probability and limit its workload. |
| [5 · Top-2 routing](ch05/README.md) | `python tools/run_chapter.py 5` | Normalize selected scores before admission and trace the effect of losing one path. |
| [6 · Vectorized dispatch](ch06/README.md) | `python tools/run_chapter.py 6` | Pack requests by window and expert, compare derivatives with a loop and evaluate the saved decoder. |
| [7 · Router training](ch07/README.md) | `python tools/run_chapter.py 7` | Train a 128-parameter router with three objectives. Compare predictions, demand and capacity failures at the same state. |
| [8 · Shared and routed experts](ch08/README.md) | `python tools/run_chapter.py 8` | Recover the dense decoder with equal gates. Exchange the expert functions at fixed assignments and measure the change in loss on the same 128 predictions. |
| [9 · Balancing with router bias](ch09/README.md) | `python tools/run_chapter.py 9` | Compare three training methods. Restore the bias at state 10, replay through state 20 and measure what changes when the bias is lost. |
| [10 · MiniDeepSeekMoE](ch10/README.md) | `python tools/run_chapter.py 10` | Train three configurations for two steps, test causality and use a restored checkpoint to generate four more characters. |
| [11 · Controlled comparisons](ch11/README.md) | `python tools/run_chapter.py 11` | Repeat the 35 training runs, evaluate saved weights, measure overlap and repeat with PyTorch. |
| [12 · Inference and scaling](ch12/README.md) | `python tools/run_chapter.py 12` | Compare greedy predictions, simulate expert placement, measure CPU time and check all 29 logits. |

Each runner checks the environment and printed source, executes the chapter programs and exercises, then runs the chapter tests. Look in `runs/ch10/<timestamp>/` for Chapter 10, or the corresponding folder for another chapter. Read `summary.json` and the first failing log if a run stops. To choose the destination, add `--output-dir` followed by a new or empty directory. Chapters 6–12 compare the PyTorch measurements with independent arithmetic. Chapters 7 and 8 each generate three vector figures from the recorded data. Chapter 9 adds a fourth plot showing sensitivity to the bias step size. The three Chapter 10 plots cover training loss, causality and unused capacity. Chapter 11 generates four plots from training, validation, expert choices and a quota sweep. Chapter 12 checks the incremental decoder against the complete prefix, simulates device traffic and generates four plots including measured CPU times.

To work section by section, open the chapter’s `01_main-chapter-code/` directory. Read the six `step_*.py` programs in order and use the commands in the chapter guide. From that directory, `python -m pytest -q tests` runs the chapter tests alone. Keep the supplied `moefs_display.py` beside the programs. Start a fresh Python process when switching chapters. Several chapters reuse module names, so an existing notebook kernel can keep an earlier decoder in memory. Restart the kernel before importing the next chapter.

## Reproduce the measured losses without training

From the companion root, run these commands with Python 3.12 or later. They use only the standard library.

```bash
python tools/window_overlap.py
python tools/audit_frozen.py
python tools/top1_audit.py --json
python tools/quota_change.py --json
python tools/check_examples.py
```

The first check finds 411 of 643 validation windows in the training pool. The second evaluates the original Chapter 2 weights and a fixed router with identical expert copies. It reports mean negative log likelihood across 10,288 target occurrences. At eight places per expert per window, 3,126 requests fail and 500 positions receive no expert output. All those positions still contribute to the loss.

The [Chapter 6 records](reference/ch06/README.md) give results for every capacity from 1 to 16. To regenerate them, append `--csv decoder.csv` to the audit command using an unused filename. These measurements describe inference on one synthetic corpus. They do not measure training gains or execution speed.

**Verification scope.** The Chapter 6 decoder records come from an independent double-precision calculation. It checks a second implementation at three capacities. The PyTorch programs and autograd tests have their own logs when you run the chapter. The standard-library audit and the simulated installer tests cannot establish that a live environment passes those checks.

## Trace one router update

Chapter 7 reuses the checkpoint and scales each of the four feedforward copies differently. Only the router changes. With Python 3.12 or later, run the independent calculation in a new directory.

```bash
python ch07/01_main-chapter-code/experiments.py --output runs/router
python tools/audit_training.py --check --output runs/router/training.csv
python tools/compare_training.py reference/ch07/training.csv runs/router/training.csv
```

With Matplotlib installed, use `python tools/plot_ch07.py runs/router runs/router-plots`. In the training dashboard, follow the first drop in the rejected count and check whether the prediction loss fell at the same time. The [Chapter 7 records](reference/ch07/README.md) explain the measurement units, the 126 records and how one altered request changes a later admission. Use `python tools/run_chapter.py 7` for the full PyTorch comparison.

## Split the saved decoder into shared and routed paths

Chapter 8 starts from the same eight validation windows as Chapter 7. It restores the initial router and keeps all weights fixed. Run these commands in the companion root with Python 3.12 or later. Choose a new destination for the experiment.

```bash
python ch08/01_main-chapter-code/experiments.py --output runs/split
python tools/compare_split.py reference/ch08/decoder.csv runs/split/decoder.csv
python ch08/01_main-chapter-code/tests/check_explicit_bank.py
```

The first command produces the per-target losses, a gate sweep and a within-window shuffle. The second checks the regenerated decoder rows against the saved data. The third computes each expert’s output separately, packs requests in token order and checks all seven loss columns. The three commands use the standard library.

With Matplotlib installed, use `python tools/plot_ch08.py runs/split runs/split-plots`. Inspect the change in the loss gap when you omit window 6. The [Chapter 8 records](reference/ch08/README.md) explain why the ordering reverses and which gate belongs to each expert. For an independent PyTorch run, use `python tools/run_chapter.py 8` in the prepared environment. The [chapter guide](ch08/README.md) shows how to compare its output with the arithmetic replay.

## Compare three approaches to balancing

Chapter 9 reuses the split decoder with eight places per expert per window. Only the final router projection receives optimizer updates. One method also updates a separate selection bias. To reproduce the scalar experiment with Python 3.12 or later, run

```bash
python ch09/01_main-chapter-code/experiments.py --output runs/feedback
python tools/compare_balance.py reference/ch09/runs.csv runs/feedback/runs.csv
```

In the [126 records](reference/ch09/README.md), compare the three validation rows after 20 updates. Count how many requests the bias method saves, then check whether the same method improves the loss. Use `python tools/plot_ch09.py runs/feedback runs/feedback-plots` with Matplotlib. The [chapter guide](ch09/README.md) covers the companion PyTorch experiment, the test for an exact restart and the consequences of omitting the saved bias.

## Assemble the full model

From the companion root, run the [Chapter 10 example](ch10/README.md) in `moefs`. Choose a fresh checkpoint filename. The two commands run as separate processes.

```bash
python ch10/01_main-chapter-code/train.py --output smoke.pt
python ch10/01_main-chapter-code/sample.py smoke.pt
```

The two-step example trains on two short strings. The [measurement guide](reference/ch10/README.md) explains the nine training records, the fixed-input test after reload and the effect of changing future tokens. To regenerate the comparison with Python 3.12 or later and plot it with Matplotlib, use

```bash
python ch10/01_main-chapter-code/experiments.py --output runs/model
python tools/compare_model.py reference/ch10/runs.csv runs/model/runs.csv
python tools/plot_ch10.py runs/model runs/model-plots
```

## Compare seven variants

From the companion root, use Python 3.12 or later and a new output path. These commands require only the standard library.

~~~bash
python ch11/01_main-chapter-code/experiments.py --output runs/study11 --jobs 4
python tools/compare_study.py reference/ch11 runs/study11
python ch11/01_main-chapter-code/positions.py runs/study11
~~~

The [chapter guide](ch11/README.md) explains how to read individual probes, regenerate all four plots and run PyTorch. The [data guide](reference/ch11/README.md) defines the recorded quantities.

## Generate and time a completion

Run from the companion root. These three commands use Python 3.12 or later and its standard library. Choose a fresh output directory.

~~~bash
python ch12/01_main-chapter-code/check_math.py
python ch12/01_main-chapter-code/experiments.py --output runs/inference
python tools/compare_inference.py reference/ch12 runs/inference
~~~

The [chapter guide](ch12/README.md) explains the six examples and the independent tensor check. The [data guide](reference/ch12/README.md) separates predicted characters, routing decisions, estimated payloads and measured times. Repeated runs can differ in elapsed time. The comparison checks each set of clocks against its own raw samples.

## Train a fresh baseline

To run only the Chapter 2 training and diagnostic steps, choose a fresh destination and pass it to both programs.

```bash
python ch02/01_main-chapter-code/step_05_train.py --output runs/my_first_dense
python ch02/01_main-chapter-code/step_06_diagnostics.py runs/my_first_dense
```

The book’s run used 200 updates, batch size 16 and context 16. Its validation loss was `3.01959e-01` nats per target occurrence. Sample strings, timings and floating-point results can vary. Leave `reference/ch02/` unchanged so later chapters can compare the same saved weights.

To rescore the archived dense decoder in PyTorch and plot its training history, run the following commands from the companion root.

```bash
python tools/verify_dense_reference.py
python tools/plot_ch02.py reference/ch02/metrics.json dense-baseline-loss.pdf
```

The verifier checks the scores in CPU double precision, separates shared and unseen validation windows and tests causality. Use `--json runs/rescore.json` with a fresh path to save its report.

## Read the console and check the source

Counts, IDs and shapes remain integers. The examples print floating-point values in scientific notation. A gate may need only two decimal places, while a decoder loss comparison may need six or seven. Formatting leaves the tensors, tests and saved numerical records unchanged.

Run `python -m unittest discover -s tools -v` for the offline tool checks. They include installer tests with simulated Conda commands. Run `python tools/sync_listings.py` to compare the program files with the typesetting copies in `latex_book_skeleton/shared/code/`. Recorded output appears in `latex_book_skeleton/shared/outputs/`.

For experiments, change a working copy and run the edited program directly. The chapter runners detect changes to the printed source. Use `python tools/sync_listings.py --write` only when you intend to refresh the typesetting copies. The complete book project also contains the listing ranges and manuscript text that may need updating.

## Additional C032 experiments

From the companion root, `python -B tools/c032_early.py ../../build/c032-rerun/early` runs and independently repeats the five comparisons for Chapters 2, 4, 7, 8 and 9. Use a new output folder. The [Chapter 11 guide](ch11/README.md) gives the paired studies and the [Chapter 12 guide](ch12/README.md) covers complete-call accounting. [Inspect the C032 evidence](../../reports/C032/README.md) before comparing any new timing sample with the original.
