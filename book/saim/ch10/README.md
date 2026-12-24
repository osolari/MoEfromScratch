# Chapter 10 · Assembling MiniDeepSeekMoE end to end

What must survive when a training process exits? Train a small decoder on two strings, save it and generate from that checkpoint in a fresh process. Compare the logits on the same input. Change the end of a string and check that the predictions at its beginning stay fixed.

## Run the chapter

Extract the entire companion project. Chapter 10 reuses the earlier modules and starts from new weights. From the [companion root](../README_COMPANION_CODE.md) in a Conda shell, run

```bash
bash setup_env.sh
conda activate moefs
python tools/run_chapter.py 10 --output-dir runs/assembled
```

Use an empty or new directory. Omit `--output-dir` for a new folder under `runs/ch10/`. Check `summary.json` and the first failing log if the run stops.

| Output | What to inspect |
|---|---|
| `experiments/` | Independent CPU training records, causality and capacity sweeps, and `checks.json`. |
| `compare_reference.log` | The nine newly calculated rows compared with the saved ones. |
| `plots/` | Vector figures of training loss, altered suffixes and unused slots. |
| `train.log`, `smoke.pt` and `sample.log` | One process saves the trained decoder and another generates from it. |
| `step_05_smoke.log` | Checkpoint, causal prefix and single-window checks. |
| `runs.csv` | PyTorch measurements for the dense, auxiliary and bias runs. |
| `pytest.log` and `compare_model.log` | Model tests and the comparison of the two training calculations. |

## Train and generate separately

From the companion root, change to `ch10/01_main-chapter-code/`. The default command takes two plain SGD steps on CPU. The Smoke preset normally gives each expert 32 places per window. The short training example uses four so the two eight-position inputs can overflow the queues.

```bash
python train.py --output smoke.pt
python sample.py smoke.pt
python sample.py smoke.pt --prompt "ben " --count 12 --temperature 0.7 --seed 17
```

Use a new checkpoint filename. Choose `--run dense`, `--run aux`, `--run bias` or `--run both` on the training command. The default is `bias`. Use `--alpha` for the auxiliary coefficient (0.1 by default) and `--gamma` for the feedback step (0.01 by default). Only `both` enables both effects. The published three runs are unchanged. Adjust `--capacity` for the routed variants or `--steps` to repeat the same batch more times. The saved file contains the format version, configuration, model parameters and buffers, and completed step count. Version 2 cross-checks per-block quotas and still reads version 1 with its original defaults. To change the quota permanently, construct a new decoder with the revised configuration and load its state from the original. This example uses fixed data and SGD without momentum.

Use lowercase letters, spaces, periods and newlines from the Chapter 2 alphabet. Keep the trailing space inside quotation marks. The default generator takes the largest final logit at each step. A positive temperature uses a local seeded generator. When a prompt grows past the configured context, only its final window enters the model and position numbering restarts at zero.

## Follow the six programs

Run each with Python in the same chapter directory.

| Section | Program | Check |
|---|---|---|
| 10.1 | `step_01_config.py` | Inspect three frozen presets and the matched hidden widths. |
| 10.2 | `step_02_block.py` | Trace a dense block and a routed block on zero inputs. Count all 32 requests before admission. |
| 10.3 | `step_03_decoder.py` | Compare plain logits with the logits returned alongside losses and block records. This example uses the original Smoke capacity of 32. |
| 10.4 | `step_04_train.py` | Use capacity four, update all weights and save to memory. Compare fixed-input logits after reload. |
| 10.5 | `step_05_smoke.py` | Change the last four inputs. Compare earlier logits and evaluate each window separately. |
| 10.6 | `step_06_compare.py --output runs.csv` | Count the stored parameters and the active weights under two conventions. Write the nine measurements to a fresh file. |

Import the preset factories from `config.py` and `MiniDeepSeekMoE` from `model.py`. The `initialize` helper in `step_03_decoder.py` reproduces the chapter initialization. A model called as `model(x)` returns the logits. Calling `model(x, y)` with shifted targets returns `logits`, `lm_loss`, `total_loss` and `router_metrics`. Only the auxiliary variant adds `aux_loss`. The metrics use zero-based block indices. An all-dense stack returns an empty metrics dictionary.

Run `python -m pytest -q tests` here. The tests include the 15 exercises, a two-step continuation, and comparisons of routes, outputs and derivatives against a three-block model of width eight. The largest preset appears only in parameter calculations.

## Reproduce the measurements

Return to the companion root. The following checks need Python 3.12 or later and only the standard library.

```bash
python ch10/01_main-chapter-code/check_math.py
python ch10/01_main-chapter-code/exercise_solutions.py
python ch10/01_main-chapter-code/experiments.py --output runs/model
python tools/compare_model.py reference/ch10/runs.csv runs/model/runs.csv
```

Use `python tools/plot_ch10.py runs/model runs/model-plots` with Matplotlib to recreate the three figures. After Section 10.6, compare its PyTorch records with `python tools/compare_model.py runs/model/runs.csv ch10/01_main-chapter-code/runs.csv`. The [measurement guide](../reference/ch10/README.md) explains how to read each record.
