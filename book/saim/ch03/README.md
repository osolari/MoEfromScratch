# Chapter 3 · Experts, routers, and the first MoE layer

Start from the [companion root](../README_COMPANION_CODE.md). Keep Chapters 2 and 3 alongside one another. The first step imports the actual Chapter 2 FFN. Step 6 reads the supplied decoder weights, so you can run this chapter without training the decoder again.

```bash
bash setup_env.sh
conda activate moefs
python tools/run_chapter.py 3
```

The runner performs the environment and source checks, records the arithmetic checks and step-size sweep, executes all six PyTorch scripts in fresh processes, runs the exercise solutions and invokes pytest. Inspect `runs/ch03/<timestamp>/summary.json` and the named step logs. An unavailable PyTorch installation stops the runner at the environment check. It never substitutes another model implementation.

## Read and run

From `ch03/01_main-chapter-code/`, use the commands below. All ID, slot and row indices start at zero. The main implementation uses float64 on the CPU for the small checks.

| Section | Command | What to inspect |
|---|---|---|
| 3.1 | `python step_01_experts.py` | Four independently registered experts and 48 weights, including 12 per expert. |
| 3.2 | `python step_02_router.py` | Trainable sigmoid scoring on four fixed rows. Check two off-diagonal entries because both axes have length four. |
| 3.3 | `python step_03_select.py` | Select two IDs by decreasing affinity. A stable sort resolves ties in favor of smaller IDs. |
| 3.4 | `python step_04_dispatch.py` | The hooks record eight calls. Compare their order with the ID rows and check the first output independently. |
| 3.5 | `python step_05_gradients.py` | Negative derivative for expert 0 and positive derivative for expert 2. Check the two controls, then update the small router on one scalar objective. |
| 3.6 | `python step_06_decoder.py` | Compare all 116 prompt logits against the original decoder with a 1e-10 absolute tolerance. |

Step 5 takes one gradient descent step on a fresh two-feature router. Step 6 compares the saved decoder and independent copies before any training update. The bias-free router uses selected sigmoid affinities normalized over slots. It has no shared path, capacity limit or dropped assignment. Each step constructs a fresh model instance. The last one clones the trained FFN in the final block, adding 18,560 parameters in total.

## Reproduce the numerical examples

The chapter's printed arithmetic comes from these independent calculations using only the Python standard library. They do not execute any model. From the chapter code directory, run

```bash
python check_math.py
python check_math.py 5
python exercise_solutions.py
python -m pytest -q tests
```

The first three commands work without model libraries. The last one needs the installed PyTorch environment. The tests include an all-expert reference, input and parameter gradient comparisons, tie handling, exact expert call order, noncontiguous batches and a negative control with an extra residual. Exercise answers appear in Appendix A. For one PyTorch exercise, run `python -m pytest -q tests/test_practice.py -k test_03_06`, replacing 06 with the exercise number.

From the companion root, regenerate the plotted CSV and vector figure using a new output filename.

```bash
python ch03/01_main-chapter-code/check_math.py --csv my-slopes.csv
python tools/plot_ch03.py my-slopes.csv my-slopes.pdf
```

The archived CSV is in `reference/ch03/slope.csv`. Small differences in floating-point subtraction can shift the minimum finite-difference error across platforms. The behavior at the tie is qualitatively different because the selected expert changes.

## Validation status

The chapter tests include a live dense-to-routed comparison in CPU double precision. Run them with the chapter command above. For the numerical limits of selection, use `python -m pytest -q tests/test_routes.py` from the code directory. It checks the router gradient at tiny affinities, one rounded zero, a vanishing selected sum and a saturated tie. During training pass the original logits to `select` so that it can normalize tiny affinities in log space.
