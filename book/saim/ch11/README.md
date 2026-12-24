# Chapter 11 · Training, diagnostics, and controlled experiments

Does steering requests away from a busy expert improve next-character prediction? Compare two decoders from the same weights and batches. Measure both rejection and validation loss. The trial crosses seven variants with five initializations and keeps the sentence split fixed.

## Follow the chapter

Start in the companion root. Use Python 3.12 or later for the scalar study. Keep Chapter 10 in place because the new model reuses its attention, normalization, feedforward functions and backward pass.

~~~bash
cd ch11/01_main-chapter-code
python check_math.py
python experiments.py
python positions.py
python exercise_solutions.py
~~~

The first command runs six checks. To run just one, append its section number, for example `python check_math.py 4`. Check 4 trains Bias at seed 17 from scratch. The last two numbered programs, the exercise checks and the summary without arguments read the [released records](../reference/ch11/README.md). You can inspect individual tables before training all the models.

| Program | Question | Evidence |
|---|---|---|
| `step_01_plan.py` | Which comparisons match projection work? | The seven widths, costs and run count |
| `step_02_data.py` | Which triple is missing after a prefix? | Two binary splits and a shifted training row |
| `step_03_measure.py` | Can even demand hide failures? | Six rejected requests and two uncovered tokens |
| `step_04_run.py` | Which state did we score? | Five validation passes and 48 updates |
| `step_05_probe.py` | What survives a permutation of noun labels? | A reference distribution for each observed overlap |
| `step_06_report.py` | Do results depend on one seed or quota? | Five paired differences and a frozen-state sweep |

## Train and verify all 35 models

Return to the companion root. Supply a fresh output directory. The default uses one worker. The following command uses four independent worker processes. Each worker writes a separate checkpoint. The parent collects rows in seed and configuration order.

~~~bash
cd ../..
python ch11/01_main-chapter-code/experiments.py --output runs/study --jobs 4
python tools/compare_study.py reference/ch11 runs/study
python ch11/01_main-chapter-code/positions.py runs/study
~~~

The comparison checks the manifest, streams, binary data and decompressed model states. It requires exact agreement of IDs, counts and discrete choices. Floating-point differences must be below 1e-9. If a choice differs, compare the earliest mismatching step and inspect the two scores at the top-k boundary. The position check reconstructs validation loss from logits computed on reload.

Use Matplotlib to regenerate Figures 11.10, 11.14, 11.18 and 11.21.

~~~bash
python tools/plot_ch11.py runs/study runs/study-plots
~~~

## Run the tensor implementation

Use the environment installed by `bash setup_env.sh`. The full chapter command runs both implementations, checks their results, makes four plots and runs the tests.

~~~bash
conda activate moefs
python tools/run_chapter.py 11
~~~

For a separate PyTorch experiment run `python ch11/01_main-chapter-code/experiments.py --backend torch --output runs/tensor-study` and `python tools/compare_study.py reference/ch11 runs/tensor-study`. To isolate the tests, run `python -m pytest -q tests` from `ch11/01_main-chapter-code/`. The printed study used the scalar implementation. Both backends reproduce its default records on the C031 review machine.

## Verify the settings before varying them

The original seven-arm protocol keeps the label C026. New runs record the Git HEAD when available, SHA-256 digests of the reader and engine sources relative to the companion root, and digests of both binary inputs relative to the output directory. Local edits may leave HEAD unchanged. The file digests identify the actual inputs. The comparison checks them against the local code and the run's data. The published archive retains its original metadata.

Each new manifest contains the requested rates and the effective rates by arm. Aux uses the auxiliary coefficient. Bias uses the signed feedback step. The other five arms use neither. The following commands change the coefficient to 0.2 and disable feedback. Run these from the companion root with fresh output directories.

~~~bash
python ch11/01_main-chapter-code/experiments.py --alpha .2 --gamma 0 --output runs/control-scalar
python ch11/01_main-chapter-code/experiments.py --alpha .2 --gamma 0 --backend torch --output runs/control-tensor
python tools/compare_study.py runs/control-scalar runs/control-tensor
python ch11/01_main-chapter-code/verify_controls.py --output runs/check-rates
~~~

For the first two runs, check that Bias and Shared agree within each seed. Bias must retain zero offsets. For Aux, subtract the language loss from the total loss and divide by the unscaled penalty. The result should be 0.2.

The last command enables the optional joint mode on the Shared architecture at seed 17. It crosses auxiliary coefficients 0 and 0.1 with feedback steps 0 and 0.01, then runs two additional checks at (0.2, 0) and (0.2, 0.02). For all 48 updates and five validation visits, it checks losses, logits, gates, requests, admissions and bias. Each update also compares gradients and weights. Discrete decisions must agree exactly. Absolute floating-point differences must stay below 1e-10. See `controls.json` for the recorded differences and trajectories. These checks leave the seven-arm study and its saved results unchanged.

## Interpret the result

The five seeds vary initialization. Every run sees the same 48 training sentences, the same 16 validation sentences and the same four shuffles. Bias rejects fewer requests than Shared at all five seeds. It improves validation loss only at seeds 43 and 83. No independent test set is available. The quota sweep reuses trained Bias weights and selection offsets. Its padded-slot counts do not measure wall time.

## Repeat the C032 controls in Section 11.6

The original runner reproduces the seven-arm study. For the four rotations, function swaps and separate cue task, run the following commands in `moefs` from `book/saim/`. Use a fresh destination. The full commands for the CPU benchmark are in the [timing report](../../../reports/C032/D/README.md). Run that benchmark on its own after its equivalence checks and pilot.

~~~bash
code=ch11/01_main-chapter-code
dest=../../build/c032-rerun
python -B "$code/c032_folds.py" "$dest/A"
python -B "$code/c032_folds.py" "$dest/A" --replay
python -B "$code/c032_swaps.py" "$dest/A" "$dest/C"
python -B "$code/c032_swaps.py" "$dest/A" "$dest/C" --replay
python -B "$code/c032_analysis.py" "$dest" "$dest/tables"
python -B tools/plot_ch11.py "$dest/tables/A" "$dest/tables/A" --rotations
cue=../../build/c032/B/reproduction
python -B "$code/c032_cue.py" "$cue/fit"
python -B "$code/c032_cue.py" "$cue/replay" --repeat
python -B "$code/c032_cue_report.py" "$cue" "$dest/tables/B"
~~~

The rotation comparison uses the last update, averages folds inside each seed and resamples the resulting twelve values. The cue task uses different data, a different optimizer and a single scored position. See the [C032 records](../../../reports/C032/README.md) for the experimental units and all secondary comparisons.
