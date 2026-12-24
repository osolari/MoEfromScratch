# Chapter 12 · Inference, performance, and scaling beyond the toy model

What has to survive between two predictions? For the Chapter 11 Bias model, the answer includes the keys and values in both attention blocks and four counters per sequence. At position 10 of `ada sees do`, the router still asks for expert 0. Its six slots are already full. Reusing the attention cache while resetting the counters would run the wrong experts.

## Follow one completion

Run these commands from the companion root, the directory containing `setup_env.sh`. The six checks, the summary and the worked solutions use the Python 3.12+ standard library. Keep the earlier chapters and `reference/ch11/states` in place. Leave assertions enabled.

~~~bash
python ch12/01_main-chapter-code/check_math.py
python ch12/01_main-chapter-code/experiments.py
python ch12/01_main-chapter-code/exercise_solutions.py
~~~

To follow just the first prediction trace, run `python ch12/01_main-chapter-code/check_math.py 1`. The first prompt is `ada sees` followed by a space. The last prompt row predicts `d`. Three more input rows complete `ada sees dog.`. Generating the next character requires rebuilding the 12-position window, including its expert counters.

| Program | What to check |
|---|---|
| `step_01_generate.py` | Follow the requested IDs, admissions, counters and next character for seed 17. |
| `step_02_batch.py` | Count the rows per expert after each of four sequences has applied its own quota. |
| `step_03_cost.py` | Compare stored, selected and touched parameters. Count matrix multiply–accumulates and estimate bytes for weights and the cache. |
| `step_04_traffic.py` | Try all six ways to split the four experts between two devices. Check the outputs before counting remote bytes. |
| `step_05_compare.py` | Compare the Study, Smoke and 16x2 designs using the same parameter counts. |
| `step_06_benchmark.py` | Compare full replay with cache reuse for four and six emissions. This check prints row counts and verifies agreement. The timers run in `experiments.py`. |

## Reproduce the study

With no arguments, `experiments.py` summarizes the [released records](../reference/ch12/README.md). For a fresh run, supply a new output path. The following commands reproduce the deterministic checks and collect a new set of clock readings.

~~~bash
python ch12/01_main-chapter-code/experiments.py --output runs/inference
python tools/compare_inference.py reference/ch12 runs/inference
~~~

The run retrains seed 17 for 48 updates and checks the weights and learned offsets against the saved state. It also compares six predictions on 16 prompts for each of five saved states against the Chapter 11 decoder. That gives 480 routing decisions and 13,920 logits. Integer choices must agree exactly. The comparison tool checks floating-point results to an absolute tolerance below `1e-9` and recomputes each run’s timing summaries separately.

For the training replay, parameter names, shapes and learned offsets must match exactly. Each weight must differ by less than `1e-12` in absolute value to allow for rounding across math libraries. Add `--endpoint-report runs/endpoint.json` to record the largest discrepancy separately.

Add `--skip-timing` to the first command to omit the clocks. The comparison still works. To regenerate all four printed figures, use Matplotlib with the supplied timing records and a new destination.

~~~bash
python tools/plot_ch12.py reference/ch12 runs/inference-plots
~~~

For your own timing plot, use `runs/inference` as the input after a timed run. Figures 12.7, 12.11, 12.15 and 12.20 show expert batch sizes, weight and cache storage, placement costs and paired time ratios.

## Run the full chapter

After installing the environment with `bash setup_env.sh`, run the following from the companion root.

~~~bash
conda activate moefs
python tools/run_chapter.py 12
~~~

The runner also checks the environment and listings, runs the CPU PyTorch comparison and executes the exercise tests. Find the logs, `summary.json`, `inference/` and `plots/` under the new directory in `runs/ch12/`. To isolate the tensor comparison, run `python ch12/01_main-chapter-code/torch_check.py`. It compares full PyTorch windows in float64 with the scalar cached trace and checks that the model state stays fixed.

The clocks cover scalar generation in one process. The two-device simulation counts activation traffic. The two-byte estimates describe a hypothetical storage format. None of these measurements establishes GPU throughput or network latency.

## Count the complete call

From `book/saim/` use a new directory. The first command saves all input positions including prefill and rebuilds, along with the prediction frontier. The second repeats one entire case in a new process. The third checks all placements and greedy strings independently.

~~~bash
out=../../build/c032-rerun/inference
python -B ch12/01_main-chapter-code/experiments.py --c032 --output "$out"
python -B ch12/01_main-chapter-code/experiments.py --c032 --repeat-cell --output "$out"
python -B tools/compare_inference.py reference/ch12 "$out" --c032
~~~
