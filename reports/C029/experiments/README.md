# C029 experiment verification

**Passed.** On 2026-12-23 UTC the full run completed all 44 commands in 5.222e+01 seconds. The host reported macOS 26.7.1 on arm64 with 12 logical CPUs. The environment used Python 3.12.16, PyTorch 2.12.0, NumPy 2.4.4, Matplotlib 3.10.8 and PyMuPDF 1.26.7. The [machine-readable report](report.json) records the individual commands, durations, seeds, endpoint measurements, raw timing pairs, and per-file comparisons.

From the repository root in the `moefs` environment, run `python scripts/reproduce_experiments.py` to repeat the study. This run used `--output build/c029/experiments/verified-run`. Its raw datasets, checkpoints and PDFs remain there locally. See the [experiment guide](../../../docs/guides/experiments.md) for the directory layout and acceptance criteria.

## Training and inference

- **Chapter 2.** The fresh 200-update CPU run reached validation NLL 3.019593011e-01. Rescoring the frozen checkpoint in float64 gave 3.019593041e-01 over 10,288 targets. All five samples matched. The maximum loss-curve gap was 7.119e-08 nats per target. The largest individual weight difference was 1.371e-06 versus the published PyTorch 2.10.0+cpu run. The original weights remain the input to the frozen-model studies.
- **Chapters 3–12.** All 65 deterministic files passed. Seventeen also matched byte-for-byte. The absolute tolerance was 1.000e-12 for floating-point measurements. Discrete choices, counts and binary splits matched exactly.
- **Chapter 11.** All seven variants at seeds 17, 29, 43, 61 and 83 completed 48 updates each. Reloading the 35 states reproduced the per-position loss checks. The study covered 1,855 train and validation records, 60 routing probes and 20 capacity cases. The embedded study metadata still identifies its original C026 design as distributed in C027.
- **Chapter 12.** All 480 decisions and 13,920 logits agreed across full-prefix and cached generation. The largest logit discrepancy against the independent Chapter 11 model was 0.000e+00. A separate seed-17 training replay exposed a bitwise comparison that rejected platform rounding. Its largest weight difference was 4.441e-16. The revised test requires every weight discrepancy below 1.000e-12 and exact parameter names, shapes and selection offsets. Regression checks reject changed offsets, invalid values, shape changes and material weight changes.

| Chapter | Deterministic files | Largest absolute difference |
|---|---:|---:|
| 3–6 | 9 | 0.000e+00 |
| 7 | 3 | 4.441e-16 |
| 8 | 3 | 8.882e-16 |
| 9 | 3 | 2.220e-16 |
| 10 | 4 | 4.441e-16 |
| 11 | 41 | 8.882e-16 |
| 12 | 2 | 4.441e-16 |

## Plots and CPU timing

All 29 published plots reproduced pixel-for-pixel from the released records at 144 dpi. A separate `--plots-only` run confirmed the result. Fresh data also reproduced all 27 scalar plots exactly. The new dense baseline changed 9 of 299,552 pixels. The timing plot changed with the measured CPU times. Both fresh plots passed visual inspection. No publication files changed during these checks.

Each timing case used two warmup pairs and eleven measured pairs, alternating execution order. The following values are medians of individual replay-to-cache time ratios. The historical and current summaries were each verified against their own raw samples.

| Characters per prompt | Batch 1 | Batch 4 | Batch 16 |
|---|---:|---:|---:|
| 4 | 3.512e+00 | 3.472e+00 | 3.496e+00 |
| 6 | 1.836e+00 | 1.835e+00 | 1.840e+00 |

## Supplementary labs

The supplementary Chapter 1 checklist now reads the SAIM index and verifies section inclusion, artifact wrappers, reader-program mirrors, transcript presence and chapter tests across all 72 sections. With `PYTHONPATH=src`, `python -m pytest tests/ch01 tests/ch02 tests/ch03 -q` passed 206 tests. Each of the 13 programs under `examples/ch01`, `examples/ch02` and `examples/ch03` also exited successfully with `OMP_NUM_THREADS=1`. These labs use their own toy examples and corpus. The study above uses the canonical companion.
