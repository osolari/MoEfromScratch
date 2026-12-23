# Reproduce the SAIM experiments

Activate the repository's `moefs` environment, including the review dependencies in `book/saim/requirements-review.txt`. From the repository root, run either command.

```bash
python scripts/reproduce_experiments.py
python scripts/reproduce_experiments.py --plots-only
```

The full run fits and evaluates the models, compares the deterministic data, and draws the 29 quantitative plots twice. The shorter run just redraws the plots from the released records. The Chapter 11 study uses four CPU workers by default. Pass `--jobs 1` for sequential training. Keep Python assertions enabled.

## Where the results go

Each invocation creates a timestamped directory under `build/c029/experiments/`. To choose a different destination, pass `--output` with a **new** directory outside `book/saim/`. The program leaves the manuscript and its reference data untouched. The output contains the following files and directories.

| Path | Purpose |
|---|---|
| `report.json` | Machine details, package versions, commands relative to `book/saim/`, exit codes, timing, numerical comparisons, file and image hashes |
| `published/` | Figures regenerated from the released data in [the companion](../../book/saim/reference/) |
| `reference/` | Fresh measurements, weights and raw clock readings for the full run |
| `fresh/` | Figures drawn from the fresh data |
| `frozen.json`, `retrained.json`, `endpoint.json` | Full-precision checkpoint evaluations and the independent Chapter 12 training replay |

## How the checks work

1. **Chapter 2.** Train for 200 updates using seeds 17 for the split, 21 for weights, 22 for batches and 23 for samples. Check the training protocol and both loss curves at steps 0, 50, 100, 150 and 200. Rescore each checkpoint on the CPU in float64. Each loss must agree to within `1e-6` nats per prediction. The report records differences in parameters and samples separately. Later frozen-model studies always use the released weights.
2. **Chapters 3–10.** Recompute the 22 CSV and JSON files, including dispatch permutations, capacity sweeps, split-expert and load-balancing studies, and the two-block decoder. Chapter 7 also checks analytical derivatives by finite differences.
3. **Chapter 11.** Train all seven variants at seeds 17, 29, 43, 61 and 83. Validate all 35 states, their position-wise losses, the two split files, the manifest, and logs for the training runs, routing probes and capacity sweep. These account for 41 files.
4. **Chapter 12.** Reload the five released Bias states. Compare cached and full-prefix inference on 16 prompts for six emissions each. Check 480 decisions and 13,920 logits against the Chapter 11 implementation. Independently retrain the seed-17 model for 48 updates. The two deterministic files are `study.json` and `replay.json`.
5. **Comparison.** The 65 deterministic files must agree in layout, counts, text and discrete choices. Absolute errors in floating-point data must stay below `1e-12`. SHA-256 digests also reveal byte-level differences, including compression differences. Both the historical timing summaries and the fresh ones are recomputed from their own 66 pairs of nanosecond measurements. No cross-machine runtime equality is required.
6. **Plots.** Each PDF must have one page of the expected size. The tool compares RGB pixels rendered by PyMuPDF at 144 dpi. All 29 plots from the released records and all 27 fresh scalar plots must match the [manuscript figures](../../book/saim/latex_book_skeleton/figures/generated/). For the fresh Chapter 2 float32 training plot and Chapter 12 timing plot, review the reported pixel differences alongside the loss and clock data.

The [C029 experiment report](../../reports/C029/experiments/README.md) documents the measured results. The [chapter guides](../../book/saim/README_COMPANION_CODE.md) provide separate commands for exploring individual studies.
