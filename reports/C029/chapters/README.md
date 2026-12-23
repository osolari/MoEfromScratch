# C029 companion verification

On 23 December 2026 all 12 runners passed in a new CPU environment (110.28 s) and again in the existing `moefs` environment (107.19 s). The numerical comparisons and transcript digests agreed across both runs. The 166 stages included 820 chapter tests and every exercise driver. A further 147 tests covered the companion tools, giving **967 distinct tests**. Pytest reported 150 additional subtests. All 84 listing files agreed with their canonical sources. **All 96 fresh transcripts matched the printed inputs byte for byte.** No reference weights, listings or transcripts were replaced.

[Full results](summary.json) include each chapter's elapsed time, raw comparison errors, seeds and all 96 output digests. [Experiment verification](../experiments/README.md) covers the separate frozen-model checks, 65 deterministic records and 29 quantitative figures.

## Environment and installation

The Mac ran macOS 26.7.1 on arm64 with 12 logical CPUs and 24 GiB of memory. Each runner used one thread for OpenMP, MKL and OpenBLAS. Three runners could execute concurrently. Timings describe this configuration and carry no cross-machine acceptance threshold.

| Component | Verified version |
|---|---|
| Python | 3.12.16 |
| PyTorch | 2.12.0 |
| NumPy | 2.4.4 |
| Matplotlib | 3.10.8 |
| pytest | 9.0.3 |
| PyMuPDF | 1.26.7 |
| Ruff | 0.15.11 |

The root installer creates the named Conda environment if absent. The companion installer delegates to it. Reusing the existing `moefs` preserved the complete `pip freeze --all` output. The independent installation used `--prefix` with a new directory and isolated package caches. Creation took 75.573 s and rerunning the companion entry point took 8.827 s. Both environments passed `pip check`, loaded the editable supplementary labs and passed a float64 CPU forward and backward check against a NumPy calculation. The loss was 2.708333e-01, the gradient norm 1.424001e+00 and the largest gradient error 0.000e+00. The field `reference_versions_match` compares against the original Linux Chapter 2 run with Python 3.13.5, PyTorch 2.10.0 and pytest 9.0.2. It is false on this Mac. Only macOS was exercised with real packages. Offline installer tests also checked Linux CPU wheel selection.

## Reproduce from the repository root

```bash
bash setup_env.sh
conda activate moefs
python scripts/verify_chapters.py --jobs 3
```

The verifier creates a timestamped directory under `build/chapters/`. Use `--output-dir` to select a new path. It runs `python -m pytest -q -p no:cacheprovider tools` and `python tools/run_chapter.py N --output-dir PATH` from `book/saim/` for chapters 1 through 12. For printed output, it compares the 12 Chapter 1–2 teaching scripts, 60 individual section checks in Chapters 3–12, 12 exercise drivers, eight study summaries and four additional outputs covering window overlap, occupancy, frozen evaluation and training. The study checks use the fresh data. Chapter 12 timing samples stay separate from the deterministic comparisons.

For a second installation, choose an unused directory. The following also tests the companion entry point and the supplementary lab package.

```bash
prefix="$PWD/build/independent/moefs"
bash setup_env.sh --prefix "$prefix"
bash book/saim/setup_env.sh --prefix "$prefix"
"$prefix/bin/python" scripts/verify_chapters.py --jobs 3
"$prefix/bin/python" -m unittest discover -s book/saim/tools
"$prefix/bin/python" -m pytest -q tests/ch01 tests/ch02 tests/ch03
```

The 147 tool tests passed again under unittest. The editable installation passed all 206 supplementary lab tests without a source-path override. Those 206 tests are reported separately in the experiment results. Local run data remain in `build/c029/chapters/clean-run/` and `build/c029/chapters/named-run/`. Setup logs remain under `build/c029/chapters/installation/`. The disposable environment and temporary package caches were removed after testing.

## Numerical checks

| Chapters | Checks and observations |
|---|---|
| 1–2 | Seed 2026 controlled the first tensor examples. Chapter 2 used seeds 17, 21, 22 and 23 for split, weights, batches and sampling. All five generated samples matched after 200 updates. The largest absolute NLL gap along the float32 history was 7.119e-08. The final validation gap was 3.152e-09. |
| 3–5 | The selected-gate derivatives passed the top-one and identical-expert controls. With seed 31, the copied decoder reproduced dense logits within 1.78e-15. With fixed weights the four-slot top-one limit rejected 2,011 of 10,288 requests. Top-two dispatch checked both partial and empty outputs. |
| 6–8 | Loop and packed dispatch agreed in outputs and gradients. The maximum NLL difference from the scalar decoder at capacities 16, 8 and 4 was 5.551e-17. All 126 training records matched within 2.220e-15 including auxiliary and z losses. The 128 split-model predictions agreed within 2.887e-15. |
| 9–10 | The three balance methods matched within 2.220e-16 over 126 records. The seed-17 decoder passed causality, two updates, bias-state restoration and sampling. Its nine comparison records agreed within 8.882e-16. |
| 11 | Seven variants used seeds 17, 29, 43, 61 and 83 with epoch order seeds 101–104. Across the 35 runs and saved states, the largest scalar-to-PyTorch gap was 5.551e-15. |
| 12 | The tensor decoder agreed with cached scalar generation on all 480 choices and route decisions. Across 13,920 logits the largest discrepancy was 3.664e-15. The largest gate discrepancy was 2.220e-16. The scalar cache and full-prefix comparison had zero error. |

The first run exposed two macOS path assertions and a checkpoint check that rejected 4.441e-16 of scalar roundoff. The tests now compare resolved paths. Chapter 12 requires exact parameter names, shapes and bias offsets and finite absolute weight errors below 1.000e-12. Regression tests include changes that must fail. Installer coverage now checks the actual printed commands for every chapter through both entry points.
