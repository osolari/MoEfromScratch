# Chapter 2 — A dense Transformer baseline from scratch

Follow the manuscript's six stages in order. From the companion root (`book/saim/`), run `python tools/run_chapter.py 2` to execute all stages, exercises and tests in separate Python processes. It creates a fresh `runs/ch02/<timestamp>/dense_run/` directory containing the trained state dictionary and the recorded metrics. No dataset or model download is required. The generated corpus is a synthetic grammar, not a natural-language benchmark. All operations run on CPU.

After [setup](../README_COMPANION_CODE.md), you can also run individual stages in `ch02/01_main-chapter-code/`. Keep `moefs_display.py` beside the main files for console formatting.

```bash
python step_01_data.py
python step_02_embeddings.py
python step_03_attention.py
python step_04_model.py
python step_05_train.py
python step_06_diagnostics.py
python exercise_solutions.py
python -m pytest -q tests
```

`step_05_train.py` creates `dense_run/` and refuses to overwrite it. Use `--output new_run` and `python step_06_diagnostics.py new_run` for a second experiment. A run saves final model weights and evaluation metadata, not optimizer/RNG state for exact resume. The manuscript prints the reference transcripts under `latex_book_skeleton/shared/outputs/ch02/`. The measured update time varies by machine; the deterministic loss and sample transcripts are reproducible in the reference runtime. Across environments, rounding and sampled IDs may differ.

The character-level model uses V=29, C=16, D=32, 4 heads, 2 layers, gated FFN hidden width 64, and untied embeddings/head. It is not the full MiniDeepSeekMoE reference model. Train/validation documents are disjoint, but share a grammar and substrings. Evaluation weights overlapping window occurrences, not unique corpus tokens.

The 15 exercise checks are independent of the reader path. Additional tests cover the split, input-target alignment, invalid dimensions, independent attention reference, full-model causality, stable cross-entropy and finite gradients, and a short training smoke test. `tools/plot_ch02.py` regenerates the book's vector loss plot from a recorded `metrics.json` using Matplotlib 3.10.8 installed by `setup_env.sh`.
