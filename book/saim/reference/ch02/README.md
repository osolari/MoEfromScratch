# Reference dense run (C014)

`metrics.json` and `weights.pt` are the actual outputs of the 200-update CPU run described in Chapter 2. They are final evaluation weights, not a resumable optimizer checkpoint. From `ch02/01_main-chapter-code`, run `python step_06_diagnostics.py ../../reference/ch02` to independently rescore the reference checkpoint. The default runner trains a fresh model instead of using these weights. Only load weights from a trusted source; the diagnostic uses `weights_only=True`.
