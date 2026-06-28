# Codebase development contract

The companion code is the `moe_from_scratch` Python package, with a chapter-first internal layout matching the book's progression.

## Layout

```text
src/moe_from_scratch/
├── __init__.py
├── chXX/__init__.py     library modules for chapter XX
└── common/__init__.py   shared utilities (promotion only)

examples/chXX/           runnable demo + diagnostic scripts (one per section)
tests/chXX/              shape, gradient, equivalence tests
pyproject.toml           install with `pip install -e ".[dev]"`
```

## Rules

- Library code (classes, modules) lives in `src/moe_from_scratch/chXX/`.
- Each section's diagnostic must have a corresponding runnable script in `examples/chXX/` whose name encodes the section (e.g., `examples/ch03/section_3_2_router_scores.py`).
- Tests live in `tests/chXX/`, named `test_<topic>.py`. `pytest` discovers them.
- Earlier chapters may add `notebooks/chXX/` next to `examples/chXX/` for visual walkthroughs.
- Promote a utility to `src/moe_from_scratch/common/` only after at least two chapters reuse it.
- All tensor operations shown in book prose must have matching shape assertions, diagnostics, or both in the package code.
- Keep listings in the book short and aligned with the runnable package code; the listing wrapper should match a function/class actually exported from the package.
- Prefer readable PyTorch over optimized kernels until the inference/scaling chapter (Ch. 12).
- Run `pytest tests/chXX/` after each section to confirm the section's tests pass before committing.
