"""Read the immutable Chapter 11 endpoint. No training occurs on load."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
REF12 = HERE.parents[1]/"reference/ch12"
PREVIOUS = HERE.parents[1]/"ch11/01_main-chapter-code"
sys.path.insert(0, str(PREVIOUS))
try:
    from engine import Trial, Scalar, sig, shapes, softmax, selected_weights
    from positions import REF, load
    from step_01_plan import ARMS, D, E, T, C, SEEDS
    from step_02_data import ABC, split, decode, batches, shift
finally:
    del sys.path[0]

BIAS = ARMS[-1]


def checkpoint(seed=17):
    if seed not in SEEDS:
        raise ValueError("Unknown seed")
    return load(REF, seed, BIAS)


def prompts(size):
    if not 1 <= size <= 16:
        raise ValueError("Need 1 to 16 distinct prefixes")
    return [decode(r[:9]) for r in split()[1][:size]]
