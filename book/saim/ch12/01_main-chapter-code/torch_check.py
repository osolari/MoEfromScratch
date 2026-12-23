"""Optional CPU float64 comparison of cached generation with full PyTorch windows.

From the companion root after activating moefs:
    python ch12/01_main-chapter-code/torch_check.py

At each emission, the tensor decoder starts from the current text window.
The scalar decoder retains its cache until the context window moves.
No target tensor, optimizer or training update is needed.
"""
import argparse
import json
from math import isfinite
from pathlib import Path
import sys

from decoder import Decoder
from source import ABC, BIAS, E, PREVIOUS, SEEDS, T, checkpoint, prompts
from step_02_batch import profile


def difference(left, right):
    errors = [abs(x-y) for x, y in zip(left, right, strict=True)]
    if not errors or not all(map(isfinite, errors)):
        raise ValueError("Expected finite values in a nonempty row")
    return max(errors)


def check_event(reference, tensor, tolerance=1e-10):
    """Require matching discrete decisions even for arbitrarily small logit errors."""
    if tensor["n"] != reference["n"]:
        raise ValueError("Window length mismatch")
    if tensor["chosen"] != reference["chosen"]:
        raise ValueError("Greedy token mismatch")
    largest = gate_gap = 0.
    rows = zip(reference["logits"], tensor["logits"], reference["routes"],
               tensor["routes"], reference["chosen"], strict=True)
    for i, (a, b, p, q, chosen) in enumerate(rows):
        if len(b) != len(ABC) or b.index(max(b)) != chosen:
            raise ValueError(f"Invalid tensor prediction in row {i}")
        for key in ("ids", "served", "used"):
            if p[key] != q[key]:
                raise ValueError(f"Mismatch in {key} for row {i}")
        largest = max(largest, difference(a, b))
        gate_gap = max(gate_gap, difference(p["gates"], q["gates"]))
    if max(largest, gate_gap) > tolerance:
        raise ValueError(f"Logit gap {largest:.3e}, gate gap {gate_gap:.3e}")
    return largest, gate_gap


def frontier(logits, ids, gates, keep, n):
    """Take the last position of each sequence. Recover used slots over its whole window."""
    if len({len(ids), len(gates), len(keep), len(logits)*n}) != 1:
        raise ValueError("Unexpected router shape")
    routes = []
    for i in range(len(logits)):
        begin = i*n
        last = begin + n - 1
        used = [0]*E
        for j in range(begin, last+1):
            served = [e for e, ok in zip(ids[j], keep[j], strict=True) if ok]
            for e in served:
                used[e] += 1
        routes.append(dict(ids=ids[last], gates=gates[last], served=served, used=used))
    return dict(logits=logits, routes=routes, n=n,
                chosen=[row.index(max(row)) for row in logits])


def audit():
    try:
        import torch
    except ModuleNotFoundError as e:
        if e.name != "torch":
            raise
        raise SystemExit("PyTorch is missing. Run bash setup_env.sh and conda activate moefs.") from e

    sys.path.insert(0, str(PREVIOUS))
    try:
        from torch_engine import build, choose, plan
    finally:
        sys.path.pop(0)

    torch.set_num_threads(1)
    decisions = 0
    logit_error = gate_error = 0.
    for seed in SEEDS:
        weights, offsets = checkpoint(seed)
        expected = profile(Decoder((weights, offsets)), 16, steps=6)
        model = build(BIAS, seed).eval()
        params = dict(model.named_parameters())
        # Scalar LayerNorm vectors are stored with an extra leading dimension.
        state = {name: torch.tensor(rows[0] if params[name].ndim == 1 else rows,
                                    dtype=torch.float64)
                 for name, rows in weights.items()}
        for block, vector in offsets.items():
            state[f"blocks.{block}.ffn.bias"] = torch.tensor(vector, dtype=torch.float64)
        model.load_state_dict(state, strict=True)
        layer = model.blocks[1].ffn
        texts = prompts(16)
        with torch.inference_mode():
            for ref in expected:
                x = torch.tensor([[ABC.index(c) for c in text[-T:]] for text in texts],
                                 dtype=torch.long)
                batch, n = x.shape
                captured = []

                def save_scores(module, inputs, output):
                    captured.append(output)

                with layer.router.register_forward_hook(save_scores):
                    logits = model(x)[:, -1].tolist()
                # Replay Chapter 8 selection and Chapter 6 queue planning from
                # the logits captured during the target-free forward pass.
                scores, = captured
                ids, gates = choose(scores, layer.bias, layer.cfg.k)
                mask = plan(ids, batch, E, layer.c).keep
                result = frontier(logits, ids.tolist(), gates.tolist(), mask.tolist(), n)
                d, g = check_event(ref, result)
                logit_error = max(logit_error, d)
                gate_error = max(gate_error, g)
                decisions += batch
                texts = [text + ABC[j] for text, j in zip(texts, result["chosen"], strict=True)]
        after = model.state_dict()
        if any(not torch.equal(value, after[name]) for name, value in state.items()):
            raise RuntimeError(f"Model state changed at seed {seed}")
    if decisions != len(SEEDS)*16*6:
        raise RuntimeError("Incomplete generation trace")
    print("Decisions", decisions, "logits", decisions*len(ABC))
    print(f"Maximum logit error {logit_error:.3e}  gate error {gate_error:.3e}")
    return dict(decisions=decisions, logits=decisions * len(ABC),
                max_logit_error=logit_error, max_gate_error=gate_error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="Save unrounded error measurements")
    args = parser.parse_args()
    row = audit()
    if args.json:
        with args.json.open("x", encoding="utf-8") as stream:
            json.dump(row, stream, allow_nan=False, indent=2)
            stream.write("\n")
