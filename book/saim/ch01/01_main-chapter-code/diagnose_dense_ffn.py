"""Execute the Section 1.1 example on CPU and retain a numerical record.

Count conceptual dense linear-layer MACs from observed output and weight
shapes, not from elapsed time or hardware counters. The measured quantities
are the tensors, calls and parameter sizes; the MACs are derived from them.
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import torch
from torch import nn

from cost_estimate import dense_ffn_cost


def make_ffn(d_model: int, hidden_dim: int) -> nn.Sequential:
    """A teaching FFN, not the final book model's gated expert."""
    return nn.Sequential(
        nn.Linear(d_model, hidden_dim, bias=False),
        nn.ReLU(),
        nn.Linear(hidden_dim, d_model, bias=False),
    )


def trace_linear_calls(ffn: nn.Module, x: torch.Tensor):
    """Trace actual linear-module calls without using the cost estimator."""
    calls = []

    def record(layer, inputs, output):
        calls.append({
            "input_shape": list(inputs[0].shape),
            "weight_shape": list(layer.weight.shape),
            "output_shape": list(output.shape),
            "macs": output.numel() * layer.weight.shape[1],
        })

    handles = [m.register_forward_hook(record) for m in ffn.modules()
               if isinstance(m, nn.Linear)]
    try:
        y = ffn(x)
    finally:
        for handle in handles:
            handle.remove()
    return y, calls


def inspect_case(d_model=8, hidden_dim=32, batch_size=1, seq_len=4,
                 seed=2026):
    torch.manual_seed(seed)
    x = torch.randn(batch_size, seq_len, d_model, dtype=torch.float32,
                    requires_grad=True)
    ffn = make_ffn(d_model, hidden_dim).to(dtype=x.dtype, device=x.device)
    y, batch_calls = trace_linear_calls(ffn, x)
    n_tokens = batch_size * seq_len
    y_rows, token_macs = [], []
    for token in x.detach().reshape(n_tokens, d_model):
        with torch.no_grad():
            out, calls = trace_linear_calls(ffn, token.unsqueeze(0))
        y_rows.append(out)
        token_macs.append(sum(call["macs"] for call in calls))
    y_rows = torch.cat(y_rows, dim=0).reshape_as(x)
    batch_macs = sum(call["macs"] for call in batch_calls)
    params = sum(p.numel() for p in ffn.parameters())
    estimate = dense_ffn_cost(d_model, hidden_dim, n_tokens)

    assert y.shape == x.shape and y.dtype == x.dtype
    assert len(batch_calls) == 2
    assert params == estimate["params"]
    assert batch_macs == estimate["macs_batch"]
    assert token_macs == [estimate["macs_per_token"]] * n_tokens
    assert sum(token_macs) == batch_macs
    torch.testing.assert_close(y.detach(), y_rows, rtol=1e-5, atol=1e-6)

    # A change to one token cannot change the other FFN outputs.
    perturbed = x.detach().clone()
    perturbed[0, 0, 0] += 1.0
    with torch.no_grad():
        delta = (ffn(perturbed) - y.detach()).reshape(n_tokens, d_model)
    torch.testing.assert_close(delta[1:], torch.zeros_like(delta[1:]),
                               rtol=0, atol=1e-6)

    # Also check that the example participates in backpropagation.
    y.square().mean().backward()
    grads = [x.grad, *(p.grad for p in ffn.parameters())]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)

    # Negative control: an estimator omitting the second linear projection.
    wrong_macs = n_tokens * d_model * hidden_dim
    assert batch_macs != wrong_macs
    return {
        "d_model": d_model, "hidden_dim": hidden_dim,
        "batch_size": batch_size, "seq_len": seq_len,
        "n_tokens": n_tokens, "seed": seed,
        "input_shape": list(x.shape), "output_shape": list(y.shape),
        "dtype": str(y.dtype), "params_from_tensors": params,
        "batch_linear_calls": batch_calls, "macs_from_calls": batch_macs,
        "macs_each_token": token_macs, "estimate": estimate,
        "max_batch_vs_token_abs_error": (y.detach() - y_rows).abs().max().item(),
        "max_other_token_delta": (delta[1:].abs().max().item()
                                  if n_tokens > 1 else 0.0),
        "finite_backward_gradients": True,
        "negative_control_missing_projection_macs": wrong_macs,
        "negative_control_rejected": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="Optional JSON record path")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cases = [inspect_case(hidden_dim=h) for h in (16, 32, 64)]
    record = {
        "section": "1.1", "device": "cpu", "python": platform.python_version(),
        "pytorch": torch.__version__, "cuda_available": torch.cuda.is_available(),
        "counting_convention": "Linear MACs from executed tensor shapes; no bias, activation, residual, attention or hardware timing.",
        "cases": cases,
    }
    print("H    weights  MACs/token  MACs/4 tokens  max batch-row error")
    for case in cases:
        print(f"{case['hidden_dim']:2d}   {case['params_from_tensors']:7d}  "
              f"{case['macs_each_token'][0]:10d}  {case['macs_from_calls']:13d}  "
              f"{case['max_batch_vs_token_abs_error']:.3e}")
    print("PASS: shapes, dtype, token independence, counts, gradients, negative control")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
