"""CPU diagnostic: actual expert calls and linear tensor-derived counts."""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
from conditional_compute import (conditional_ffn, example_scores, expert_cost,
                                 make_experts, select_experts)

SEED = 17


def diagnose(n_experts, k=2):
    torch.manual_seed(SEED)
    x = torch.randn(1, 4, 8)
    experts = make_experts(8, 32, n_experts)
    scores = example_scores(n_experts)
    ids = select_experts(scores, k)
    calls = [0] * n_experts
    macs = [0] * n_experts
    handles = []

    def expert_hook(i):
        def hook(module, inputs, output):
            calls[i] += inputs[0].numel() // 8
        return hook

    def linear_hook(i):
        def hook(module, inputs, output):
            # Derive MACs from actual output entries and input features.
            macs[i] += output.numel() * module.weight.shape[1]
        return hook

    for i, expert in enumerate(experts):
        handles.append(expert.register_forward_hook(expert_hook(i)))
        for module in expert:
            if isinstance(module, nn.Linear):
                handles.append(module.register_forward_hook(linear_hook(i)))
    with torch.no_grad():
        y = conditional_ffn(x, experts, ids)
        for h in handles:
            h.remove()
        # Dense evaluation is a test oracle ONLY; it is not the sparse path.
        flat = x.reshape(-1, 8)
        all_outputs = torch.stack([expert(flat) for expert in experts], dim=1)
        reference = all_outputs.gather(1, ids[..., None].expand(-1, -1, 8)).mean(1)
        error = (y.reshape(-1, 8) - reference).abs().max().item()
    actual_params = [sum(p.numel() for p in expert.parameters()) for expert in experts]
    estimates = expert_cost(8, 32, 4, n_experts, k)
    assert sum(actual_params) == estimates["total_expert_weights"]
    assert sum(macs) == estimates["expert_macs_batch"]
    assert calls == torch.bincount(ids.flatten(), minlength=n_experts).tolist()
    assert error < 1e-6
    assert y.shape == x.shape and y.dtype == x.dtype
    return {"E": n_experts, "K": k, "input_shape": list(x.shape),
            "output_shape": list(y.shape), "dtype": str(y.dtype),
            "scores": scores.tolist(), "selected_ids": ids.tolist(),
            "calls_by_expert": calls, "observed_macs_by_expert": macs,
            "observed_total_expert_weights": sum(actual_params),
            "observed_batch_expert_macs": sum(macs),
            "unique_experts_used_batch": sum(c > 0 for c in calls),
            "unique_expert_weights_used_batch": sum(p for p, c in zip(actual_params, calls) if c),
            "max_abs_error_vs_dense_oracle": error, **estimates}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path)
    parser.add_argument("--k", type=int, default=2, choices=range(1, 5))
    args = parser.parse_args()
    result = {"seed": SEED, "device": "cpu", "torch": torch.__version__,
              "scope": "Forward expert linear MACs; router scores supplied, no learned router executed.",
              "cases": [diagnose(4, args.k), diagnose(16, args.k)]}
    text = json.dumps(result, indent=2)
    for case in result["cases"]:
        print(f"E={case['E']}, K={case['K']}, calls={case['calls_by_expert']}")
        print("Expert weights:", case["observed_total_expert_weights"])
        print("Expert MACs per batch:", case["observed_batch_expert_macs"])
        print(f"Max error vs. all experts: {case['max_abs_error_vs_dense_oracle']:.2e}")
    if args.json:
        args.json.write_text(text + "\n")


if __name__ == "__main__":
    main()
