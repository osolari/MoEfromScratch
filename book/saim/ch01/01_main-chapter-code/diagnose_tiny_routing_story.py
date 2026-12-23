"""Execute the tiny routing story and compare it with independent oracles."""
import argparse
import json
from pathlib import Path
import platform
import torch
from moefs_display import sci
from conditional_compute import conditional_ffn
from tiny_routing_story import TOKENS, story_inputs, story_experts, topk_gates, weighted_ffn


def diagnose():
    x, scores = story_inputs()
    experts = story_experts()
    ids, gates = topk_gates(scores, 2)
    calls = [0] * len(experts)
    traces = []

    def hook(e):
        def record(module, inputs, output):
            calls[e] += 1
            traces.append({"expert_id": e, "input": inputs[0].tolist(), "output": output.tolist()})
        return record

    hooks = [expert.register_forward_hook(hook(e)) for e, expert in enumerate(experts)]
    try:
        y = weighted_ffn(x, experts, ids, gates)
    finally:
        for handle in hooks:
            handle.remove()

    # Independent all-expert reference: manual IDs and rational gates, no topk.
    expected_ids = torch.tensor([[0, 2], [1, 3], [0, 1], [2, 3]])
    expected_gates = torch.tensor([[9/17, 8/17], [9/17, 8/17], [8/15, 7/15], [9/16, 7/16]], dtype=x.dtype)
    expected_y = torch.tensor([[[66/17, 26/17], [26/17, 66/17], [66/15, 23/15], [34/16, 90/16]]], dtype=x.dtype)
    flat = x.reshape(-1, 2)
    all_outputs = torch.stack([expert(flat) for expert in experts], dim=1)
    dense_weights = torch.zeros_like(scores).scatter(1, expected_ids, expected_gates)
    dense_y = (dense_weights[:, :, None] * all_outputs).sum(1).reshape_as(x)
    equal_y = conditional_ffn(x, experts, ids)
    # Another negative control: K=D, so the wrong broadcast silently fits.
    cat_outputs = all_outputs[0, expected_ids[0]]
    wrong_axis = (cat_outputs * gates[0]).sum(0)
    assert not torch.allclose(wrong_axis, y[0, 0])
    # Negative control: normalizing all scores then gathering omits mass.
    wrong_gates = (scores / scores.sum(-1, keepdim=True)).gather(1, ids)
    rejected = False
    try:
        weighted_ffn(x, experts, ids, wrong_gates)
    except ValueError:
        rejected = True
    assert torch.equal(ids, expected_ids)
    assert torch.allclose(gates, expected_gates, atol=1e-12, rtol=0)
    assert torch.allclose(y, expected_y, atol=1e-12, rtol=0)
    assert torch.allclose(y, dense_y, atol=1e-12, rtol=0)
    assert calls == [2, 2, 2, 2] and rejected
    assert torch.allclose(gates.sum(-1), torch.ones(4, dtype=x.dtype), atol=1e-12, rtol=0)
    return {
        "python": platform.python_version(), "torch": torch.__version__, "device": str(x.device),
        "dtype": str(x.dtype), "tokens": list(TOKENS), "input_shape": list(x.shape),
        "inputs": x.tolist(), "scores": scores.tolist(), "ids": ids.tolist(),
        "gates": gates.tolist(), "gate_sums": gates.sum(-1).tolist(),
        "expert_scales": [[1, 2], [2, 1], [3, 1], [1, 3]],
        "selected_call_trace": traces, "calls_per_expert": calls,
        "output_shape": list(y.shape), "outputs": y.tolist(),
        "manual_outputs": expected_y.tolist(), "dense_reference_outputs": dense_y.tolist(),
        "manual_max_abs_error": (y-expected_y).abs().max().item(),
        "dense_reference_max_abs_error": (y-dense_y).abs().max().item(),
        "gate_sum_max_abs_error": (gates.sum(-1)-1).abs().max().item(),
        "equal_average_outputs": equal_y.tolist(),
        "cat_wrong_axis_output": wrong_axis.tolist(),
        "cat_wrong_axis_detected": not torch.allclose(wrong_axis, y[0, 0]),
        "wrong_gate_sums": wrong_gates.sum(-1).tolist(), "wrong_gates_rejected": rejected,
        "scope": "Fixed affinities, hand-set positive-input FFNs; no training or performance claims."
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    result = diagnose()
    text = json.dumps(result, indent=2)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n")
    print("Calls by expert:", result["calls_per_expert"])
    print("First gate pair:", sci(result["gates"][0]))
    print("Correct first row:", sci(result["outputs"][0][0]))
    print("Wrong axis:", sci(result["cat_wrong_axis_output"]))
    for key in ("manual_max_abs_error", "dense_reference_max_abs_error",
                "gate_sum_max_abs_error"):
        print(f"{key}: {result[key]:.2e}")
