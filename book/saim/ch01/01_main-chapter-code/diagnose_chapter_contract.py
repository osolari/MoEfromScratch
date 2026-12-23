"""Run the Chapter 1 integration checks and retain a machine-readable record."""
import argparse
import json
from pathlib import Path
import platform
import torch
from chapter_contract import DEFAULT, SMOKE, config_summary, trace_moe, check_trace
from tiny_routing_story import story_inputs, story_experts
from diagnose_tiny_routing_story import diagnose as routing_diagnostic


def diagnose():
    x, scores = story_inputs()
    trace = trace_moe(x, scores, story_experts(), 2)
    check_trace(x, scores, trace, 2)
    reference = routing_diagnostic()
    expected = torch.tensor(reference['manual_outputs'], dtype=x.dtype).reshape_as(x)
    torch.testing.assert_close(trace.branch, expected, atol=1e-12, rtol=0)
    wrong = trace._replace(gates=trace.gates.flip(-1))
    # Shape and row sums still match; the selected-score alignment does not.
    assert wrong.gates.shape == trace.gates.shape
    torch.testing.assert_close(wrong.gates.sum(-1), trace.gates.sum(-1))
    try:
        check_trace(x, scores, wrong, 2)
    except AssertionError:
        rejected = True
    else:
        rejected = False
    assert rejected
    bad_config = SMOKE | {'routed_experts_per_token': 5}
    try:
        config_summary(bad_config)
    except ValueError:
        bad_config_rejected = True
    else:
        bad_config_rejected = False
    assert bad_config_rejected
    return {
        'python': platform.python_version(), 'torch': torch.__version__,
        'device': str(x.device), 'dtype': str(x.dtype),
        'shapes': {'x': list(x.shape), 'scores': list(scores.shape),
                   'ids': list(trace.ids.shape), 'gates': list(trace.gates.shape),
                   'branch': list(trace.branch.shape)},
        'ids': trace.ids.tolist(), 'gates': trace.gates.tolist(),
        'gate_sums': trace.gates.sum(-1).tolist(),
        'branch': trace.branch.tolist(),
        'oracle_max_abs_error': (trace.branch - expected).abs().max().item(),
        'expert_calls': sum(reference['calls_per_expert']),
        'calls_per_expert': reference['calls_per_expert'],
        'swapped_gate_control_rejected': rejected,
        'invalid_top_k_config_rejected': bad_config_rejected,
        'configs': {'smoke': SMOKE, 'default': DEFAULT},
        'planned_config_accounting': {'smoke': config_summary(SMOKE),
                                      'default': config_summary(DEFAULT)},
        'scope': 'Executed fixed-affinity toy only; target configurations checked analytically, not instantiated.'
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    result = diagnose()
    text = json.dumps(result, indent=2)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + '\n')
    print("Calls by expert:", result["calls_per_expert"])
    print(f"Max branch error: {result['oracle_max_abs_error']:.2e}")
    print("Rejected swapped gates and invalid top-k")
