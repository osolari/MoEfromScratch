"""Section 1.6: run the local branch and check all four rows."""
import torch
from moefs_display import sci
from step_03_weighted import story_inputs, story_experts, hand_reference
from step_04_trace import trace_moe, check_trace


def main():
    x, scores = story_inputs()
    experts = story_experts()
    trace = trace_moe(x, scores, experts, k=2)
    check_trace(x, scores, trace, k=2)
    expected = hand_reference()
    actual = trace.branch.reshape(-1, 2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-12)
    for i, row in enumerate(actual):
        print(f"Branch row {i}: {sci(row)}")
    error = (actual - expected).abs().max().item()
    print(f"Max absolute error: {error:.2e}")
    print("All four rows verified")


if __name__ == "__main__":
    main()
