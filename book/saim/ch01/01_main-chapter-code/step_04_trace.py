"""Section 1.4: expose the routing decisions and branch output."""
from typing import NamedTuple
import torch
from moefs_display import sci
from step_03_weighted import (
    topk_gates, weighted_mix, story_inputs, story_experts, hand_reference,
)


class RoutingTrace(NamedTuple):
    ids: torch.Tensor
    gates: torch.Tensor
    branch: torch.Tensor


def trace_moe(x, scores, experts, k):
    if x.ndim != 3 or any(n == 0 for n in x.shape):
        raise ValueError("Expected nonempty input (B,T,D).")
    b, t, _ = x.shape
    if scores.shape != (b * t, len(experts)):
        raise ValueError("Expected scores (B*T,E).")
    ids, gates = topk_gates(scores, k)
    branch = weighted_mix(x, experts, ids, gates)
    return RoutingTrace(ids, gates, branch)


def check_trace(x, scores, trace, k):
    b, t, d = x.shape
    assert trace.ids.shape == trace.gates.shape == (b*t, k)
    assert trace.ids.dtype == torch.long
    assert trace.branch.shape == (b, t, d)
    assert trace.branch.dtype == x.dtype
    assert torch.isfinite(trace.branch).all()
    assert ((trace.ids >= 0) & (trace.ids < scores.shape[1])).all()
    assert (trace.ids.sort(-1).values.diff(dim=-1) != 0).all()
    selected = scores.gather(1, trace.ids)
    torch.testing.assert_close(selected.sort(-1).values,
                               scores.topk(k, dim=-1).values.sort(-1).values)
    torch.testing.assert_close(trace.gates,
                               selected / selected.sum(-1, keepdim=True))
    torch.testing.assert_close(trace.gates.sum(-1),
                               torch.ones_like(trace.gates[:, 0]))


def main():
    x, scores = story_inputs()
    experts = story_experts()
    trace = trace_moe(x, scores, experts, 2)
    check_trace(x, scores, trace, 2)
    torch.testing.assert_close(trace.branch.reshape(-1, 2),
                               hand_reference())
    print("IDs, gates, branch:", trace.ids.shape,
          trace.gates.shape, trace.branch.shape)
    y = x + trace.branch  # one residual addition, outside the branch
    print("Residual row 0:", sci(y[0, 0]))
    wrong = trace._replace(gates=trace.gates.flip(-1))
    try:
        check_trace(x, scores, wrong, 2)
    except AssertionError:
        print("Reversed gate order rejected")
    else:
        raise AssertionError("Gate permutation went undetected.")


if __name__ == "__main__":
    main()
