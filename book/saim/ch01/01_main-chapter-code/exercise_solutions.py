"""Executable appendix solutions. Attempt the exercises first."""
if __name__ == "__main__" and not __debug__:
    raise SystemExit("Run without -O so the arithmetic checks are active.")

import torch
from moefs_display import sci
from step_01_dense import dense_ffn_cost
from step_03_weighted import story_inputs, story_experts, hand_reference
from step_04_trace import check_trace, trace_moe
from extended_exercises import main as extended_main


def bank_size():
    """Exercise 1.13: expert and linear-router accounting."""
    p = dense_ffn_cost(8, 32, 4)["params"]
    rows = []
    for e in (8, 16):
        router = torch.nn.Linear(8, e, bias=False)
        rp = sum(w.numel() for w in router.parameters())
        assert rp == 8 * e
        rows.append((e*p, 2*p, 2/e, rp, e*p+rp, 2*p+rp))
    assert rows == [(4096, 1024, .25, 64, 4160, 1088),
                    (8192, 1024, .125, 128, 8320, 1152)]
    return rows


def main():
    extended_main()
    for e, row in zip((8, 16), bank_size()):
        stored, active, fraction, router, total, macs = row
        print(f"E={e}: stored={stored}, active={active}, fraction={fraction:.2e}")
        print(f"Router={router}; inclusive weights={total}, MACs/token={macs}")
    x, scores = story_inputs()
    experts = story_experts()
    one = trace_moe(x, scores, experts, k=1)
    check_trace(x, scores, one, k=1)
    torch.testing.assert_close(one.gates, torch.ones_like(one.gates))
    torch.testing.assert_close(one.branch[0, 0],
                               torch.tensor([2., 2.], dtype=x.dtype))
    print("K=1 ID", one.ids[0, 0].item(), "gate", sci(one.gates[0, 0], 1),
          "first row:", sci(one.branch[0, 0], 1))
    reshaped = trace_moe(x.reshape(2, 2, 2), scores, experts, k=2)
    torch.testing.assert_close(reshaped.branch.reshape(-1, 2),
                               hand_reference(), rtol=0, atol=1e-12)
    print("Reshaped branch:", reshaped.branch.shape)


if __name__ == "__main__":
    main()
