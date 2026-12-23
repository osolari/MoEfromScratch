"""Section 1.3: replace the equal average with normalized gates."""
import torch
from moefs_display import sci
from step_02_experts import (
    make_experts, example_scores, select_experts, selected_outputs,
)


def story_inputs():
    x = torch.tensor([[[2., 1.], [1., 2.],
                       [3., 1.], [1., 3.]]], dtype=torch.float64)
    return x, example_scores(dtype=x.dtype)


def story_experts():
    experts = make_experts(2, 2, 4).double()
    scales = ((1, 2), (2, 1), (3, 1), (1, 3))
    with torch.no_grad():
        for expert, scale in zip(experts, scales):
            expert[0].weight.copy_(torch.eye(2, dtype=torch.float64))
            expert[2].weight.copy_(torch.diag(
                torch.tensor(scale, dtype=torch.float64)))
    return experts


def topk_gates(scores, k):
    ids = select_experts(scores, k)
    if (scores < 0).any():
        raise ValueError("Affinities must be nonnegative.")
    values = scores.gather(1, ids)
    total = values.sum(dim=1, keepdim=True)
    if not torch.isfinite(total).all() or (total <= 0).any():
        raise ValueError("Selected sums must be finite and positive.")
    return ids, values / total


def weighted_mix(x, experts, ids, gates):
    if (ids.ndim != 2 or ids.shape[1] == 0
            or ids.shape != gates.shape or gates.device != x.device
            or gates.dtype != x.dtype or not gates.is_floating_point()
            or not torch.isfinite(gates).all() or (gates < 0).any()
            or not torch.allclose(gates.sum(-1),
                                  torch.ones_like(gates[..., 0]))):
        raise ValueError("Expected aligned, normalized gates.")
    u = selected_outputs(x, experts, ids)  # (N,K,D)
    f = (gates[..., None] * u).sum(dim=1)  # (N,D)
    return f.reshape_as(x)


def hand_reference():
    return torch.tensor([[66/17, 26/17], [26/17, 66/17],
                         [66/15, 23/15], [34/16, 90/16]],
                        dtype=torch.float64)


def main():
    x, scores = story_inputs()
    experts = story_experts()
    ids, gates = topk_gates(scores, 2)
    f = weighted_mix(x, experts, ids, gates)
    torch.testing.assert_close(f.reshape(-1, 2), hand_reference())
    print("IDs      Gates                    Branch")
    for pair, g, row in zip(ids, gates, f.reshape(-1, 2)):
        print(f"{pair.tolist()}   {sci(g):25}{sci(row)}")
    u = selected_outputs(x, experts, ids)[0]
    correct = (gates[0, :, None] * u).sum(0)
    wrong = (gates[0] * u).sum(0)
    assert not torch.allclose(correct, wrong)
    print("Wrong broadcast:", sci(wrong))


if __name__ == "__main__":
    main()
