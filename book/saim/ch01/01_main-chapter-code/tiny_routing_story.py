"""Section 1.3: fixed positive affinities and a hand-computable top-2 MoE.

The experts reuse the preceding section's bias-free ReLU FFNs. Width 2,
hidden width 2 and diagonal second projections make the arithmetic visible.
This is not a learned router, an optimized dispatch kernel or the final model.
"""
import torch
from moefs_display import sci
from conditional_compute import example_scores, make_experts

TOKENS = ("cat", "sat", "code", "runs")


def topk_gates(scores, k):
    """Return distinct zero-based expert IDs and normalized nonnegative gates.

    scores: (N, E), finite nonnegative floating-point affinities.
    Returns (N, K) IDs, (N, K) gates; ties follow torch.topk's policy.
    """
    if (scores.ndim != 2 or scores.shape[0] == 0
            or not isinstance(k, int) or isinstance(k, bool)
            or not 1 <= k <= scores.shape[1]):
        raise ValueError("Expected nonempty (N,E) scores and integer 1 <= k <= E.")
    if not scores.is_floating_point() or not torch.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("Affinities must be finite nonnegative floats.")
    values, ids = scores.topk(k, dim=-1)
    normalizer = values.sum(dim=-1, keepdim=True)
    if not torch.isfinite(normalizer).all() or (normalizer <= 0).any():
        raise ValueError("Each selected score sum must be finite and positive.")
    gates = values / normalizer
    return ids, gates


def weighted_ffn(x, experts, ids, gates):
    """Selected-expert sum; x (B,T,D), IDs/gates (B*T,K), output (B,T,D)."""
    if x.ndim != 3 or any(n == 0 for n in x.shape):
        raise ValueError("Expected nonempty (B,T,D) input.")
    flat = x.reshape(-1, x.shape[-1])
    if (ids.ndim != 2 or ids.shape != gates.shape or ids.shape[1] == 0
            or ids.shape[0] != flat.shape[0] or ids.dtype != torch.long
            or ids.device != x.device or gates.device != x.device):
        raise ValueError("Expected aligned (N,K) IDs and gates on input device.")
    if (ids < 0).any() or (ids >= len(experts)).any() or (ids.sort(-1).values.diff(dim=-1) == 0).any():
        raise ValueError("Each row must contain distinct valid expert IDs.")
    if (not gates.is_floating_point() or not torch.isfinite(gates).all()
            or (gates < 0).any() or not torch.allclose(gates.sum(-1), torch.ones_like(gates[:, 0]))):
        raise ValueError("Gates must be finite, nonnegative and sum to one per row.")
    rows = []
    for token, selected, weights in zip(flat, ids, gates):
        outputs = torch.stack([experts[int(e)](token) for e in selected])
        rows.append((weights[:, None] * outputs).sum(dim=0))
    return torch.stack(rows).reshape_as(x)


def story_inputs():
    """Hand-chosen feature vectors and the previous section's score matrix."""
    x = torch.tensor([[[2., 1.], [1., 2.], [3., 1.], [1., 3.]]], dtype=torch.float64)
    # Recover the exact teaching tenths before using float64 arithmetic.
    scores = (example_scores().double() * 10).round() / 10
    return x, scores


def story_experts():
    """W1=I, W2 diagonal; ReLU leaves these positive example inputs intact."""
    # Isolate the RNG used by the constructor; every weight is overwritten.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        experts = make_experts(2, 2, 4).double()
    with torch.no_grad():
        for expert, scales in zip(experts, ((1, 2), (2, 1), (3, 1), (1, 3))):
            expert[0].weight.copy_(torch.eye(2, dtype=torch.float64))
            expert[2].weight.copy_(torch.diag(torch.tensor(scales, dtype=torch.float64)))
    return experts


def routing_story():
    x, scores = story_inputs()
    experts = story_experts()
    ids, gates = topk_gates(scores, k=2)
    y = weighted_ffn(x, experts, ids, gates)
    print("ID pair  Normalized gates         Output")
    for pair, g, out in zip(ids, gates, y.reshape(-1, 2)):
        print(f"{pair.tolist()}   {sci(g):25}{sci(out)}")
    return y


if __name__ == "__main__":
    routing_story()
