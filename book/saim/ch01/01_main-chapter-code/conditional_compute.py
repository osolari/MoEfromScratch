"""Section 1.2: fixed-score conditional computation, not a trained router."""
from cost_estimate import dense_ffn_cost
import torch
from torch import nn


def select_experts(scores, k):
    # One row per token, one column per available expert.
    if scores.ndim != 2 or not 1 <= k <= scores.shape[1]:
        raise ValueError("Expected (N, E) scores and 1 <= k <= E.")
    return scores.topk(k, dim=-1).indices


def expert_cost(d_model, hidden_dim, n_tokens, n_experts, k):
    """Counts expert projection weights and forward MACs, excluding router."""
    if not 1 <= k <= n_experts:
        raise ValueError("Expected 1 <= k <= E.")
    one = dense_ffn_cost(d_model, hidden_dim, n_tokens)
    p = one["params"]
    return {
        "total_expert_weights": n_experts * p,
        "active_expert_weights_per_token": k * p,
        "active_expert_fraction": k / n_experts,
        "expert_macs_per_token": k * p,
        "expert_macs_batch": k * one["macs_batch"],
        "linear_router_weights_and_macs_per_token": d_model * n_experts,
    }


def make_experts(d_model, hidden_dim, n_experts):
    return nn.ModuleList([
        nn.Sequential(nn.Linear(d_model, hidden_dim, bias=False),
                      nn.ReLU(),
                      nn.Linear(hidden_dim, d_model, bias=False))
        for _ in range(n_experts)
    ])


def conditional_ffn(x, experts, ids):
    """A deliberately slow, readable oracle; only selected experts execute.

    x: (B,T,D); ids: (B*T,K), distinct valid IDs per row from select_experts.
    Equal averaging is a local teaching choice; learned gates come later.
    """
    if x.ndim != 3:
        raise ValueError("Expected (B,T,D) input.")
    flat = x.reshape(-1, x.shape[-1])
    if ids.ndim != 2 or ids.shape[0] != flat.shape[0] or ids.shape[1] == 0:
        raise ValueError("Expected one nonempty selection row per token.")
    if ids.dtype != torch.long or torch.any(ids < 0) or torch.any(ids >= len(experts)):
        raise ValueError("Expert IDs must be valid integer indices.")
    if torch.any(ids.sort(dim=-1).values.diff(dim=-1) == 0):
        raise ValueError("A token must select distinct experts.")
    rows = []
    for token, selected in zip(flat, ids):
        outputs = [experts[int(e)](token) for e in selected]
        rows.append(torch.stack(outputs).mean(dim=0))
    return torch.stack(rows).reshape_as(x)


def example_scores(n_experts=4):
    if n_experts < 4:
        raise ValueError("This example requires at least four experts.")
    scores = torch.tensor([[0.9, 0.2, 0.8, 0.1],
                           [0.1, 0.9, 0.2, 0.8],
                           [0.8, 0.7, 0.3, 0.2],
                           [0.2, 0.1, 0.9, 0.7]])
    extra = -torch.arange(1, n_experts - 3, dtype=scores.dtype)
    return torch.cat((scores, extra.expand(4, -1)), dim=1)


def routing_example():
    scores = example_scores()
    k = 2
    ids = select_experts(scores, k)
    print(ids)
    print(f"Active expert fraction: {k / scores.shape[1]:.2e}")
    return ids


if __name__ == "__main__":
    routing_example()
