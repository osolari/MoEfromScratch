"""Sections 1.4--1.6: observable routing interface and target configurations.

No decoder, learned router, or production dispatch is implemented here.
The trace wraps the executed Section 1.3 fixed-affinity example.
"""
from typing import NamedTuple
import torch
from tiny_routing_story import topk_gates, weighted_ffn


class RoutingTrace(NamedTuple):
    ids: torch.Tensor
    gates: torch.Tensor
    branch: torch.Tensor


def trace_moe(x, scores, experts, k):
    """x (B,T,D), scores (B*T,E); return routing decisions and FFN branch."""
    if x.ndim != 3 or any(n == 0 for n in x.shape):
        raise ValueError("Expected nonempty (B,T,D) input.")
    b, t, _ = x.shape
    if scores.shape != (b * t, len(experts)):
        raise ValueError("Expected one affinity per token and available expert.")
    ids, gates = topk_gates(scores, k)
    branch = weighted_ffn(x, experts, ids, gates)
    return RoutingTrace(ids, gates, branch)


# Target shapes, not trained models. Smoke inherits one dense prefix layer.
DEFAULT = dict(n_layer=6, n_head=8, d_model=512, block_size=256,
               dense_prefix_layers=1, n_routed_experts=16,
               n_shared_experts=2, routed_experts_per_token=2,
               routed_expert_hidden_dim=512, shared_expert_hidden_dim=1024)
SMOKE = dict(n_layer=2, n_head=4, d_model=128, block_size=64,
             dense_prefix_layers=1, n_routed_experts=4,
             n_shared_experts=1, routed_experts_per_token=2,
             routed_expert_hidden_dim=128, shared_expert_hidden_dim=256)


def config_summary(config):
    """Check planned dimensions; count layers and calls, not FLOPs/parameters."""
    if set(config) != set(DEFAULT):
        raise ValueError("Missing or unknown configuration field.")
    for name, value in config.items():
        minimum = 0 if name == 'dense_prefix_layers' else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f"Invalid integer dimension: {name}")
    c = config
    if c['d_model'] % c['n_head']:
        raise ValueError("Width must be divisible by attention head count.")
    if c['dense_prefix_layers'] >= c['n_layer']:
        raise ValueError("Require at least one planned MoE block.")
    if c['routed_experts_per_token'] > c['n_routed_experts']:
        raise ValueError("Cannot choose more routed experts than exist.")
    n_moe = c['n_layer'] - c['dense_prefix_layers']
    return dict(head_dim=c['d_model'] // c['n_head'],
                dense_layers=c['dense_prefix_layers'], moe_layers=n_moe,
                routed_fraction=c['routed_experts_per_token'] / c['n_routed_experts'],
                routed_calls_per_token=n_moe * c['routed_experts_per_token'],
                shared_calls_per_token=n_moe * c['n_shared_experts'])


def check_trace(x, scores, trace, k):
    """Check the shape and routing contract of this fixed-affinity variant.

    This checks selected-score alignment, but not the expert arithmetic.
    Use an independent numerical oracle to check the branch output itself.
    """
    b, t, d = x.shape
    n = b * t
    assert scores.ndim == 2 and scores.shape[0] == n
    assert 1 <= k <= scores.shape[1]
    assert trace.ids.shape == trace.gates.shape == (n, k)
    assert trace.ids.dtype == torch.long
    assert trace.branch.shape == (b, t, d)
    assert trace.branch.dtype == x.dtype
    assert torch.isfinite(trace.branch).all()
    assert ((trace.ids >= 0) & (trace.ids < scores.shape[1])).all()
    assert (trace.ids.sort(-1).values.diff(dim=-1) != 0).all()
    selected = scores.gather(1, trace.ids)
    # Sorted score multiset avoids assuming a particular tie order.
    best = scores.sort(dim=-1, descending=True).values[:, :k]
    assert torch.equal(selected.sort(dim=-1, descending=True).values, best)
    assert torch.isfinite(trace.gates).all() and (trace.gates >= 0).all()
    assert (selected.sum(-1) > 0).all()
    torch.testing.assert_close(trace.gates, selected / selected.sum(-1, keepdim=True))
    torch.testing.assert_close(trace.gates.sum(-1), torch.ones_like(trace.gates[:, 0]))
