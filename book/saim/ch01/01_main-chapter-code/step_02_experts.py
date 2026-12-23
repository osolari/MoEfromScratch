"""Section 1.2: reuse the FFN in a bank of selected experts."""
import torch
from moefs_display import show_row
from torch import nn
from step_01_dense import make_ffn, width8_inputs, dense_ffn_cost


def make_experts(d_model, hidden_dim, n_experts):
    return nn.ModuleList([
        make_ffn(d_model, hidden_dim)
        for _ in range(n_experts)
    ])


def example_scores(n_experts=4, dtype=torch.float32):
    if n_experts < 4:
        raise ValueError("Example requires at least four experts.")
    scores = torch.tensor([
        [0.9, 0.2, 0.8, 0.1],
        [0.1, 0.9, 0.2, 0.8],
        [0.8, 0.7, 0.3, 0.2],
        [0.2, 0.1, 0.9, 0.7],
    ], dtype=dtype)
    extra = -torch.arange(1, n_experts - 3, dtype=dtype)
    return torch.cat((scores, extra.expand(4, -1)), dim=1)


def select_experts(scores, k):
    if (scores.ndim != 2 or scores.shape[0] == 0
            or type(k) is not int or not 1 <= k <= scores.shape[1]
            or not scores.is_floating_point()
            or not torch.isfinite(scores).all()):
        raise ValueError("Expected finite scores (N,E), 1 <= K <= E.")
    return scores.topk(k, dim=-1).indices


def selected_outputs(x, experts, ids):
    if x.ndim != 3 or any(n == 0 for n in x.shape):
        raise ValueError("Expected nonempty input (B,T,D).")
    flat = x.reshape(-1, x.shape[-1])
    if (ids.ndim != 2 or ids.shape[0] != flat.shape[0]
            or ids.shape[1] == 0 or ids.dtype != torch.long
            or ids.device != x.device
            or (ids < 0).any() or (ids >= len(experts)).any()
            or (ids.sort(-1).values.diff(dim=-1) == 0).any()):
        raise ValueError("Expected distinct valid IDs (N,K).")
    rows = []
    for token, selected in zip(flat, ids):
        outputs = [experts[int(e)](token) for e in selected]
        rows.append(torch.stack(outputs))
    return torch.stack(rows)  # (N,K,D)


def equal_mix(x, experts, ids):
    u = selected_outputs(x, experts, ids)
    return u.mean(dim=1).reshape_as(x)


def main():
    torch.manual_seed(2026)
    x = width8_inputs()
    experts = make_experts(8, 32, 4)
    ids = select_experts(example_scores(), 2)
    f = equal_mix(x, experts, ids)
    print("IDs:", ids.tolist())
    print("Branch shape:", f.shape)
    show_row("Equal mix row 0", f[0, 0])
    experts.extend(make_experts(8, 32, 12))
    ids_large = select_experts(example_scores(16), 2)
    assert torch.equal(ids, ids_large)
    torch.testing.assert_close(f, equal_mix(x, experts, ids_large))
    p = dense_ffn_cost(8, 32, 4)["params"]
    for e in (4, 16):
        stored = sum(w.numel() for m in experts[:e]
                     for w in m.parameters())
        assert stored == e * p
        print(e, "experts:", stored, "weights;",
              ids.numel() * p, "expert MACs/batch")


if __name__ == "__main__":
    main()
