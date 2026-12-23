"""Section 1.1: bias-free, two-projection dense FFN cost accounting."""


def dense_ffn_cost(d_model: int, hidden_dim: int, n_tokens: int):
    if min(d_model, hidden_dim, n_tokens) <= 0:
        raise ValueError("Dimensions and token count must be positive.")
    params = 2 * d_model * hidden_dim
    macs_per_token = params
    return {
        "params": params,
        "macs_per_token": macs_per_token,
        "macs_batch": n_tokens * macs_per_token,
    }


if __name__ == "__main__":
    for hidden_dim in (16, 32, 64):
        print(f"H={hidden_dim}: {dense_ffn_cost(8, hidden_dim, 4)}")
