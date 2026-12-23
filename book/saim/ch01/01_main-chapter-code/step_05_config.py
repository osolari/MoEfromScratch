"""Section 1.5: describe the target configurations; no model allocation."""
DEFAULT = dict(n_layer=6, n_head=8, d_model=512, block_size=256,
               dense_prefix_layers=1, n_routed_experts=16,
               n_shared_experts=2, routed_experts_per_token=2,
               routed_expert_hidden_dim=512, shared_expert_hidden_dim=1024)
SMOKE = dict(n_layer=2, n_head=4, d_model=128, block_size=64,
             dense_prefix_layers=1, n_routed_experts=4,
             n_shared_experts=1, routed_experts_per_token=2,
             routed_expert_hidden_dim=128, shared_expert_hidden_dim=256)


def config_summary(config):
    if set(config) != set(DEFAULT):
        raise ValueError("Missing or unknown configuration field.")
    for name, value in config.items():
        minimum = 0 if name == "dense_prefix_layers" else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f"Invalid dimension: {name}")
    c = config
    if c["d_model"] % c["n_head"]:
        raise ValueError("Width must be divisible by head count.")
    if c["dense_prefix_layers"] >= c["n_layer"]:
        raise ValueError("Require at least one planned MoE block.")
    e, k = c["n_routed_experts"], c["routed_experts_per_token"]
    if k > e:
        raise ValueError("Cannot select more routed experts than exist.")
    n_moe = c["n_layer"] - c["dense_prefix_layers"]
    return dict(head_dim=c["d_model"] // c["n_head"],
                dense_layers=c["dense_prefix_layers"], moe_layers=n_moe,
                routed_fraction=k / e,
                routed_calls_per_token=n_moe * k,
                shared_calls_per_token=n_moe * c["n_shared_experts"])


def main():
    smoke, default = config_summary(SMOKE), config_summary(DEFAULT)
    print(f"{'Setting':24} {'Smoke':>10} {'Default':>10}")
    for key, a in smoke.items():
        b = default[key]
        spec = ">10.2e" if isinstance(a, float) else ">10d"
        print(f"{key:24} {a:{spec}} {b:{spec}}")
    assert config_summary(DEFAULT)["routed_calls_per_token"] == 10
    try:
        config_summary(dict(SMOKE, routed_experts_per_token=5))
    except ValueError:
        print("Invalid top-k rejected")
    else:
        raise AssertionError("Invalid configuration accepted.")


if __name__ == "__main__":
    main()
