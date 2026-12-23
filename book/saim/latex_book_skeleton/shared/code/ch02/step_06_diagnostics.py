import argparse
import json
import hashlib
import math
from pathlib import Path
import torch
from step_01_data import documents, windows
from step_04_model import Config, DenseLM
from step_05_train import evaluate


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def matmul_macs_per_token(cfg, t):
    # Per token; explicit full T by T score and value products.
    d, h = cfg.width, cfg.hidden
    block = 4*d*d + 3*d*h + 2*t*d
    return cfg.layers*block + d*cfg.vocab


def compare_row(run):
    record = json.loads((run / "metrics.json").read_text())
    cfg = Config(**record["config"])
    model = DenseLM(cfg)
    model.load_state_dict(torch.load(run / "weights.pt", weights_only=True))
    torch.set_num_threads(1)
    split = documents(record["split_seed"])
    digest = hashlib.sha256(json.dumps(list(split)).encode()).hexdigest()
    if digest != record["split_sha256"]:
        raise ValueError("document split changed")
    valid = windows(split[1], cfg.context)
    nll = evaluate(model, valid)
    assert abs(nll - record["history"][-1]["valid_nll"]) < 1e-6
    row = {"variant": "dense", "parameters": count_parameters(model),
           "linear_macs_per_token": cfg.layers*(4*cfg.width**2 +
                                    3*cfg.width*cfg.hidden) + cfg.width*cfg.vocab,
           "matmul_macs_per_token": matmul_macs_per_token(cfg, cfg.context),
           "training_tokens": record["steps"]*record["batch_size"]*cfg.context,
           "valid_nll": nll, "valid_perplexity": math.exp(nll),
           "router_load": None, "dropped_assignments": None}
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, nargs="?", default=Path("dense_run"))
    args = parser.parse_args()
    row = compare_row(args.run)
    for key, value in row.items():
        if isinstance(value, float):
            places = 5 if key == "valid_nll" else 6
            value = f"{value:.{places}e}"
        print(f"{key}: {value}")
