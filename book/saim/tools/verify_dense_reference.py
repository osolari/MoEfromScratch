"""Re-score the supplied Chapter 2 weights in PyTorch on the CPU.

Use the reader's decoder in double precision. Compare the complete training
and validation pools with the recorded run, then separate validation windows
by training-pool membership. No training or sampling occurs.
"""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
READER = ROOT / "ch02" / "01_main-chapter-code"
TOL = 1e-6
PROTOCOL = dict(steps=200, batch_size=16, lr=0.003, weight_decay=0.01,
                seed=21, batch_seed=22, sample_seed=23, split_seed=17,
                train_documents=400, valid_documents=112,
                train_windows=2301, valid_windows=643)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(root=ROOT):
    import torch

    # Import the same files used in the chapter, regardless of working directory.
    sys.path.insert(0, str(READER))
    try:
        from step_01_data import ALPHABET, documents, windows
        from step_04_model import Config, DenseLM
        from step_05_train import loss_fn
        from step_06_diagnostics import count_parameters, matmul_macs_per_token
    finally:
        sys.path.pop(0)

    folder = Path(root) / "reference" / "ch02"
    record = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    cfg = Config()
    check(record["config"] == asdict(cfg) and record["alphabet"] == ALPHABET,
          "Configuration or alphabet mismatch")
    check(all(record[k] == v for k, v in PROTOCOL.items()) and
          [entry["step"] for entry in record["history"]] == [0, 50, 100, 150, 200],
          "Training protocol mismatch")
    split = documents(record["split_seed"])
    digest = sha256(json.dumps(split).encode()).hexdigest()
    check(record["split_sha256"] == digest, "Split digest mismatch")
    check(set(split[0]).isdisjoint(split[1]), "Shared documents")

    path = folder / "weights.pt"
    model = DenseLM(cfg).cpu()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.double().eval()
    check(all(torch.isfinite(p).all().item() for p in model.parameters()),
          "Non-finite checkpoint")
    params = count_parameters(model)
    linear = sum(m.weight.numel() for m in model.modules()
                 if isinstance(m, torch.nn.Linear))
    matmul = matmul_macs_per_token(cfg, cfg.context)
    check((params, linear, matmul) == (23168, 21408, 23456), "Weight or MAC count")

    results = {}
    with torch.inference_mode():
        for name, docs in zip(("train", "valid"), split):
            rows = windows(docs, cfg.context)
            check(len(docs) == record[name + "_documents"] and
                  len(rows) == record[name + "_windows"], "Corpus counts")
            # One row per window, one column per target. The last batch can be
            # short, so averaging the individual batch means would bias the NLL.
            losses = torch.cat([
                loss_fn(model(r[:, :-1]), r[:, 1:], reduction="none")
                for r in rows.split(64)
            ]).reshape(len(rows), cfg.context)
            nll = losses.mean().item()
            saved = record["history"][-1][name + "_nll"]
            check(abs(nll - saved) < TOL, "NLL discrepancy for " + name)
            keys = list(map(tuple, rows.tolist()))
            distinct = set(keys)
            results[name] = dict(
                documents=len(docs), windows=len(rows), targets=losses.numel(),
                distinct_windows=len(distinct), nll=nll, perplexity=math.exp(nll),
                recorded_nll=saved, absolute_error=abs(nll - saved))
            if name == "train":
                pool = distinct
                continue

            # Keep all validation occurrences, including repeated windows.
            shared = torch.tensor([key in pool for key in keys], dtype=torch.bool)
            count = shared.sum().item()
            common = len(pool & distinct)
            check((count, common, len(distinct)) == (411, 239, 465), "Window overlap")
            results["overlap"] = dict(
                unit="Full 17-character window in training pool, irrespective of draws",
                shared_distinct=common, shared_occurrences=count,
                shared_nll=losses[shared].mean().item(),
                absent_occurrences=len(rows) - count,
                absent_nll=losses[~shared].mean().item())

        ids = torch.arange(cfg.context).unsqueeze(0)
        full = model(ids)
        errors = [(model(ids[:, :j]) - full[:, :j]).abs().max()
                  for j in range(1, cfg.context)]
        deviation = torch.stack(errors).max().item()
        check(deviation < TOL, "Truncating the suffix changed prefix logits")

    return dict(status="PASS", scope="Final weights, no retraining or sampling",
                python=platform.python_version(), torch=str(torch.__version__),
                device="cpu", evaluation_dtype="float64", absolute_tolerance=TOL,
                weights_sha256=sha256(path.read_bytes()).hexdigest(),
                split_sha256=digest, parameters=params, linear_macs_per_token=linear,
                matmul_macs_per_token=matmul,
                training_target_occurrences=record["steps"] * record["batch_size"] * cfg.context,
                max_prefix_logit_error=deviation, **results)


def print_summary(result):
    print(f"Parameters: {result['parameters']}   "
          f"Matrix MACs/token: {result['matmul_macs_per_token']}")
    for split in ("train", "valid"):
        row = result[split]
        print(f"{split:5}  {row['windows']:4d} windows  {row['targets']:5d} targets  "
              f"NLL {row['nll']:.5e}  abs. error {row['absolute_error']:.2e}")
    group = result["overlap"]
    print("Validation windows by membership in the training pool")
    for key in ("shared", "absent"):
        print(f"{key:6}  {group[key + '_occurrences']:3d} windows  "
              f"NLL {group[key + '_nll']:.5e}")
    print(f"Maximum prefix logit error: {result['max_prefix_logit_error']:.2e}")
    print("PASS  PyTorch CPU float64")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT,
                        help="Companion root containing reference/ch02/")
    parser.add_argument("--json", type=Path, metavar="FILE",
                        help="Save the full-precision report")
    args = parser.parse_args()
    import torch
    torch.set_num_threads(1)
    result = verify(args.root)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        with args.json.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print_summary(result)


if __name__ == "__main__":
    main()
