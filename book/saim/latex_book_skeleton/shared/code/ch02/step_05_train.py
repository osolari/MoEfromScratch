import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter
import torch
from torch.nn import functional as F
from step_01_data import ALPHABET, batch, decode, documents, encode, windows
from step_04_model import Config, DenseLM


def loss_fn(logits, targets, reduction="mean"):
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                           targets.reshape(-1), reduction=reduction)


@torch.no_grad()
def evaluate(model, rows):
    if rows.ndim != 2 or len(rows) == 0 or rows.size(1) < 2:
        raise ValueError("Expected windows with at least one target")
    was_training = model.training
    model.eval()
    try:
        total = 0.0
        for r in rows.split(64):
            total += loss_fn(model(r[:, :-1]), r[:, 1:], "sum").item()
        return total / (len(rows) * (rows.size(1) - 1))
    finally:
        model.train(was_training)


@torch.no_grad()
def generate(model, prompt, count, generator):
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("Expected a nonempty prompt")
    if type(count) is not int or count < 0:
        raise ValueError("Expected a nonnegative integer count")
    ids = encode(prompt).reshape(1, -1)
    was_training = model.training
    model.eval()
    try:
        for _ in range(count):
            logits = model(ids[:, -model.cfg.context:])[:, -1]
            next_id = torch.multinomial(logits.softmax(-1), 1,
                                        generator=generator)
            ids = torch.cat([ids, next_id], dim=1)
        return decode(ids[0])
    finally:
        model.train(was_training)


def train(steps=200):
    torch.manual_seed(21)
    torch.set_num_threads(1)
    cfg = Config()
    model = DenseLM(cfg)
    train_docs, valid_docs = documents()
    tr = windows(train_docs, cfg.context)
    va = windows(valid_docs, cfg.context)
    rng = torch.Generator().manual_seed(22)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003,
                                  weight_decay=0.01)
    history = []
    update_seconds = 0.0
    for step in range(steps + 1):
        if step % 50 == 0 or step == steps:
            entry = {"step": step, "train_nll": evaluate(model, tr),
                     "valid_nll": evaluate(model, va),
                     "sample": generate(model, "ada ", 24,
                                        torch.Generator().manual_seed(23))}
            history.append(entry)
            print(f"{step:3d}: train {entry['train_nll']:.4e}, "
                  f"valid {entry['valid_nll']:.4e}")
            print("     sample:", repr(entry["sample"]))
        if step == steps:
            break
        start = perf_counter()
        x, y = batch(tr, 16, rng)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        update_seconds += perf_counter() - start
    record = {"config": asdict(cfg), "alphabet": ALPHABET,
              "steps": steps, "batch_size": 16, "lr": 0.003,
              "weight_decay": 0.01, "seed": 21, "batch_seed": 22,
              "split_seed": 17, "sample_seed": 23,
              "train_windows": len(tr), "valid_windows": len(va),
              "train_documents": len(train_docs),
              "valid_documents": len(valid_docs),
              "split_sha256": hashlib.sha256(json.dumps(
                  [train_docs, valid_docs]).encode()).hexdigest(),
              "history": history, "torch": str(torch.__version__),
              "update_seconds": update_seconds}
    return model, record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("dense_run"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    model, record = train()
    torch.save(model.state_dict(), args.output / "weights.pt")
    (args.output / "metrics.json").write_text(json.dumps(record, indent=2))
