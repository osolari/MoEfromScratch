import argparse
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from step_01_requests import documents, load_dense, previous
from step_01_requests import sci, windows
from step_04_combine import dispatch
from step_05_check import difference


class Branch(nn.Module):
    def __init__(self, layer, c):
        super().__init__()
        self.layer, self.c = layer, c
        self.record = None

    def forward(self, z):
        ids, w = self.layer.router(z)
        bank = self.layer.experts
        c = z.size(1) if self.c is None else self.c
        f, keep = dispatch(z, bank, ids, w, c)
        if self.record is not None:
            self.record((ids, w, keep))
        return f


def converted(dense, c=None):
    model = previous(dense, c)
    block = model.blocks[-1]
    block.ffn = Branch(block.ffn.layer, c)
    return model.train(dense.training)


def run_pair(dense, x, c):
    slow, fast = previous(dense, c), converted(dense, c)
    windows_seen, batch_seen = [], []

    def save(module, inputs, output):
        windows_seen.append(output[1:])

    old = slow.blocks[-1].ffn.layer
    new = fast.blocks[-1].ffn
    handle = old.register_forward_hook(save)
    new.record = batch_seen.append
    try:
        expected = slow(x)
        logits = fast(x)
    finally:
        handle.remove()
        new.record = None

    assert len(windows_seen) == len(x) and len(batch_seen) == 1
    ids, w, keep = batch_seen[0]
    before = [torch.cat(col) for col in zip(*windows_seen)]
    assert torch.equal(ids, before[0])
    difference(w, before[1])
    assert torch.equal(keep, before[2])
    error = difference(logits, expected)
    return logits, w, keep, error


@torch.no_grad()
def evaluate(dense, rows):
    x = rows[:, :-1]
    targets = rows[:, 1:].reshape(-1)
    results = {}
    for c in (None, 8, 4):
        out, w, keep, error = run_pair(dense, x, c)
        if c is None:
            difference(out, dense(x))
        loss = F.cross_entropy(out.flatten(0, 1), targets)
        paths = keep.sum(1)
        assert len(paths) == targets.numel()
        key = "full" if c is None else str(c)
        results[key] = dict(
            nll=loss.item(), targets=targets.numel(),
            dropped=(~keep).sum().item(),
            partial=(paths == 1).sum().item(),
            empty=(paths == 0).sum().item(),
            lost=w[~keep].sum().item() / len(paths),
            max_abs_error=error)
        print(key, "nll", sci(loss, 6), "error", sci(error, 2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=Path("decoder.json"))
    dest = parser.parse_args().output
    dense = load_dense()
    _, valid = documents(seed=17)
    rows = windows(valid, dense.cfg.context)
    assert rows.shape == (643, 17)
    results = evaluate(dense, rows)
    with dest.open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
