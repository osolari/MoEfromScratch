import argparse
import csv
from copy import deepcopy
from pathlib import Path
import torch
from torch.nn.functional import cross_entropy
from torch.testing import assert_close
from step_01_shared import dispatch, documents, load_dense, windows
from step_02_bank import FINE, copy_slice
from step_03_layer import MiniDeepSeekMoELayer
from step_04_combine_paths import branches
from step_05_usage import categories, sci, usage


def validation():
    _, valid = documents(seed=17)
    return windows(valid, 16)[0:78:11]


@torch.no_grad()
def convert(dense, swap=False):
    model = deepcopy(dense)
    block = model.blocks[-1]
    source = block.ffn
    layer = MiniDeepSeekMoELayer(FINE, c=16)
    layer.to(source.down.weight)
    copy_slice(layer.shared.experts[0], source, 0)
    for e, expert in enumerate(layer.bank):
        group = e // 2
        start = 32 + 16 * (1-group if swap else group)
        copy_slice(expert, source, start, scale=2.)

    w = layer.router.weight
    w.zero_()
    w[0, 0], w[1, 0] = 1, -1
    w[2, 1], w[3, 1] = 1, -1
    block.ffn = layer
    return model.requires_grad_(False).eval()


@torch.no_grad()
def study(dense, rows):
    if rows.shape != (8, 17):
        raise ValueError("Use eight windows of 17 IDs")
    x = rows[:, :-1]
    targets = rows[:, 1:].reshape(-1)
    model = convert(dense)
    a = model.blocks[0](model.embed(x))
    block = model.blocks[1]
    u = a + block.attn(block.norm1(a))
    z = block.norm2(u)
    layer = block.ffn
    p = layer.parts(z)
    ids, w = p.ids, p.gates
    assert p.keep.all()
    assert ((ids < 2).sum(1) == 1).all()

    def head(f):
        return model.head(model.norm(u + f))

    def losses(logits):
        return cross_entropy(logits.flatten(0, 1), targets,
                             reduction="none")

    half = torch.full_like(w, .5)
    r, _ = dispatch(z, layer.bank, ids, half, 16)
    equal = p.shared + r
    f = dense.blocks[-1].ffn(z)
    assert_close(equal, f, atol=1e-10, rtol=0)
    baseline = dense(x)
    assert_close(head(equal), baseline, atol=1e-10, rtol=0)
    values = dict(baseline=losses(baseline),
                  equal=losses(head(equal)))

    for name, left, right in (("both", True, True),
                              ("shared", True, False),
                              ("routed", False, True),
                              ("neither", False, False)):
        f = branches(p.shared, p.routed, left, right)
        if name == "both":
            assert_close(head(f), model(x), atol=1e-10, rtol=0)
        values[name] = losses(head(f))

    swapped = convert(dense, swap=True)
    q = swapped.blocks[-1].ffn.parts(z)
    assert torch.equal(q.ids, ids) and torch.equal(q.gates, w)
    values["swapped"] = losses(swapped(x))
    return categories(x), ids, w, values


def save(path, labels, ids, w, values):
    with path.open("x", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(["window", "position", "category", "first",
                      "second", "gate", *values])
        for i, (a, b) in enumerate(ids.tolist()):
            nll = [v[i].item() for v in values.values()]
            out.writerow([*divmod(i, 16), labels[i].item(),
                          a, b, w[i, 0].item(), *nll])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=Path("decoder.csv"))
    args = parser.parse_args()
    data = study(load_dense(), validation())
    labels, ids, w, values = data
    counts, shares, tv = usage(ids, labels, 4)
    print("Requests", counts.tolist(), "TV", sci(tv, 5))
    for name, nll in values.items():
        print(name, sci(nll.mean(), 7))
    save(args.output, *data)
