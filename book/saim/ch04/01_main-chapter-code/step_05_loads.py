import argparse
import csv
from pathlib import Path
import subprocess
import sys
import torch
from moefs_display import sci
from step_01_top1 import ROOT, choose
from step_02_buckets import buckets
from step_04_capacity import admit


def counts(ids, keep, experts):
    if keep.shape != ids.shape or keep.dtype != torch.bool:
        raise ValueError("Expected one Boolean per ID")
    mask, _ = buckets(ids, experts)
    attempted = mask.sum(0)
    accepted = mask[keep].sum(0)
    dropped = mask[~keep].sum(0)
    assert torch.equal(accepted + dropped, attempted)
    return attempted, accepted, dropped


def summarize(logits, c):
    route = choose(logits)
    n, e = logits.shape
    mask, _ = buckets(route.ids, e)
    _, keep = admit(mask, c)
    a, b, d = counts(route.ids, keep, e)
    f = a.to(logits.dtype) / n
    nonzero = f[f > 0]
    entropy = -(nonzero * nonzero.log()).sum()
    ratio = a.max().item() * e / n
    mean = route.probs.mean(0)
    return a, b, d, mean, ratio, entropy.item()


def experiment(path):
    cases = {"balanced": [0, 1, 2, 3, 0, 1],
             "worked": [0, 1, 2, 1, 0, 1],
             "skewed": [0, 1, 2, 0, 0, 0],
             "collapsed": [0] * 6}
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["case", "expert", "attempted", "accepted",
                         "dropped", "mean_probability"])
        for name, ids in cases.items():
            logits = 2 * torch.eye(4, dtype=torch.float64)[ids]
            a, b, d, mean, ratio, h = summarize(logits, 2)
            print(name, a.tolist(), "drops", d.sum().item(),
                  "peak/mean", sci(ratio), "entropy", sci(h))
            if ratio > 2:
                print("Warning: peak exceeds twice the mean")
            for e in range(4):
                writer.writerow([name, e, a[e].item(), b[e].item(),
                                 d[e].item(), mean[e].item()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("loads"))
    folder = parser.parse_args().output
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "loads.csv"
    experiment(path)
    plot = ROOT / "tools" / "plot_ch04.py"
    subprocess.run([sys.executable, str(plot), str(path),
                    str(folder / "loads.pdf")], check=True)
