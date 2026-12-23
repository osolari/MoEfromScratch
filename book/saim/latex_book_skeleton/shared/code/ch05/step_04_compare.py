import argparse
import json
from pathlib import Path
import random
import torch
from step_01_paths import example, sci
from step_02_gates import route
from step_03_combine import admit


def measure(ids, w, keep, experts):
    n, k = ids.shape
    loads = ids.flatten().bincount(minlength=experts)
    p = loads[loads > 0].double() / (n * k)
    surviving = keep.sum(1)
    some = (surviving > 0) & (surviving < k)
    drops = (~keep).sum().item()
    assert surviving.sum().item() + drops == n * k
    return dict(loads=loads.tolist(), dropped=drops,
                partial=some.sum().item(),
                empty=(surviving == 0).sum().item(),
                entropy=-(p * p.log()).sum().item(),
                lost=w[~keep].double().sum().item() / n,
                peak=w.amax(1).double().mean().item())


def compare(a):
    n, experts = a.shape
    if n % experts:
        raise ValueError("Use whole slots for both settings")
    base = n // experts
    report = []
    for k in (1, 2):
        ids, w = route(a, k)
        for c in (base, 2 * base):
            keep = admit(ids, experts, c)
            stats = measure(ids, w, keep, experts)
            report.append(dict(k=k, c=c, **stats))
            print(k, c, stats["loads"], stats["dropped"],
                  stats["partial"], stats["empty"],
                  sci(stats["lost"], 4))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=Path("comparison.json"))
    dest = parser.parse_args().output
    _, a = example()
    rng = random.Random(17)
    rows = [[rng.randint(1, 99) for _ in range(4)]
            for n in range(16)]
    print("K c loads  rejected partial empty lost_mass")
    sample = a.new_tensor(rows)
    data = dict(worked=compare(a), sampled=compare(sample))
    with dest.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
