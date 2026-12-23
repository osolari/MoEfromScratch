import torch
from step_01_shared import requests, sci


def categories(tokens):
    vowels = tokens.new_tensor([3, 7, 11, 17, 23])
    label = torch.where(torch.isin(tokens, vowels), 1, 2)
    return label.masked_fill(tokens == 0, 0).flatten()


def usage(ids, labels, experts):
    n, k = ids.shape
    if not n or labels.shape != (n,) or labels.dtype != torch.long:
        raise ValueError("One integer category per token")
    if labels.min() < 0 or labels.max() >= 3:
        raise ValueError("Invalid category")
    flat = requests(ids, 1, experts)
    groups = labels.repeat_interleave(k)
    keys = groups * experts + flat
    count = keys.bincount(minlength=3*experts)
    counts = count.reshape(3, experts)

    totals = counts.double().sum(dim=1, keepdim=True)
    shares = counts / totals.clamp_min(1)
    marginal = counts.double().sum(dim=0) / totals.sum()
    distance = (shares - marginal).abs().sum(dim=1) / 2
    tv = (totals.flatten() * distance).sum() / (n*k)
    return counts, shares, tv


if __name__ == "__main__":
    labels = torch.tensor([0, 0, 1, 1])
    a, b = [0, 1], [2, 3]
    for pairs in ([a, a, b, b], [a, b, a, b]):
        ids = torch.tensor(pairs)
        counts, shares, tv = usage(ids, labels, 4)
        print("Loads", counts.sum(dim=0).tolist())
        print("First group", sci(shares[0], 2))
        print("Weighted TV", sci(tv, 2))
