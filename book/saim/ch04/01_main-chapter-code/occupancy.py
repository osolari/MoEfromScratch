"""Exact equiprobable six-token experiment, separate from the model."""
import argparse
from collections import Counter
import csv
from itertools import product
from math import comb
from pathlib import Path


def enumerate_drops(n=6, experts=4):
    hist = {c: Counter() for c in range(1, n+1)}
    for ids in product(range(experts), repeat=n):
        loads = Counter(ids)
        for c, freq in hist.items():
            drops = sum(max(0, a-c) for a in loads.values())
            freq[drops] += 1
    for c, freq in hist.items():
        # Independent count from the binomial marginal for one expert.
        expected_sum = experts * sum((k-c)*comb(n, k)*(experts-1)**(n-k)
                                     for k in range(c+1, n+1))
        if (sum(freq.values()) != experts**n or
                sum(d*count for d,count in freq.items()) != expected_sum):
            raise ArithmeticError("Enumeration and marginal disagree")
        yield c, freq


def records():
    for c, freq in enumerate_drops():
        if c == 2 and freq != {0: 1440, 1: 1920, 2: 660, 3: 72, 4: 4}:
            raise ArithmeticError("Unexpected capacity-two histogram")
        for drops in range(6):
            yield c, drops, freq[drops]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path)
    destination = p.parse_args().csv
    rows = list(records())
    if destination:
        with destination.open("x", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["capacity", "drops", "sequences"])
            writer.writerows(rows)
    for c, freq in enumerate_drops():
        n = sum(freq.values())
        mean = sum(k * f for k, f in freq.items()) / n
        print(f"c={c}  P(any drop) {1-freq[0]/n:.5e}  mean drops {mean:.5e}")
