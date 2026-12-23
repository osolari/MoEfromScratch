"""Enumerate every arrival order and sweep a fixed logit gap using scalar arithmetic."""
import argparse
import csv
from itertools import permutations
from math import exp, fsum, isclose
from pathlib import Path
from check_math import A, PAIRS, trial, check


def orders():
    for c in (1, 2):
        for order in permutations(range(4)):
            paths, r = trial([A[n] for n in order], 2, c)
            # Determine each rank again by looking at the prefix before this ID.
            lost = []
            for pos, n in enumerate(order):
                for j, e in enumerate(PAIRS[n]):
                    rank = sum(e in PAIRS[prev] for prev in order[:pos])
                    check(paths[pos][j][2] == (rank < c))
                    if rank >= c:
                        lost.append(A[n][e])
            check(len(lost) == r["dropped"] and isclose(sum(lost)/400, r["lost"]))
            yield (c, "".join(map(str, order)), len(lost), r["partial"],
                   r["empty"], sum(lost)/400)


def shift():
    # l_0 = t and l_1 = t - 1. Evaluate the ratio without using log-sigmoid.
    for n in range(-48, 49):
        t = n/4
        a = 1/(1+exp(-t))
        b = 1/(1+exp(1-t))
        w = a/(a+b)
        slope = w*(1-w)*(b-a)
        def ratio(s):
            return (1+exp(1-s))/(2+exp(-s)+exp(1-s))
        h = 1.e-4
        check(isclose(ratio(t), w, abs_tol=1e-15, rel_tol=0))
        check(abs((ratio(t+h)-ratio(t-h))/(2*h)-slope)<1.e-9)
        yield (t, w, 1/(1+exp(-1)), slope)


def run(folder):
    data = list(orders())
    scores = list(shift())
    if folder:
        folder.mkdir(parents=True, exist_ok=False)
        for name, fields, rows in [
            ("orders", "c order dropped partial empty lost", data),
            ("shift", "t sigmoid_gate softmax_gate slope", scores)]:
            with (folder/(name+".csv")).open("x", newline="") as fh:
                writer = csv.writer(fh, lineterminator="\n")
                writer.writerow(fields.split())
                writer.writerows(rows)
    for c in (1, 2):
        rows = [row for row in data if row[0] == c]
        lost = [row[-1] for row in rows]
        # A request survives with probability min(1, c/load) under a uniform order.
        means = []
        for e in range(4):
            values = [row[e]/100 for row, pair in zip(A,PAIRS) if e in pair]
            means.append(fsum(values)*max(0,1-c/len(values)))
        check(isclose(fsum(lost)/24,fsum(means)/4))
        print(f"c={c}  orders {len(rows)}  empty=1 {sum(row[4]==1 for row in rows)}"
              f"  empty=2 {sum(row[4]==2 for row in rows)}")
        print(f"Lost mass  min {min(lost):.4e}  mean {fsum(lost)/24:.4e}"
              f"  max {max(lost):.4e}")
    print("Shift grid:", len(scores), "points  max slope error < 1e-09")
    for t,w,p,s in scores[::24]:
        print(f"t {int(t):3d}  gate {w:.5e}  softmax {p:.5e}  slope {s:.4e}")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path)
    run(p.parse_args().output)
