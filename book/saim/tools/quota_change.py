"""Locate all predictions affected by the fourteenth to fifteenth slot in Chapter 6."""

import argparse
import json
from math import fsum, isclose
from string import ascii_lowercase

from audit_frozen import before_last, packed_oracle, routes, validation, weights
from top1_audit import nll


def audit():
    w = weights()
    losses = {14: [], 15: []}
    changes = []
    for window, row in enumerate(validation()):
        u, z = before_last(row, w)
        pairs = [routes(x) for x in z]
        outputs = {c: packed_oracle(u, z, pairs, w, c) for c in losses}
        ranks = [0] * 4
        for t, (pair, target) in enumerate(zip(pairs, row[1:], strict=True)):
            restored = []
            for expert, gate in pair:
                ranks[expert] += 1
                if ranks[expert] == 15:
                    restored.append((expert, gate))
            for c, logits in outputs.items():
                losses[c].append(nll(logits[t], target))
            if not restored:
                assert outputs[14][t] == outputs[15][t]
                continue
            [(expert, gate)] = restored  # one additional path at each affected position
            lo, hi = losses[14][-1], losses[15][-1]
            changes.append(
                dict(
                    window=window,
                    position=t,
                    target=(" .\n" + ascii_lowercase)[target],
                    expert=expert,
                    gate=gate,
                    nll14=lo,
                    nll15=hi,
                    delta=hi - lo,
                )
            )
    total = len(losses[14])
    means = {c: fsum(v) / total for c, v in losses.items()}
    delta = fsum(r["delta"] for r in changes) / total
    assert isclose(means[15] - means[14], delta, abs_tol=1e-15)
    return dict(
        targets=total,
        mean_nll=means,
        restored=changes,
        decreases=fsum(min(r["delta"], 0) for r in changes),
        mean_change=delta,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = audit()
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        for row in result["restored"]:
            print(
                "{window:3d} {position:2d} {target!r} expert {expert} delta {delta:+.8e}".format(
                    **row
                )
            )
        print(f"Mean change {result['mean_change']:+.8e} nats per target")
