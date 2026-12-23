"""Score four frozen Chapter 4 controls with ordinary Python arithmetic."""

import argparse
import json
from math import exp, fsum, log, isclose

from audit_frozen import before_last, ffn, head, packed_oracle, validation, weights


def nll(logits, target):
    peak = max(logits)
    return peak - logits[target] + log(fsum(exp(x - peak) for x in logits))


def select(row):
    scores = row[0], -row[0], row[1], -row[1]
    winner = max(range(4), key=scores.__getitem__)
    gate = 1 / fsum(exp(x - scores[winner]) for x in scores)
    return winner, gate


def audit():
    w = weights()
    totals = {k: [] for k in ("dense", "unit", "retained", "capped")}
    attempts, admitted = [0] * 4, [0] * 4
    changes = []
    for window, tokens in enumerate(validation()):
        u, z = before_last(tokens, w)
        choices = list(map(select, z))
        requests = [[pair] for pair in choices]
        # Dispatch independently of the eligibility trace below.
        logits = {
            "dense": [head(x, ffn(row, *w[17:20]), w) for x, row in zip(u, z, strict=True)],
            "unit": packed_oracle(u, z, [[(e, 1.0)] for e, _ in choices], w, 16),
            "retained": packed_oracle(u, z, requests, w, 16),
            "capped": packed_oracle(u, z, requests, w, 4),
        }
        used = [0] * 4
        for t, ((expert, _), y) in enumerate(zip(choices, tokens[1:], strict=True)):
            for name, output in logits.items():
                totals[name].append(nll(output[t], y))
            assert totals["dense"][-1] == totals["unit"][-1]
            attempts[expert] += 1
            delta = totals["capped"][-1] - totals["retained"][-1]
            if used[expert] < 4:
                admitted[expert] += 1
                assert delta == 0
            else:
                changes.append(delta)
            used[expert] += 1
    count = sum(attempts)
    means = {k: fsum(v) / count for k, v in totals.items()}
    cost = fsum(changes) / count
    assert isclose(means["capped"] - means["retained"], cost, abs_tol=1e-15)
    return dict(
        windows=window + 1,
        targets=count,
        mean_nll=means,
        attempts=attempts,
        admitted=admitted,
        unchanged=sum(admitted),
        rejected=len(changes),
        higher=sum(d > 0 for d in changes),
        lower=sum(d < 0 for d in changes),
        mean_capacity_cost=cost,
        per_rejection=fsum(changes) / len(changes),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = audit()
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        for case, value in result["mean_nll"].items():
            print(f"{case:10} {value:.8e} nats per target")
        print("Rejected", result["rejected"], "higher", result["higher"], "lower", result["lower"])
        print(
            f"Capacity cost {result['mean_capacity_cost']:.8e} across {result['targets']} targets"
        )
