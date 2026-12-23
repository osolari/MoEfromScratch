"""Independent arithmetic checks of the Chapter 3 derivative identities.

This author-side check varies all eight router coefficients in turn. It uses
only scalar expressions for the example FFNs and never loads the decoder.
"""
import json
from math import exp, fsum
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dot(a, b):
    return fsum(x*y for x, y in zip(a, b, strict=True))


def sigmoid(x):
    return 1 / (1 + exp(-x))


def verify():
    spec = json.loads((Path(__file__).resolve().parents[1] / "book/saim/latex_book_skeleton/authoring/BOOK_PARAMETERS.json")
                      .read_text())["chapter3"]
    rows = [0, 1, 3]  # skip the cutoff tie
    x = [spec["rows"][i] for i in rows]
    delta = [[1., 3.], [-2., 1.], [3., -4.]]
    expected = [spec["ids"][i] for i in rows]
    w = spec["router"]
    slopes = [float(i+1) for i in range(4)]
    h = 1e-5

    def routes(weights):
        coeffs = []
        for n, z in enumerate(x):
            logits = [dot(z, weight) for weight in weights]
            ids = sorted(range(4), key=lambda e: -logits[e])[:2]
            require(ids == expected[n], "Perturbation changed membership or slot order")
            raw = [sigmoid(logits[i]) for i in ids]
            coeffs.append([a/fsum(raw) for a in raw])
        return coeffs

    def objective(weights, scales):
        pieces = []
        for ids, gates, z, upstream in zip(expected, routes(weights), x, delta, strict=True):
            for i, p in zip(ids, gates, strict=True):
                for d, a in enumerate(z):
                    pieces.append(upstream[d]*p*scales[i]*a*a*sigmoid(a))
        return fsum(pieces)

    # Derive a weight gradient using the full feature inner product.
    grad = [[0., 0.] for _ in w]
    for z, upstream, ids in zip(x, delta, expected, strict=True):
        scores = [sigmoid(dot(row, z)) for row in w]
        total = fsum(scores[i] for i in ids)
        g = [[s*a*a*sigmoid(a) for a in z] for s in slopes]
        f = [fsum(scores[i]*g[i][d] for i in ids)/total for d in range(2)]
        for i in ids:
            r = scores[i]*(1-scores[i])*dot(upstream, [u-v for u,v in zip(g[i], f)])/total
            for d in range(2):
                grad[i][d] += r*z[d]
    errors = []
    for i in range(4):
        for d in range(2):
            def nearby(shift):
                trial = [list(t) for t in w]
                trial[i][d] += shift
                return objective(trial, slopes)
            estimate = (nearby(h)-nearby(-h))/(2*h)
            errors.append(abs(estimate-grad[i][d]))
    require(max(errors)<1e-9, "Matrix gradient disagreement")

    # Vary an expert multiplier, one independent copy at a time. Separately
    # perturb the shared multiplier of one dense function with no routing.
    def dense(s):
        return fsum(u*s*a*a*sigmoid(a)
                    for z,v in zip(x, delta) for u,a in zip(v,z))
    copies = []
    for i in range(4):
        def one_copy(shift):
            trial = [1.]*4
            trial[i] += shift
            return objective(w, trial)
        copies.append((one_copy(h)-one_copy(-h))/(2*h))
    common = (dense(1+h)-dense(1-h))/(2*h)
    gap = abs(fsum(copies)-common)
    require(copies[3]==0 and len(set(copies))==4 and gap<1e-9, "Sum of copy gradients")
    return dict(method="scalar arithmetic, no model execution", rows=rows,
                upstream=delta, h=h, weight_entries=len(errors),
                max_abs_weight_error=max(errors), per_copy_derivatives=copies,
                dense_derivative=common, abs_gradient_sum_error=gap,
                stable_assignments=True, status="PASS")


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
