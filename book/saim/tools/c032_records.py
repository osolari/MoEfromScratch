"""Shared record, split and comparison checks for the C032 fixed controls."""
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
import gzip
import json
from math import isfinite
from pathlib import Path

from window_overlap import make_split, spans

BOOK = Path(__file__).resolve().parents[1]
REF = BOOK / 'reference'
PANEL = list(range(0, 78, 11))
TOL = 1e-10


def require(ok, what):
    if not ok:
        raise ValueError(what)


def close(a, b, what, tol=TOL):
    error = abs(a - b)
    require(isfinite(error) and error <= tol, f"{what} differs by {error}")
    return error


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def put(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def save(path, fields, rows):
    stream = StringIO()
    writer = csv.writer(stream, lineterminator='\n')
    fields = fields.split()
    writer.writerow(fields)
    count = 0
    for row in rows:
        row = list(row)
        require(len(row) == len(fields), f"wrong field count in {path.name}")
        require(all(isfinite(x) for x in row if isinstance(x, float)), path.name)
        writer.writerow(row)
        count += 1
    require(count > 0, "missing raw records")
    data = stream.getvalue().encode()
    with path.open('xb') as f:
        f.write(gzip.compress(data, mtime=0) if path.suffix == '.gz' else data)


def ordered_rows(docs, windows, seed=17):
    """Check independent generation, document disjointness and exact row order."""
    split = docs(seed)
    require(list(split) == make_split(seed), "document content or order")
    require(len(set(sum(split, []))) == 512 and list(map(len, split)) == [400, 112],
            "missing, duplicated or shared document")
    record = json.loads((REF/'ch02/metrics.json').read_text())
    if seed == 17:
        require(sha256(json.dumps(split).encode()).hexdigest() == record['split_sha256'],
                "different training corpus")
    rows = [windows(group, 16) for group in split]
    for docs_in_split, batch in zip(split, rows, strict=True):
        independent = [[record["alphabet"].index(c) for c in s] for s in spans(docs_in_split, 17)]
        require(batch.tolist() == independent, 'shifted or reordered windows')
    if seed == 17:
        require(list(map(len, rows)) == [2301, 643], "wrong split lengths")
    return split, rows


def loss(logits, targets):
    require(logits.shape == (*targets.shape, 29), 'loss denominator')
    result = logits.logsumexp(-1) - logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    require(result.isfinite().all(), 'nonfinite NLL')
    return result


def grid(rows, axes):
    """Validate the Cartesian product before using any keyed comparison."""
    expected = set(product(*axes.values()))
    found = {}
    for row in rows:
        key = tuple(row[name] for name in axes)
        require(key in expected and key not in found, f"unexpected or duplicate cell {key}")
        found[key] = row
    require(found.keys() == expected, f"missing cells: {expected - found.keys()}")
    return found


def match(expected, actual, fields):
    error = 0.
    for k in fields:
        a, b = expected[k], actual[k]
        if k in ('m0', 'm1', 'm2', 'm3', 'dropped', 'empty', 'first', 'second', 'category'):
            require(int(a) == float(a) == float(b), f"discrete difference in {k}")
        else:
            error = max(error, close(float(a), float(b), k))
    return error
