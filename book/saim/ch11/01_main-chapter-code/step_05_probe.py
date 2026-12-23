from itertools import combinations, permutations, product
import json
from pathlib import Path
from step_01_plan import E, T
from step_02_data import split, VERBS, NOUNS, decode

REF = Path(__file__).resolve().parents[2] / "reference/ch11"


def select(rows, seed, step, arm="bias"):
    found = [r for r in rows if (r["seed"], r["step"], r["arm"])
             == (seed, step, arm)]
    if len(found) != 1:
        raise ValueError("Expected one trace")
    return found[0]


def grid(trace, t):
    result = [[None]*4 for _ in VERBS]
    for i, row in enumerate(split()[1]):
        _, verb, noun = decode(row)[:-1].split()
        j, k = VERBS.index(verb), NOUNS.index(noun)
        pair = trace["ids"][i*T+t]
        result[j][k] = frozenset(pair)
    return result


def frequencies(g):
    return [[sum(e in row for row in group) for e in range(E)]
            for group in zip(*g)]


def overlap(g):
    score = 0
    for group in zip(*g):
        for left, right in combinations(group, 2):
            score += len(left & right)
    return score


def reference(g):
    observed = overlap(g)
    total = tail = size = 0
    options = [list(permutations(row)) for row in g[1:]]
    for others in product(*options):
        score = overlap([g[0], *others])
        total += score
        tail += score >= observed
        size += 1
    return observed, total/size, tail, size


if __name__ == "__main__":
    data = (REF / "probes.jsonl").read_text().splitlines()
    probes = list(map(json.loads, data))
    for step in (0, 48):
        trace = select(probes, 17, step)
        for t in (8, 9):
            obs, avg, tail, n = reference(grid(trace, t))
            print(step, t, obs, f"{avg:.3e}", tail, n)
