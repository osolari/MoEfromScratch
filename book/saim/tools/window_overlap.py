"""Count matching complete Chapter 2 windows, without training or PyTorch."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random


def make_split(seed):
    # Reproduce the grammar independently, then verify against the saved split.
    sentences = product("ada ben cal dia eli flo gus han".split(),
                        "sees finds holds likes".split(),
                        "red blue gold gray".split(), "fox cat dog bird".split())
    docs = [f"{a} {b} a {c} {d}.\n" for a, b, c, d in sentences]
    random.Random(seed).shuffle(docs)
    return [docs[:400], docs[400:]]


def spans(docs, width):
    return [s[i:i + width] for s in docs for i in range(len(s) - width + 1)]


def main():
    root = Path(__file__).resolve().parents[1]
    record = json.loads((root / "reference/ch02/metrics.json").read_text())
    split = make_split(record["split_seed"])
    if sha256(json.dumps(split).encode()).hexdigest() != record["split_sha256"]:
        raise ValueError("Document split differs from the saved run")
    train, valid = split
    width = record["config"]["context"] + 1
    pool = set(spans(train, width))
    held = spans(valid, width)
    common = sum(row in pool for row in held)
    print("Shared documents:", len(set(train) & set(valid)))
    print(f"Validation rows in training pool: {common}/{len(held)} "
          f"(fraction {common / len(held):.2e})")
    print("Validation rows absent from pool:", len(held) - common)
    print(f"Distinct validation windows in pool: "
          f"{len(pool & set(held))}/{len(set(held))}")


if __name__ == "__main__":
    main()
