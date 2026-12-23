from itertools import product
from pathlib import Path
from random import Random
from string import ascii_lowercase
from step_01_plan import B, T

ABC = " .\n" + ascii_lowercase
NAMES = ("ada", "ben", "cal", "dia")
VERBS = ("sees", "gets", "buys", "uses")
NOUNS = ("fox", "dog", "cat", "hen")


def split():
    train, valid = [], []
    for i, j, k in product(range(4), repeat=3):
        s = f"{NAMES[i]} {VERBS[j]} {NOUNS[k]}."
        row = bytes(ABC.index(t) for t in s)
        assert len(row) == T+1
        dest = valid if k == (i+j) % 4 else train
        dest.append(row)
    assert len(set(train + valid)) == 64
    return train, valid


def decode(row):
    return "".join(ABC[i] for i in row)


def save_data(folder):
    for name, rows in zip(("train", "valid"), split()):
        path = Path(folder) / (name + ".bin")
        with path.open("xb") as f:
            f.write(b"".join(rows))
        buf = path.read_bytes()
        width = T+1
        assert rows == [buf[i:i+width]
                        for i in range(0, len(buf), width)]


def batches(rows, epoch):
    order = list(range(len(rows)))
    Random(101 + epoch).shuffle(order)
    assert len(rows) % B == 0
    for start in range(0, len(order), B):
        yield [rows[i] for i in order[start:start+B]]


def shift(rows):
    return [r[:-1] for r in rows], [r[1:] for r in rows]


if __name__ == "__main__":
    train, valid = split()
    for rows in (train, valid):
        print(len(rows), "rows", len(rows)*T, "targets")
        print(decode(rows[0]))
    x, y = shift(next(batches(train, 0)))
    print("First pair", repr(decode(x[0])), repr(decode(y[0])))
