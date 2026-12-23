import itertools
import random
import string
import torch

# A fixed alphabet, declared before observing the held-out documents.
ALPHABET = " .\n" + string.ascii_lowercase
STOI = {c: i for i, c in enumerate(ALPHABET)}


def encode(text):
    return torch.tensor([STOI[c] for c in text], dtype=torch.long)


def decode(ids):
    return "".join(ALPHABET[i] for i in ids.tolist())


def documents(seed=17):
    names = ("ada", "ben", "cal", "dia", "eli", "flo", "gus", "han")
    verbs = ("sees", "finds", "holds", "likes")
    colors = ("red", "blue", "gold", "gray")
    nouns = ("fox", "cat", "dog", "bird")
    docs = [f"{a} {b} a {c} {d}.\n"
            for a, b, c, d in itertools.product(names, verbs, colors, nouns)]
    random.Random(seed).shuffle(docs)
    return docs[:400], docs[400:]


def windows(docs, length):
    if length < 1:
        raise ValueError("length must be positive")
    rows = []
    for doc in docs:
        ids = encode(doc)
        rows.extend(ids[i:i + length + 1]
                    for i in range(len(ids) - length))
    if not rows:
        raise ValueError("no complete input-target windows")
    return torch.stack(rows)


def batch(rows, size, generator):
    ix = torch.randint(len(rows), (size,), generator=generator)
    selected = rows[ix]
    return selected[:, :-1], selected[:, 1:]


if __name__ == "__main__":
    train, valid = documents()
    rows = windows(train, 8)
    x, y = batch(rows, 2, torch.Generator().manual_seed(4))
    print("Documents:", len(train), len(valid))
    print("Vocabulary:", len(ALPHABET))
    print("Shapes:", tuple(x.shape), tuple(y.shape))
    print("Input IDs:", x[0].tolist())
    print("Target IDs:", y[0].tolist())
    print("Input:", repr(decode(x[0])))
    print("Target:", repr(decode(y[0])))
    assert torch.equal(x[:, 1:], y[:, :-1])
