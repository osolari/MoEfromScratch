from math import sqrt, sumprod
from source import ABC, D, E, T, checkpoint, prompts, softmax


class Cache:
    def __init__(self, batch):
        self.kv = [[[] for _ in range(batch)] for _ in range(2)]
        self.used = [[0]*E for _ in range(batch)]
        self.n = 0

    def attend(self, layer, i, row):
        q, k, v = row[:D], row[D:2*D], row[2*D:]
        history = self.kv[layer][i]
        assert len(history) == self.n
        history.append((k, v))
        h, result = D//2, []
        for j in (0, h):
            query = q[j:j+h]
            dots = [sumprod(query, a[j:j+h])/sqrt(h)
                    for a, _ in history]
            p = softmax(dots)
            cols = zip(*(v[j:j+h] for _, v in history))
            result.extend(sumprod(p, col) for col in cols)
        return result


def generate(model, texts, steps, reuse=True, trace=None):
    texts = list(texts)
    if not texts or not 0 < len(texts[0]) <= T or steps < 1:
        raise ValueError("Check prompts and step count")
    if len({len(s) for s in texts}) != 1:
        raise ValueError("Use equal prompt lengths")
    state = None
    for step in range(steps):
        rebuild = not reuse or state is None or state.n == T
        if rebuild:
            state = Cache(len(texts))
        width = min(T, len(texts[0])) if rebuild else 1
        for j in range(-width, 0):
            x = [ABC.index(s[j]) for s in texts]
            logits, routes = model.push(x, state)
        chosen = [r.index(max(r)) for r in logits]
        if trace is not None:
            trace.append(dict(step=step, work=width, n=state.n,
                              logits=logits, routes=routes,
                              chosen=chosen))
        texts = [s+ABC[y] for s, y in zip(texts, chosen)]
    return texts


if __name__ == "__main__":
    from decoder import Decoder
    records = []
    text, = generate(Decoder(checkpoint()), prompts(1), 4,
                     trace=records)
    for r in records:
        q = r["routes"][0]
        print(r["n"]-1, q["ids"], q["served"], q["used"],
              ABC[r["chosen"][0]])
    print(repr(text))
