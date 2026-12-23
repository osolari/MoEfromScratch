from statistics import median
from time import perf_counter_ns
from decoder import Decoder
from source import checkpoint, prompts
from step_01_generate import generate
from step_02_batch import loads


def measure(model, texts, steps, repeats=11, warmups=2):
    records, answer = [], None
    for i in range(-warmups, repeats):
        modes = (False, True) if i % 2 == 0 else (True, False)
        row = {}
        for reuse in modes:
            start = perf_counter_ns()
            result = generate(model, texts, steps, reuse)
            elapsed = perf_counter_ns()-start
            if answer is None:
                answer = result
            assert result == answer
            row["cache" if reuse else "replay"] = elapsed
        if i >= 0:
            records.append(row)
    return records


def summarize(rows, size, steps):
    old = median(r["replay"] for r in rows)
    new = median(r["cache"] for r in rows)
    ratios = [r["replay"]/r["cache"] for r in rows]
    rate = size*steps*1e9/new
    return old/1e6, new/1e6, median(ratios), rate


def verify(model, size, steps):
    left, right = [], []
    x = prompts(size)
    a = generate(model, x, steps, False, left)
    b = generate(model, x, steps, True, right)
    assert a == b
    for p, q in zip(left, right, strict=True):
        for key in ("logits", "routes", "chosen", "n"):
            assert p[key] == q[key]
    return left, right


if __name__ == "__main__":
    model = Decoder(checkpoint())
    for steps in (4, 6):
        x, y = verify(model, 16, steps)
        for path in (x, y):
            print(steps, [r["work"] for r in path])
        print("Final loads", loads(y[-1]))
