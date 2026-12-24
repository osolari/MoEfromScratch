from itertools import combinations
from source import D, E, checkpoint
from step_02_batch import profile


def placement(local):
    local = tuple(local)
    if local not in combinations(range(E), 2):
        raise ValueError("Place two experts on A")
    return [int(e not in local) for e in range(E)]


def exchange(events, local, size=2):
    owner = placement(local)
    matrix = [[0, 0], [0, 0]]
    for event in events:
        for i, row in enumerate(event["routes"]):
            for e in row["served"]:
                matrix[i % 2][owner[e]] += 1
    remote = matrix[0][1]+matrix[1][0]
    work = list(map(sum, zip(*matrix)))
    return matrix, work, 2*D*size*remote


def simulate(local):
    owner = placement(local)

    def dispatch(z, bins, shared, expert):
        incoming = [[], []]
        for e, jobs in enumerate(bins):
            for i, gate in jobs:
                incoming[owner[e]].append((e, i, gate, z[i]))

        reply = [[], []]
        for inbox in incoming:
            for e, i, gate, row in inbox:
                v, = expert(e, [row])
                reply[i % 2].append((e, i, gate, v))

        out = [row.copy() for row in shared]
        for inbox in reply:
            for _, i, g, v in sorted(inbox):
                out[i] = [x+g*y for x, y in zip(out[i], v)]
        return out

    return dispatch


if __name__ == "__main__":
    from decoder import Decoder
    state = checkpoint()
    ref = profile(Decoder(state), 4)
    for a in combinations(range(E), 2):
        model = Decoder(state, dispatch=simulate(a))
        assert profile(model, 4) == ref
        print(a, *exchange([ref[2]], a))
