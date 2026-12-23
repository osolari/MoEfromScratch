from source import ABC, D, E, T, checkpoint

L, H, S, R, K = 2, 64, 32, 16, 2
V = len(ABC)


def weights():
    tables = (2*V+T)*D
    norms = (4*L+2)*D
    attention = 4*L*D*D
    always = 3*D*(H+S) + D*E
    base = tables+norms+attention+always
    return base, 3*D*R


def counts(m):
    if type(m) is not int or m not in range(K+1):
        raise ValueError("Invalid admission count")
    base, unit = weights()
    total = base+E*unit
    selected = base+K*unit
    touched = base+m*unit-(V+T-2)*D
    return total, selected, touched


def macs(n, m):
    if type(n) is not int or not 1 <= n <= T:
        raise ValueError("Invalid context")
    counts(m)
    projections = 4*L*D*D+3*D*(H+S+m*R)+D*E+V*D
    return projections+2*L*n*D


def memory(batch, n, size=2):
    if min(batch, n, size) < 1 or n > T:
        raise ValueError("Check sizes")
    weights = size*counts(K)[0]
    kv = size*2*L*batch*n*D
    return weights, kv


if __name__ == "__main__":
    w, _ = checkpoint()
    stored = sum(len(r) for mat in w.values() for r in mat)
    assert stored == counts(2)[0]
    for m in range(K+1):
        print(m, counts(m), "MACs", macs(11, m))
    for b in (1, 4, 16):
        print("B", b, "bytes", memory(b, T))
