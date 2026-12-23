from dataclasses import dataclass
from step_03_cost import counts


@dataclass(frozen=True)
class Design:
    d: int
    layers: int
    context: int
    dense: int
    experts: int
    choices: int
    routed: int
    shared: int
    width: int


def ledger(c):
    d, l = c.d, c.layers
    always = c.shared*c.width
    assert c.dense == always+c.choices*c.routed
    common = d*(2*29+c.context+4*l+2)
    common += 4*l*d*d+3*d*c.dense
    fixed = 3*d*always+d*c.experts
    unit = 3*d*c.routed

    def count(n):
        return common+(l-1)*(fixed+n*unit)

    return count(c.experts), count(c.choices)


MODELS = {
    "Study": Design(16, 2, 12, 64, 4, 2, 16, 1, 32),
    "Smoke": Design(128, 2, 64, 512, 4, 2, 128, 1, 256),
    "16x2": Design(512, 6, 256, 3072, 16, 2, 512, 2, 1024),
}


if __name__ == "__main__":
    assert ledger(MODELS["Study"]) == counts(2)[:2]
    for name, spec in MODELS.items():
        total, chosen = ledger(spec)
        print(name, total, chosen, f"{chosen/total:.3e}")
