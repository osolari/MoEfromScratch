from dataclasses import dataclass

SEEDS = (17, 29, 43, 61, 83)
D, H, E, T, B = 16, 64, 4, 12, 4
C, LR, GAMMA, ALPHA = 6, .05, .01, .1


@dataclass(frozen=True)
class Arm:
    name: str
    k: int
    r: int
    s: int = 0
    mode: str = "none"

    def __post_init__(self):
        if self.k not in (0, 1, 2):
            raise ValueError("Check fanout")
        if self.mode not in ("none", "aux", "bias", "both"):
            raise ValueError("Check objective")
        if self.k == 0:
            if self.r or self.s or self.mode != "none":
                raise ValueError("Dense has no router")
        elif self.r <= 0 or self.s < 0:
            raise ValueError("Check hidden widths")

    def costs(self):
        if not self.k:
            return 3*D*H, 3*D*H, 0
        stored = 3*D*(self.s + E*self.r)
        chosen = 3*D*(self.s + self.k*self.r)
        return stored, chosen, D*E


ARMS = (
    Arm("dense", 0, 0),
    Arm("one", 1, 32),
    Arm("two", 2, 32),
    Arm("thin", 2, 16),
    Arm("shared", 2, 16, 32),
    Arm("aux", 2, 16, 32, "aux"),
    Arm("bias", 2, 16, 32, "bias"),
)


def plan():
    for seed in SEEDS:
        for arm in ARMS:
            yield seed, arm


if __name__ == "__main__":
    print("Arm     stored chosen router")
    for a in ARMS:
        print(f"{a.name:7}", *(f"{v:6d}" for v in a.costs()))
    print("Runs", len(list(plan())))
